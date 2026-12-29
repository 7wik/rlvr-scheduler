# Exp 21 add-on: use vLLM for the testing part

Applies to `exp-21-grpo-on-8000-brief.md`. **Only answer generation for tests moves to vLLM. GRPO training stays exactly as in
exp 18.** Time limit for this add-on: 45 minutes of work. If it isn't working by then, use the current sampling code.

1. **Own environment.** Install vLLM in a separate virtual environment (`uv venv`), not next to our pinned torch/trl. It runs
   as its own process and talks to the notebook through files only.
2. **Small worker script** in the notebook folder, `vllm_sample.py`: merged model folder + prompts file + settings in,
   completions file out (same `samples.jsonl` fields). Send all tasks in one `generate` call. Scoring stays in our code.
3. **Merge first:** start adapter(s) and GRPO adapter merged into the base model in float32 with the existing code, saved to
   disk, deleted after sampling.
4. **Same settings as `HFPolicy`, all written out:** n 16, temperature 1.0, top_p 1.0, top_k off, **repetition_penalty 1.0**,
   stop at `END` and keep it in the text, the same maximum tokens, the prompt text from `policy.format_prompt` without adding
   special tokens again, seed 0. Do not use the model's `generation_config.json` (it has a repetition penalty of 1.1).
   Greedy: temperature 0, n 1. T4 has no bfloat16: use float16, or float32 if answers look wrong.
5. **Check before trusting it** (C 8,000 on val-050 to val-099, already sampled the old way):
   - greedy: `improved` and `optimal` within 2 tasks of the old greedy answers (76% and 58%); report how many texts are equal;
   - 16 samples: `improved` 56.5%, valid 62.3%, `optimal` 36.4% must lie inside the paired 95% interval around the new run;
   - print the seconds for each. If a check fails, use the old sampling code.
6. **One engine per table.** If the check passes, every row of exp 21's tables comes from vLLM, the old models included, so no
   comparison mixes engines. Resample with vLLM on all 200 val tasks: sft, sft_rl, S 8,000 and C 8,000 first (needed for the
   decision rule), then the new GRPO models, then A, B, A+GRPO, B+GRPO and S and C at 2,000 and 4,000. Report the 50 and the
   150 separately. Time the first model and print the projection. Whatever doesn't fit in session 1 goes to session 2.
   Keep the old answers and show old engine against new for each resampled model. This replaces "use the saved answers of
   sft and sft_rl" in the main brief. If the check fails, everything stays on the old sampling code.
7. **Job queue, per session.** Session 1, in this order: GRPO on C 8,000, GRPO on S 8,000, the 150-task check. Session 2: GRPO
   on C 4,000, C 2,000, S 4,000, S 2,000. One worker per GPU takes the next unfinished job, writes a `done` file, and **starts
   a job only if its projected time fits in the session limit.** A failed job is logged and skipped, not retried. Session 2
   still waits for Satwik's go-ahead after the quota check.
