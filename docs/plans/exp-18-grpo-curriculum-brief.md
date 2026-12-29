# Experiment 18 brief: GRPO on the curriculum model

Replaces Brief 5 (exp 18) in `next-experiments.md`. Written 2026-12-25, updated 2026-12-27 with the changes from the
plan review. This file is complete: nothing from chat is needed. Satwik approved the direction and the plan, so start
coding. **Stop after the CPU checks**; Satwik reads their output and starts the GPU run.

## Part 1: finish exp 19 first (branch `exp/19-layers`)

- README results, observations and conclusion; `summary.json`; one HANDOFF line, with exp 18 as next.
- Include the old `sft_rl` model (`results/passk/sft_rl/samples.jsonl`, first 16 answers, val-050 to val-099) next to
  sft, A and B.
- Commit only `experiments/19-layers/{README.md,summary.json,exp19.ipynb}` and `docs/HANDOFF.md`; push; open the PR.
- Then create `exp/18-grpo-curriculum` **from `exp/19-layers`**, without waiting for the merge.
- Never move or delete `results/exp19/{A,B}/layer5/adapter`: this experiment starts from them.

## Question

GRPO raised rule-following on the old model (54% to 77%) but hardly changed how good the rule-following answers
were. The curriculum model (exp 19 A) chooses better when it follows the rules, but breaks a rule half the time.
**Does GRPO fix the rule-breaking while keeping, or improving, the better choices?**

Numbers to reproduce first (val-050 to val-099, 16 answers each; this is the check of the metric code):

| one try | sft | sft+GRPO (old) | A curriculum | B copy-first only |
|---|---|---|---|---|
| valid | .540 | .771 | .495 | .490 |
| improved | .307 | .463 | .331 | .284 |
| optimal | .086 | .135 | .147 | .119 |
| optimal within 16 | .320 | .340 | .480 | .400 |

"Optimal among valid" is optimal / valid: about 16%, 18%, 30%, 24%.

## Setup

- **Two runs at once:** `A+GRPO` on GPU 0 from `A/layer5/adapter`; `B+GRPO` on GPU 1 from `B/layer5/adapter`. B is
  the control: does the curriculum still matter after RL?
- **Trainer:** the existing `TRLGRPO`, unchanged. It merges the start adapter and trains a fresh LoRA.
- **Same settings and reward as Phase 1** (`configs/tiny_kaggle_sft_rl.yaml`): 4 prompts x 4 answers, KL 0.04,
  lr 1e-5, T 1.0, seed 0, v1 train, tiered reward against the optimum. Two differences, both forced or stated:
  - `max_completion_length` = `policy.max_new_tokens` = 1152 (exp 19's `tokens.json`), because answers are long.
  - `max_steps` = 100, and **the step-100 checkpoint is the one tested**. The old model's kept checkpoint was also
    step 100. Do not pick a checkpoint by score: the trainer's own choice uses 10 val tasks and is too noisy. The
    trainer hands back its own pick, so load `checkpoint-100` explicitly.
- **Format:** exp 19's in-process patches of `EditCodec.encode` and `EditCodec.decode`, applied before the policy,
  reward and trainer are built. Only the text after `ANSWER` is scored.
- **Reuse exp 19's code:** run its notebook's full-answer and judge cells from `exp19.ipynb`, found by heading text, not
  by number, each only once. Do not run its setup cell (it sets `OUT` to `results/exp19`). Assert that `OUT` is under
  `results/exp18` before writing anything.
- **Start adapters on Kaggle:** a private dataset with only the two `layer5/adapter` folders, uploaded with the CLI and
  attached on push. Print each file's sha256 on the Mac and on Kaggle; stop if they differ.
- **Save every sampled training answer** to `rollouts.jsonl`: step, task id, full text, reward, parsed, violations,
  improvement, no-op. Do it in the notebook by wrapping the reward function the trainer builds; keep its
  `last_breakdowns` attribute working. TRL's `trainer_state.global_step` is 0 while it samples step 1, so save
  `global_step + 1`, which matches `grpo_metrics.jsonl`. After a resume from checkpoint N, drop rows with step > N.
- **Evaluation:** the same 50 val tasks (val-050 to val-099), 16 answers, chunks of 8, T 1.0, seed 0, same sampling code as exp 19, with
  `adapter = [layer5/adapter, grpo/checkpoint-100]`.
- One notebook, `experiments/18-grpo-curriculum/exp18.ipynb`. No new `src/` modules or tests, no change to
  `interfaces.py`. No test split is read. Check sha256 of the frozen data.

## CPU checks, printed for Satwik before any GPU run

1. The metric code reproduces the table above.
2. Through the patched codec and the real reward: the CP-SAT target in the full format scores exactly 1.0; the same
   text without `ANSWER` scores -1.0; correct notes with a rule-breaking move score -0.5; an empty answer
   (`ANSWER`, then `END`) scores 0.0.
3. One full training prompt, and one group of 4 of A's saved answers with their rewards.
4. The rollout wrapper returns the same rewards as the unwrapped function.
5. With a fake `trainer_state`: saved step numbers are right, and a resume from checkpoint 25 keeps steps 1 to 25 and
   drops the rest.
6. The notebook runs end to end on the Mac with the GPU cells skipped, and `pytest -q` passes.

## On the GPU

**1. Timing and memory check, in its own process.** The trainer changes the model it is given, so nothing from this
process is reused. Skip it if a real-run checkpoint already exists.
- 5 training steps in a throwaway folder. Print seconds per step without the val evals (this run also evaluates at
  step 0 and step 5), mean and longest answer, and the projected total: training, val evals and sampling.
- Worst case for memory: generate 16 answers forced to 1152 tokens for the longest training prompt, then one forward and
  backward pass on a micro-batch of them, with gradient checkpointing and fp16 as in training. Print peak memory.
- If only the backward pass runs out of memory, set the trainer module's `MICRO_BATCH` to 1 for the whole real run, for
  both A and B, and say so in the README (still 16 answers per step). If generation runs out, stop and tell Satwik. Do
  not shorten answers or reduce the group size.
- Planning guess, not measured: 50 to 90 s per step, about 2.5 to 3.5 h per GPU in total. **Budget: 4 hours of wall
  time per GPU.** Projected over that: stop and ask Satwik. Otherwise continue in the same session.

**2. Real run, in a new process,** from the original `layer5/adapter` with a fresh `TRLGRPO`.
- Step-0 check: for each of the 10 v1 val tasks, print the start adapter's greedy answer and reward next to the
  trainer's own step-0 result. Merging causes tiny rounding differences, so identical text is not required. Stop only
  if more than 2 of the 10 tasks get a different reward.
- Save a checkpoint every 25 steps; a new Kaggle session continues from the latest one.
- After checkpoints 25, 50 and 75, project the total again from this session's real speed, sampling included. Over
  4 hours: stop there, with the checkpoint saved.
- Stop early if more than 50% of sampled answers are no-ops for 10 steps in a row (the `END` collapse seen in Phase 1's
  RL-only run). Save the rollouts and report it as the result; do not sample an earlier checkpoint in its place.

**3. Sampling** on val-050 to val-099 from `checkpoint-100`.

## What is measured

For sft, old sft+GRPO, A, B, A+GRPO, B+GRPO, with 95% intervals by resampling tasks (paired):

1. valid, improved, half, optimal on one try and within 16.
2. Optimal among valid and improved among valid. When resampling, recompute the ratio of totals each time.
3. Short-slot and spare-slot rates; number of moves; no-op rate; mean change in start time (Phase 1's RL learned to
   push activities later).
4. Are the notes still true? Look up, calculate, track and decide, as measured in exp 19.
5. Training curves from the rollouts: reward, valid rate, improvement among valid, length, KL. Split the reward gain
   into "follows rules more" and "better among rule-following answers", as in H1.
6. Five good and five bad answers per model.

## Decision rule (commit before any run)

Each line needs a paired 95% interval of the difference entirely above 0.

1. **GRPO helps the curriculum model:** A+GRPO beats A on `improved`, one try.
2. **New best model:** A+GRPO also beats the old sft+GRPO on `improved`, one try (.463).
3. **The curriculum still matters after RL:** A+GRPO beats B+GRPO on `improved`, one try.

"Better choices, not only more obedience" is claimed only if optimal among valid for A+GRPO is above the old
sft+GRPO's with the interval above 0. A rise in `valid` alone is never called a success.

| Outcome | Next |
|---|---|
| 1 and 2 hold | Confirm once on the other 150 val tasks, then Qwen2.5-1.5B **with and without** the curriculum |
| 1 holds, 2 doesn't | RL again taught mostly rules. Stop tuning GRPO; generate more schedules for the "decide" layer |
| 1 doesn't hold | Read the rollouts, write it up, same next step: more "decide" data. No GRPO setting sweep |

These 50 tasks have now been used in several comparisons, and this is one training seed per model. Say both in the
README, and don't call a result final before the 150-task confirmation.

## Order of work

1. Part 1 (exp 19 PR), then the new branch.
2. Commit this brief and `experiments/18-grpo-curriculum/README.md` with goal, setup and the decision rule, before any run.
3. Build the notebook and run the CPU checks. Print the output for Satwik. **Stop.**
4. After Satwik's OK: upload the adapters, push the notebook to Kaggle (pair job: `RUN=A` on GPU 0, `RUN=B` on GPU 1, as
   scripts). Satwik starts the run.
5. Fetch the results, write the report and `summary.json`, update HANDOFF, open the PR. Satwik merges.
