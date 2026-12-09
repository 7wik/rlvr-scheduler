# Plan: step 9, GRPO (`TRLGRPO`)

Status: **approved** (yes to all five questions: G 4, β 0.04, lr 1e-5, 4 prompts/step, 200 steps, temperature 1.0;
best-by-val selection; sanity from the SFT checkpoint; cap 192 for GRPO and eval, later revised to 128; rows added to `tiny_colab.yaml`)

## What it does

`TRLGRPO` trains a fresh LoRA adapter with TRL's `GRPOTrainer`, using our `TieredReward` as the only reward.
It adds the two remaining rows of DESIGN's comparison on the tiny tier, evaluated on `val`:

| row | starts from | trains |
|---|---|---|
| `rl-only` | base Qwen2.5-0.5B-Instruct | GRPO, fresh LoRA |
| `sft+rl` | `sft-only`'s kept checkpoint (`checkpoint-189`), **merged into the base** | GRPO, fresh LoRA |

Same reward, same val tasks, same eval settings as `sft-only`. Test is not touched (final table comes later,
with `final_table: true`).

## How one GRPO step works (plain words)

1. Take a few training prompts (the same `format_prompt(codec.encode(question))` text as SFT and eval).
2. The model **samples a group of G answers** per prompt (temperature 1.0, so they differ).
3. `TieredReward` scores each answer: −1.0 bad parse, −0.5 invalid, otherwise the improvement share.
4. Each answer's **advantage** = its reward minus its group's mean (divided by the group's std). Above-average
   answers become more likely, below-average ones less likely.
5. A **KL penalty** (β) keeps the model close to the reference: the model with the adapter switched off. For
   `sft+rl` that is the SFT model (because SFT was merged in first), for `rl-only` the base model.

A group where all G answers get the same reward (e.g. all −1.0) has zero advantage and teaches nothing. That
is the main risk for `rl-only`: the base model parses 0/10 on val, so most of its groups may be all −1.0.
That is a finding of the comparison (DESIGN: report it, don't patch the reward for one run).

## Files

- `src/rlvr_scheduler/trainers/grpo.py`: `TRLGRPO`, plus pure-Python helpers (dataset rows, reward wrapper,
  step-metrics logging). Reuses `select_epoch`-style selection and `check_resume_config` from `sft.py`.
- `src/rlvr_scheduler/registry.py`: `"grpo": TRLGRPO`.
- `configs/grpo_sanity_colab.yaml` (DESIGN's GRPO sanity gate) and new rows in `configs/tiny_colab.yaml`.
- Notebook: a "Step 9: GRPO" section.
- `tests/test_grpo.py` (local) and `tests/test_grpo_colab.py` (tiny random model on Colab), test-writer first.

No change to `interfaces.py`.

## `TRLGRPO`

```python
TRLGRPO(codec, train_split="train", val_split="val",
        lora_r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
        group_size=4, kl_beta=0.04, lr=1e-5, max_steps=200, prompts_per_step=4,
        temperature=1.0, max_completion_length=128, eval_every=25, train_tasks=None,
        seed=0, output_dir=None)
train(policy: HFPolicy, source, reward, cfg) -> HFPolicy
```

- **Dataset:** one row per training task: `{"prompt": <formatted prompt>, "task_id": <id>}`. TRL passes extra
  dataset columns to the reward function, so the wrapper looks the task up by id and returns
  `reward(task, completion).total`. The answer key never enters the prompt.
- **Same completion text as evaluation:** generation stops at `END` (the same stop string as `HFPolicy`), and
  the reward sees exactly the text `HFPolicy` would return. The cap (`max_completion_length`) equals eval's
  `max_new_tokens` (question 4); a cut-off answer is `missing_end` → −1.0, as in eval.
- **Merge before GRPO:** if the policy's model already has an adapter (the `sft+rl` row built with
  `adapter=checkpoint-189`), merge it into the base weights first (`merge_and_unload`), then add the fresh LoRA.
  So KL's "adapter off" reference is the SFT model, and only GRPO's contribution is in the new adapter.
- **Logged every step** (to `grpo_metrics.jsonl` in the checkpoint folder): train mean reward, parse / valid /
  no-op rates of the sampled answers, share of zero-advantage groups, KL, mean completion length.
- **Val eval every `eval_every` steps** (greedy, `BasicEvaluator`, same as SFT), at each checkpoint. Keep the
  checkpoint with the best val mean reward, ties by mean improvement, then the earlier one (same rule as SFT).
  `grpo_select.json` = `{"evals": [...], "kept_step": k, "kept_checkpoint": path}`, rewritten after each eval.
- **Checkpoints to Drive, resumable**, guarded by `train_config.json` and `check_resume_config` exactly like
  SFT (a larger `max_steps` is allowed on resume). Folder: `<output_dir>/<row>/grpo`.
- **One optimizer step = `prompts_per_step` prompts × G answers** (16 completions); the per-device batch and
  gradient accumulation are chosen so that fits T4 memory with ~2k-token prompts (same reasoning as SFT's 2 × 4).
- **fp32 weights + fp16 mixed precision**, bf16 off, as in SFT. Generation with plain `model.generate` (no vLLM
  on the T4).
- **Settings set explicitly**, not left to TRL defaults that change between versions: loss type, reward
  scaling by group std, KL β, temperature, top_p 1.0 / top_k 0 (plain sampling, as in `HFPolicy`). The
  implementer checks each name against the pinned TRL 1.19.0 source, as for SFT.

## Gates

1. **GRPO sanity (DESIGN):** `configs/grpo_sanity_colab.yaml` trains on **one** training instance
   (`train_tasks: 1`, `train-000`) for 50 steps, starting from the SFT checkpoint (so answers parse and the
   reward can vary). Passes when the train mean reward over the last 10 steps is clearly above the first 10
   and moving toward 1.0. If not, the training loop is wrong, not the task. Runs before anything else.
2. **Tiny run:** both rows train `max_steps` without crashing; train reward and parse rate rise
   (DESIGN's tiny-tier check); no-op rate is reported for every eval. The val table has noop, zero-shot,
   sft-only, rl-only, sft+rl, hillclimb, cpsat.
3. **Read 20 raw completions** next to their breakdowns (DESIGN "every eval"): rewards match a hand reading,
   no reward hacking.

## Tests (test-writer first, without seeing the code)

Local (no torch):
- Reward wrapper: for given task ids and completions, returns exactly `reward(task, text).total` from the
  reoptimizer-backed reward (CP-SAT answer → 1.0, `END` → 0.0, garbage → −1.0).
- Dataset rows: one per task, prompt equals `format_prompt(encode(question))`, no answer-key data in it;
  `train_tasks: 1` keeps only the first task.
- `"test"` refused as train or val split; registry has `"grpo"`; resume-config check reused.

Colab (tiny random model):
- Runs a few steps; returns `HFPolicy`; only LoRA parameters change; checkpoints and metrics files written.
- Resume continues from the latest checkpoint and keeps earlier log entries; a changed config raises.
- Merge: starting from a policy with an adapter, the base weights after merging equal the merged SFT
  weights, and the new adapter starts as a no-op (LoRA B = 0, so outputs equal the merged model's).
- Reward function receives the completion text cut at `END`, and the logged parse / no-op rates match the
  breakdowns of the sampled completions.

## Compute estimate (T4, rough)

Generation dominates: per step, 4 prompts × 4 answers = 16 completions up to 128 tokens, plus one training and
one reference forward over 16 × ~2k tokens. Guess **20–40 s per step**: 200 steps ≈ 1–2 h per row, plus ~1 min
per val eval. Two rows ≈ 2–4 h, resumable across disconnects. The sanity run (50 steps, one task) ≈ 20–30 min.
The first 5 logged steps will show the real speed; if it's much slower we cut `max_steps` or the group size
before the full run.

## Owner questions

1. **Settings:** G = 4, β = 0.04 (top of DESIGN's 0.02–0.04, as a guard against drift on a 0.5B model),
   lr 1e-5, 4 prompts per optimizer step, 200 steps (≈ 1.6 passes over the 500 training tasks), temperature 1.0.
   OK?
2. **Checkpoint selection:** val eval every 25 steps, keep the best by val mean reward (same rule as SFT). OK,
   or always keep the last step?
3. **Sanity gate from the SFT checkpoint** on `train-000` (from the base model the reward would be all −1.0 and
   could not rise). OK?
4. **Completion cap:** keep 128 tokens for both GRPO and eval, or raise both to 192? The longest CP-SAT target
   is 110 tokens; no SFT answer hit 128 on val. 192 costs nothing for answers that stop at `END` but makes
   `rl-only`'s rambling answers ~50% slower to generate. Recommendation: 192, decided now so every row
   (re-evaluated) uses the same cap.
5. **`tiny_colab.yaml`:** add `rl-only` and `sft+rl` rows to the same config, so one table has all rows
   (`sft-only` resumes as already finished and is only re-evaluated)? Or a separate `tiny_rl_colab.yaml`?

## Owner decisions

1. Settings as proposed: G = 4, β = 0.04, lr 1e-5, 4 prompts per optimizer step, 200 steps, temperature 1.0.
2. Keep the checkpoint with the best val mean reward (ties: mean improvement, then earlier step).
3. Sanity gate from the SFT checkpoint on `train-000`.
4. Completion cap 192 tokens for GRPO and eval: `HFPolicy`'s default `max_new_tokens` becomes 192, and every
   row (including zero-shot and sft-only) is re-evaluated with it in the step 9 table. The step 8 report's
   numbers were measured at 128.
5. `rl-only` and `sft+rl` rows go into `configs/tiny_colab.yaml` (sft-only resumes as finished and is
   re-evaluated).

## API fixed for the test-writer and implementer

- `build_grpo_rows(tasks, codec, format_prompt, train_tasks=None) -> list[{"prompt", "task_id"}]`, task order;
  `train_tasks=k` keeps the first k.
- `make_reward_fn(reward, tasks) -> fn(prompts, completions, task_id, **kwargs) -> list[float]` returning
  `reward(task, completion).total` per completion; keeps `fn.last_breakdowns` (the breakdowns of its last
  call, in order); unknown task id raises KeyError.
- `step_metrics(breakdowns, group_size) -> {"reward", "parse_rate", "valid_rate", "noop_rate",
  "zero_adv_share"}`: consecutive runs of `group_size` breakdowns are one group; a group is zero-advantage when
  all its totals are equal.
- `check_resume_config(saved, current, growable="epochs")` (sft.py): GRPO passes `growable="max_steps"`.
- `TRLGRPO(...)` as above; `"test"` as train or val split raises ValueError in the constructor.
- Folder: explicit `output_dir`, else `<cfg output_dir>/<cfg row>/grpo`. Files: `train_config.json`,
  `grpo_metrics.jsonl` (one JSON line per logged step: step, reward, parse_rate, valid_rate, noop_rate,
  zero_adv_share, kl, completion_length), `grpo_select.json` (`{"evals": [{step, checkpoint, mean_reward,
  mean_improvement, parse_rate, valid_rate, noop_rate}], "kept_step", "kept_checkpoint"}`), `checkpoint-<step>`
  folders every `eval_every` steps, none deleted.
- `train_config.json` keys: train_path, train_sha256, lora_r, lora_alpha, lora_dropout, target_modules,
  group_size, kl_beta, lr, max_steps, prompts_per_step, temperature, max_completion_length, eval_every,
  train_tasks, seed, model, revision, start_adapter (the adapter path the policy was built with, or null).
- `HFPolicy` remembers `self.adapter` (path or None).

## Owner decisions on the tests

- Tests approved, with test-writer choices 1, 2, 4, 5 (forced generation in the Colab test; one generation per
  optimizer step; a refused resume touches no file; sft+rl's returned model with the adapter off equals the
  merged SFT model).
- **Choice 3 changed: val eval at step 0 too**, before any GRPO update, with the fresh (no-op) adapter. The
  fresh adapter is saved as `checkpoint-0` (`save_pretrained`), so step 0 is a normal selection candidate. If RL
  never beats it, step 0 is kept and `grpo_select.json` records `"rl_improved": false` (true when
  `kept_step > 0`). On resume the step-0 entry is kept, not redone.
- **Two consistency tests:** for sft+rl, step-0 val metrics equal the sft-only row's val metrics (same
  checkpoint, GRPO adapter a no-op); for rl-only, step-0 val metrics equal the zero-shot row's. A mismatch means
  the merge or the adapter loading is broken. The same comparison is checked by hand in the tiny Colab run
  (step-0 eval vs the table's sft-only and zero-shot rows).
- **Val evals are always greedy** (`do_sample=False`, the policy's `max_new_tokens`), whatever sampling the
  policy or GRPO's training groups use; the policy's own settings are restored after each eval. So evals are
  deterministic and step 0 matches the greedy zero-shot and sft-only rows. Test: with the training policy set
  to sample, two val evals of the same weights give identical completions.
- Fixed for the implementer: val eval through `BasicEvaluator.run`, once per eval, in step order; the step-0
  eval runs before any training generation; `checkpoint-0` via peft's default `save_pretrained`
  (`adapter_model.safetensors`); `rl_improved` is a JSON boolean; a refused resume leaves `checkpoint-0` untouched.

## Implementation notes to watch on Colab (from reading the pinned library sources; not yet run)

- **KL reference:** handed an already-wrapped PeftModel, TRL 1.19 would copy the adapter as a frozen "ref"
  adapter instead of switching adapters off. So the SFT adapter is merged first and the plain model is passed
  with `peft_config=LoraConfig(...)`; TRL then wraps it and computes the reference with the adapter disabled
  (no second model copy). Step-0 eval and `checkpoint-0` use `trainer.model`, before `trainer.train()`.
- **Stop at END:** `generation_kwargs={"stop_strings": ["END"]}` plus a small wrapper that passes the tokenizer to
  `generate` (TRL doesn't); no text is cut in the reward wrapper.
- **Explicit settings:** `loss_type="grpo"` (TRL's default is "dapo"), `scale_rewards="group"`, top_p 1.0,
  top_k 0, `num_iterations=1`, micro-batch 2 with gradient accumulation = steps per generation =
  prompts_per_step × G / 2, gradient checkpointing, constant learning rate with no warmup (so a larger
  `max_steps` on resume doesn't change the schedule mid-run).
- **Extra guards:** policy `max_new_tokens` must equal `max_completion_length`; tokenizer must add no special
  tokens to prompts; empty training set raises; fewer prompts than `prompts_per_step` are repeated.
- Generation runs in fp32 (fp16 autocast covers the training forward only), so steps may be slower than estimated.
- The last step always gets a checkpoint and a val eval, even if not a multiple of `eval_every`.

## Kaggle target (owner request: Colab credits limited, runs must be unattended)

- `notebooks/kaggle_run.ipynb`: runs top to bottom for "Save & Run All (Commit)"; every step stops the run on
  failure. Token from Kaggle Secrets (`GITHUB_TOKEN`), never printed, removed from `.git/config`; repo cloned to
  `/tmp` so code and `.git` stay out of the saved output. GPU check, pip install, versions, `pytest -q`, run.
- Two jobs: `configs/tiny_kaggle_sft.yaml` (noop, zero-shot, sft-only, hillclimb, cpsat) and
  `configs/tiny_kaggle_grpo.yaml` (rl-only, sft+rl). Job 1's output becomes the input dataset `rlvr-tiny-sft`;
  job 2 checks its adapter path against that dataset's `sft_metrics.json` before installing anything.
- Kaggle runs don't resume across sessions: each job must finish within one session.
- `max_new_tokens` 64 requested but **not applied**: the longest train target is 110 tokens (measured on Colab),
  so 64 is below it. Waiting for the owner's decision.

## Owner revision: completion cap 128 (replaces decision 4's 192)

Generation stops at END and the longest train target is 110 tokens, so 128 never cuts a correct answer, while
64 (also considered) would cut 7% of the optimal training answers (6+ moves). `HFPolicy`'s default
`max_new_tokens` and `TRLGRPO`'s default `max_completion_length` are 128; all GRPO configs use 128. The step 8
report's numbers were measured at 128, so they stay comparable.

## Kaggle GRPO sanity + timing run

`configs/grpo_sanity_kaggle.yaml`: sft+rl only, one training instance (train-000), 25 steps, job 2's per-step
settings (4 prompts × 4 answers, cap 128), val evals at step 0 and 25. The notebook reports the train reward
per step, the seconds per step (from the HF Trainer's `train_runtime`) and the projected time of job 2. Run
before job 2.

## Kaggle: one GPU per process; job 2 in parallel (owner decision)

- Every Kaggle run is a separate process launched with `CUDA_VISIBLE_DEVICES=0` or `=1` and checks
  `torch.cuda.device_count() == 1` at startup, so the HF Trainer never splits batches. The notebook's own process
  (tests, version check) uses GPU 0 only and asserts the same.
- Job 2 runs rl-only (GPU 0, `configs/tiny_kaggle_rl_only.yaml`) and sft+rl (GPU 1,
  `configs/tiny_kaggle_sft_rl.yaml`) at the same time, each exactly like a single-GPU job (same batch, same 16
  answers per step, same seed). `configs/tiny_kaggle_grpo.yaml` is replaced by these two.
- No shared files: each process has its own `output_dir` and its own source `cache_dir` (the source writes
  `cache_dir/<split>.jsonl`; two writers on one file could corrupt it). The model is downloaded once before the
  runs start.
- A merge step writes one table (job 1's rows + rl-only + sft+rl) to `results/tiny-merged/` and prints the
  step-0 consistency check (rl-only vs zero-shot, sft+rl vs sft-only).
- Comparability: results don't depend on which T4 runs a row (same model, driver and settings; GPU kernels are
  only nondeterministic at the level they already are). The processes share Kaggle's CPUs and RAM, which can make
  steps a little slower (reward scoring, tokenization) but doesn't change any number.
