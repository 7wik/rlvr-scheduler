# Plan: step 8, SFT warm start (`TRLSFT`)

Status: **approved** (yes to all seven questions, plus two owner changes: see "Owner decisions")

## What it does

`TRLSFT` fine-tunes the base model with a LoRA adapter on CP-SAT's answers to the 50 training instances, using
TRL's `SFTTrainer` on a Colab T4. It is the "SFT only" run of DESIGN's comparison and the warm start for
"SFT + RL" later. The first `tiny` config evaluates the zero-shot and SFT-only rows on `val`.

Data: the frozen `data/intraday-v1/` files (step "data: freeze intraday-v1"), always loaded through `{path}`
splits. `test.jsonl` is never touched in this step.

## Files

- `src/rlvr_scheduler/trainers/sft.py`: `TRLSFT` and `build_sft_examples` (pure Python, testable on the Mac).
- `src/rlvr_scheduler/policies/hf.py`: `adapter=<path>` to load a saved LoRA checkpoint (re-evaluate without
  retraining).
- `src/rlvr_scheduler/run.py`: pass top-level `device`/`dtype` and split names to components that take them;
  the test-split guard (question 5).
- `src/rlvr_scheduler/registry.py`: `"sft": TRLSFT`.
- `configs/tiny_colab.yaml`, a notebook section in `notebooks/colab_run.ipynb`.
- `tests/test_sft.py` (test-writer first): pure-Python tests run locally; torch tests skip locally and run on
  Colab with the tiny random model.

## The training data

For each training task:

- **prompt** = `policy.format_prompt(codec.encode(question))`: the exact text the model sees at evaluation
  (chat template, one user message), so training and evaluation never drift apart.
- **completion** = `codec.render(codec.diff(question, revised))` where `revised` is the cached CP-SAT solution
  applied to the question: MOVE lines sorted by activity id, then `END` (e.g. 97 characters at most in train).
  The tokenizer's end-of-turn token (`<|im_end|>` for Qwen) is appended, so the model also learns to stop.
- **Loss on the completion only** (`completion_only_loss=True`): the ~1k prompt tokens are context, not
  something to imitate.
- **No truncation:** `max_length=1536`; any example longer than that raises an error instead of being cut.
  (Longest train prompt is 2,504 characters; token counts are measured on Colab in the gate.)

Each target is one optimal answer; because `render` sorts lines, the same solution always gives the same text.

## `TRLSFT`

```python
TRLSFT(codec, train_split="train", val_split="val",
       lora_r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
       epochs=3, lr=2e-4, warmup_ratio=0.1, batch_size=4, grad_accum=2, max_length=1536,
       seed=0, output_dir=<from cfg>/sft)
train(policy: HFPolicy, source, reward, cfg) -> HFPolicy
```

- **LoRA on the frozen base** (peft), fp16 mixed precision on the T4 (base weights kept in float32, the
  0.5B model fits easily; this avoids fp16-gradient errors).
- **Checkpoints to Drive** (`output_dir` under `/content/drive/MyDrive/rlvr/...`) at the end of every epoch,
  and **resumable**: if checkpoints exist, training continues from the latest (Colab disconnects).
- **Checkpoint selection on `val`:** after each epoch, the adapter is evaluated on `val` with the step-5
  evaluator (greedy, same reward). Keep the epoch with the best **val mean reward** (mean of the breakdown
  `total`s), ties broken by `mean_improvement`, then by the earlier epoch (owner decision). Early epochs tie at
  0 improvement while parse rates still differ, and the reward's tiers see that difference.
- **Saved per-epoch val metrics:** mean reward, mean improvement, parse rate, valid rate and no-op rate, plus
  which epoch was kept.
- **Returns** the same `HFPolicy` with the best adapter loaded, so `run.py` evaluates it like any policy. The
  adapter path and the per-epoch val metrics are saved next to the checkpoints.
- Merging the adapter into the base (for SFT + RL) is left to the GRPO step.

## The tiny config

```yaml
# configs/tiny_colab.yaml: first training config. Colab T4. Evaluated on val (never test).
device: cuda
dtype: float32                     # weights; training uses fp16 mixed precision
output_dir: /content/drive/MyDrive/rlvr/results/tiny
source:  {name: intraday, cache_dir: /content/drive/MyDrive/rlvr/results/cache,
          splits: {train: {path: data/intraday-v1/train.jsonl},
                   val:   {path: data/intraday-v1/val.jsonl}}}
eval_split: val
codec:   {name: edit, task: intraday}
reward:  {name: tiered, reference: optimum}
eval:    {name: basic, reference: optimum}
rows:
  - {name: noop,               policy: {name: noop}}
  - {name: qwen-0.5b-zeroshot, policy: {name: qwen-0.5b}}
  - {name: sft-only,           policy: {name: qwen-0.5b}, trainer: [{name: sft, epochs: 3}]}
  - {name: hillclimb,          policy: {name: solver, solver: hillclimb}}
  - {name: cpsat,              policy: {name: solver, solver: cpsat}}
```

`test.jsonl` is not even listed. Zero-shot and SFT-only are evaluated in the same dtype, so they compare
fairly (the step-7 zero-shot row was fp16 on the fixtures; this one is on `val`).

## Tests (the test-writer writes them without seeing the code)

Local (no torch):
1. **Targets reproduce the optimum:** for every training example, decoding its completion and applying it
   gives no violations and `score == score_opt` (cached answer key), and it equals
   `codec.render(codec.diff(...))` of the cached solution.
2. **Prompts are the evaluation prompts:** with a stand-in `format_prompt`, each example's prompt equals
   `format_prompt(codec.encode(question))`.
3. **Deterministic:** building the examples twice gives identical lists, one per task, in task order.
4. **Test split guard:** `TRLSFT` with `train_split` or `val_split` = `"test"` raises `ValueError`; `run.py` with
   `eval_split: test` and no `final_table: true` raises (question 5).
5. **Registry and device pass-through:** `"sft"` builds `TRLSFT` with the codec; top-level `device`/`dtype`
   reach a policy that takes them, unless the row sets its own.

Colab (torch, tiny random model, a few steps on 4 fixture tasks):
6. **Returns a trained `HFPolicy`:** only LoRA parameters were trainable; the base weights are unchanged; the
   returned policy generates.
7. **Checkpoints and resume:** checkpoint folders and the per-epoch val metrics (mean reward, mean
   improvement, parse, valid and no-op rates, kept epoch) are written to `output_dir`; a second `train` call
   with the same `output_dir` resumes instead of starting from step 0.
11. **Selection rule (local, pure Python):** `select_epoch(per_epoch)` picks the highest mean reward; on a tie the
    higher mean improvement; on a further tie the earlier epoch. Hand cases: rewards [−0.9, −0.5, −0.5] with
    improvements [0, 0, 0.1] → epoch 3; [−0.5, −0.5] with [0, 0] → epoch 1; [−0.2, −0.6] → epoch 1.
8. **No truncation:** an example longer than `max_length` raises `ValueError`.
9. **Completion-only loss:** in the tokenized training batch, prompt positions are masked out of the loss and
   completion positions (including the end-of-turn token) are not.
10. **Adapter loading:** `HFPolicy(..., adapter=<saved checkpoint>)` reproduces the trained policy's greedy
    outputs.

## Gate (proposed; DESIGN's SFT check, run on Colab)

- `python -m rlvr_scheduler.run configs/tiny_colab.yaml` prints the table on `val`.
- **DESIGN SFT check:** on 5 training instances after SFT, parse rate near 100% (≥ 4 of 5) and the outputs look
  like CP-SAT's (read them in the report).
- The `sft-only` row's val numbers are reported honestly, with no target beyond the parse-rate check; the
  zero-shot row on `val` is the comparison.
- Token counts: longest train prompt + target in tokens, confirming nothing is near `max_length`.
- `pytest -q` passes locally and on Colab.

## Order of work

Owner approves → test-writer → owner approves the tests → implementation sub-agent (`trainers/`, plus the small
`hf.py`, `run.py`, `registry.py` changes) → local `pytest -q` → commit "step 8: SFT - code ready, gate pending
(Colab)" and push → owner runs the notebook → report `docs/reports/step-8-sft.md` → commit
"step 8: SFT - gate passed".

## Owner decisions

1. Up to **3 epochs**, a checkpoint and a val evaluation after each, keep the best.
2. float32 base weights + fp16 mixed precision; zero-shot and SFT-only both evaluated in float32.
3. Hyperparameters as recommended, all in the config.
4. Baseline rows (noop, hillclimb, cpsat) in the tiny config.
5. The test rule is enforced in code (trainers refuse `"test"`; `run.py` needs `final_table: true`).
6. `HFPolicy(adapter=<path>)`.
7. `device`/`dtype` pass-through in `run.py`.
8. **Train split is 500 tasks** (`data: train 500`, regenerated before any training from seed 10000; val and
   test byte-identical). At an effective batch of 8 that is ~63 optimizer steps per epoch, ≤ ~190 in total.
   Longest train prompt is now 2,710 characters and longest target 165 characters.
9. **Selection by val mean reward**, ties by mean improvement, then the earlier epoch; per-epoch parse, valid
   and no-op rates are saved too.

## Open questions for the owner

1. **How long to train.** 50 examples at an effective batch of 8 is only ~7 optimizer steps per epoch, which is
   probably too few to learn the format. Recommend **up to 3 epochs, a checkpoint and a val evaluation after
   each, keep the best** (DESIGN's "keep the checkpoint with the best held-out score"; ties go to the shorter
   run). The alternative is exactly 1 epoch, as DESIGN's "~1 epoch" reads literally.
2. **Precision.** Recommend **float32 base weights + fp16 mixed precision** for training on the T4, and evaluate
   zero-shot and SFT-only both in float32 so they compare fairly. Pure fp16 weights are smaller but LoRA
   training on them often fails with fp16-gradient errors.
3. **Hyperparameters.** Recommend LoRA r=16, alpha=32, dropout 0.05 on all linear layers; lr 2e-4 with warmup
   10%; batch 4 × grad accumulation 2; `max_length=1536` with a hard error instead of truncation;
   completion-only loss. All in the config, so the tiny runs can tune them.
4. **Baseline rows in the tiny config** (noop, hillclimb, cpsat) next to zero-shot and SFT-only. Recommend
   **yes**: seconds of CPU, and the ladder stays visible on `val`.
5. **Enforce the test rule in code.** Recommend **yes**: trainers refuse `"test"` as a train or val split, and
   `run.py` refuses `eval_split: test` unless the config says `final_table: true`. The README rule then can't
   be broken by a config typo.
6. **Adapter loading** in `HFPolicy` (`adapter=<path>`), so a saved checkpoint can be re-evaluated without
   retraining. Needs `peft` (already pinned). Recommend **yes**.
7. **Device/dtype pass-through** in `run.py` (the step-7 follow-up), so rows don't repeat `device`/`dtype`.
   Recommend **yes**.
10. **Checkpoint layout** (resolving the test-writer's questions): checkpoints go to
    `<output_dir>/<row name>/sft` (`run.py` passes the row name in the trainer's cfg), one `checkpoint-<step>`
    per epoch and none deleted (≤ 3 small LoRA checkpoints). `sft_metrics.json` there holds
    `{"epochs": [per-epoch dicts], "kept_epoch": k, "kept_checkpoint": <path>}`, written after every epoch so a
    resume keeps the earlier epochs' entries. `HFPolicy(adapter=<kept_checkpoint>)` reloads the kept adapter.
11. **`train_config.json` and safe resume** (owner addition): the trainer saves its training config next to the
    checkpoints: train data file path and sha256, lr, warmup, LoRA settings (r, alpha, dropout, target
    modules), batch size, grad accumulation, seed, max_length, epochs, base model id and revision. It resumes
    only if the saved config matches the current one, except that `epochs` may be larger (to train longer);
    otherwise it raises `ValueError` naming the differing keys. A pure-Python `check_resume_config(saved,
    current)` holds the rule, so it is tested locally; a Colab test checks the trainer uses it.

## Carried to the GRPO step (step 9)

- **The `sft+rl` row starts from `sft-only`'s kept checkpoint** (`policy: {name: qwen-0.5b, adapter: <kept
  checkpoint>}`, then merge the adapter into the base and start a fresh LoRA for GRPO) instead of retraining
  SFT, so the RL contribution is isolated: both rows share the exact same SFT weights.

## Implementation notes to watch on Colab (from reading the pinned library sources; not yet run)

- transformers 5.24.1 has no `warmup_ratio`: the config's `warmup_ratio` is passed as `warmup_steps` (a value
  below 1 is read as a share of all steps); the constructor rejects values outside [0, 1).
- `fp16=<cuda>` and `bf16=False` explicitly (TRL would otherwise turn bf16 on, which a T4 can't do);
  `use_cpu` follows the device so the per-epoch evaluation runs where the model is.
- One eos per target: we append `tokenizer.eos_token` and TRL only adds one if the completion doesn't already
  end with it.
- LoRA is applied with `get_peft_model` before `SFTTrainer`; per-epoch val evaluation runs in an `on_save`
  callback inside `torch.random.fork_rng()` so it doesn't change training's random numbers.
- Known gap: if Colab disconnects after a checkpoint is saved but before its val evaluation finishes, that epoch
  has no metrics entry and a resume won't re-evaluate it (it then can't be selected). Rare; fix if it happens.
12. **`max_length` 2304, batch 2 × grad accumulation 4** (after the first Colab run): the no-truncation guard
    stopped training on train example 20 (1,637 tokens > 1,536). Measured with the Qwen tokenizer: longest
    train prompt 1,932 tokens, longest target 110, longest total 2,018 (the prompts' times and counts split
    into many short tokens, ~1.7 characters per token, not the ~2.5 estimated). 2304 leaves ~14% headroom;
    padding is per batch, so the higher limit costs nothing by itself. Batch 2 × 4 keeps the effective batch at
    8 (same optimizer steps) with half the activations per step, for T4 memory at ~2k tokens. Also: `dtype=`
    instead of the deprecated `torch_dtype=`, and `num_return_sequences` moved inside the `GenerationConfig`.
13. **`max_length` stays a fixed, measured number** (owner decision): set from the measured data plus headroom
    and documented in the config, not computed automatically, so it keeps working as an alarm for unexpectedly
    long data. Revisit (`max_length: auto` with a hard cap) when the data changes, e.g. in Phase 2.
