# Plan: step 11, can the models ever solve it? (pass@k diagnostic)

Status: **draft for the owner's review** (2026-12-10). Starts after Phase 1 is closed (step 10 committed).

**Question.** RL with verifiable rewards mostly amplifies answers a model already produces sometimes. Before
any new RL run: how often does each model produce a good repair if we sample many times? The answer decides
whether the next lever is RL (more samples, filtering, reward) or ability (input, traces).

**Rules.** No test set (v1 or v2). No training in this step. Decisions are written down before the run (section 5).

## 1. Data: a 200-task dev set (`intraday-v2/val.jsonl`)

- `scripts/make_dataset.py`, same generator, filters, CP-SAT and hillclimb settings as v1 (4-6 agents).
- New seed range starting at **40000** (v1 used 10000.., 20000.., 30000..; at most 20 x 200 = 4000 seeds walked).
- Fingerprint check against every v1 split: no overlap. sha256 and per-task table in `data/intraday-v2/README.md`.
- Frozen once written; it becomes the val split for all later steps (test v2 is generated later, in step 1 of
  the redesign, from its own seed range).

## 2. Models (no training)

| row | weights | why |
| --- | --- | --- |
| zero-shot | Qwen2.5-0.5B-Instruct | expected ~0: confirms nothing to amplify |
| sft | SFT `checkpoint-189` | the starting point for RL |
| sft+rl | SFT merged + GRPO `checkpoint-100` | did RL raise pass@1 only, or pass@k too? |

rl-only is skipped (it answers END).

**Also a train subset (added 2026-12-20, from experiment 12):** sft and sft+rl also sample on 100 train tasks
(`train-000`..`train-099`), same settings. Both models trained on these (SFT on all 500 with the answer, 3 epochs;
GRPO on about 400 prompts, once each), so this measures what training did, not carry-over. Used for H1 only:
did RL shift these tasks toward "valid" or toward "improved"? SFT saw the answers, so its train numbers are
inflated; read the sft+rl − sft gap with that in mind. Not used for any decision in section 5.

## 3. Sampling

- n = **64** answers per task, temperature **1.0**, top_p 1.0, top_k 0, max_new_tokens 128: the GRPO training
  settings, so "what RL sees" is measured. A second pass at temperature 0.7 for sft only, if time allows.
- `HFPolicy(do_sample=True, temperature=..., seed=0)`, `generate(prompts, n=64)`: existing code, no interface change.
- Every answer scored by the existing tiered reward (validator + scorer), stored with its breakdown.
- Runs through the one-click pipeline notebook (see redesign-todo, Infrastructure): config
  `configs/pipeline_passk.yaml` with stages data -> timing check (10 tasks x 64) -> passk (sft and sft+rl in
  parallel, one pinned GPU each; then zero-shot) -> report tables. Upload once, Run All, read `summary.md`.

## 4. What is computed

Per task: c = number of the 64 answers that succeed, for each success definition:
- **valid** (parses, 0 violations);
- **improved** (valid and improvement > 0): the main one;
- **half** (valid and improvement >= 0.5);
- **optimal** (valid and improvement >= 1.0).

Then:
- **pass@k** for k = 1, 4, 8, 16, 64, with the unbiased estimator 1 - C(n-c, k) / C(n, k) (Chen et al. 2021),
  averaged over the 200 tasks, with a bootstrap 95% CI over tasks.
- **Per-task success rate** p = c / 64, binned: never (p = 0), sometimes (0 < p < 1), always (p = 1).
- **Signal share at group size G**: the expected share of GRPO groups whose rewards are not all equal, for G = 4,
  8, 16 (from each task's distribution of 64 rewards). Predicts the "no-signal groups" seen in training.
- **Best-of-64 with the scorer as judge**: mean improvement of each task's best valid answer. An upper bound on
  "sample and pick", for comparison with hillclimb.
- Failure counts over all answers: unparsed, invalid (by rule), worse, same, improved.

Code: `src/rlvr_scheduler/passk.py` (standard library only) + CLI `python -m rlvr_scheduler.passk <config>`;
config `configs/passk_kaggle.yaml`. Outputs in `results/passk/`: `samples.jsonl`, `passk.json`, `passk.md`.

Tests first (test-writer), expected values by hand:
- estimator: n=4, c=1, k=2 -> 1 - C(3,2)/C(4,2) = 0.5; c=0 -> 0; c=n -> 1; k=1 -> c/n;
- signal share: rewards all equal -> 0; two distinct values, half each, G=2 -> 0.5;
- best-of-n: picks the highest valid improvement, invalid answers count as 0.

## 5. Decisions, written before the run (sft row, "improved", temperature 1.0)

| result | reading | next step |
| --- | --- | --- |
| pass@64 < 0.3 | the model rarely finds an improving repair at all | **ability**: steps 3-5 (input, constrained decoding, traces); no RL tweaks |
| pass@64 >= 0.6 and pass@1 < 0.3 | good answers exist but are rare | **RL levers**: G = 8-16, keep "sometimes" tasks only, reward weighted to improvement |
| in between | both | input changes first (cheap), then re-measure |

For sft+rl vs sft:
- pass@1 up, pass@64 flat -> RL sharpened what SFT could already do (as Yue et al. 2025 report for math);
- pass@64 down -> RL narrowed the model (fewer different answers); note for the reward design;
- "valid" up, "improved" flat -> the shortcut, measured directly.

## 6. Prep for the next GRPO run (only if section 5 says RL levers)

- Run sft with n = 16 on the 500 train tasks; keep tasks with 0 < p < 1 for "improved" (difficulty filtering).
- Record how many remain; if under ~150, regenerate more train tasks (new seed range) before filtering.

## 7. Report

`docs/reports/step-11-passk.md`: the pass@k curves (per definition, per model), the never/sometimes/always
bins, signal share vs G, best-of-64 vs hillclimb, and which row of section 5 applies.
