# 15-prompt-details: does writing out spare and missing staff help the model find the best move?

**Status:** decision rule committed; no run yet.
**Result:** (pending)

## Goal

Exp 14 showed the 0.5B model reads the staffing numbers (P1 92%) but can't subtract them: asked how many staff
are spare or missing at a slot (P3), it scored 27%, no better than a fixed guess. Exp 15 does that subtraction
for it, in the prompt, and asks whether the SFT model then finds the optimal repair more often. Stage 1 of
`docs/plans/next-experiments.md` (Brief 2). One change only: the prompt.

## Setup

- **The change:** each slot in the queue lines gets its gap after the numbers: `17:30 3/2 -1` (one missing),
  `15:15 3/4 +1` (one spare), nothing when exactly staffed. The `*` short marker is dropped (`-N` says the same).
  The header line explains the signs. Example (val-160, billing):
  ```
  before: 17:00 1/2 17:15 1/2 17:30 3/2* 17:45 4/1*
  after:  17:00 1/2 +1 17:15 1/2 +1 17:30 3/2 -1 17:45 4/1 -3
  ```
  The gap is computed from the question (required, and `_productive`, the scorer's own count), never from the
  CP-SAT answer. It is in both training and sampling prompts. The codec file is unchanged: the notebook swaps
  the queue-line function for this process only.
- **Everything else as exp 13's `sft`:** same 500 v1 train tasks and CP-SAT targets; same SFT recipe (3 epochs,
  lr 2e-4, warmup 0.1, LoRA r 16 / alpha 32 / dropout 0.05 all-linear, batch 2 × accum 4, seed 0, per-epoch
  check on the 10 v1 val tasks), and epoch 3 (`checkpoint-189`) is always used. Only `max_length` rises,
  2304 → 2560, because prompts are up to 11% longer (longest train example ~2,240 tokens, estimated; the run
  measures it and never truncates). Sampling as exp 13: 64 answers per task (4 calls of 16, seeds 0–3),
  T = 1.0, top_p 1.0, 128 new tokens, all 200 val v2 tasks.
- **Data:** `data/intraday-v1/train.jsonl` and `val.jsonl`, `data/intraday-v2/val.jsonl`, sha256 checked first.
  No test split is read.
- **Baseline:** exp 13's `sft` samples (`results/passk/sft/samples.jsonl`, not in git), same val v2 tasks.
- **Compute:** one T4, ~2 T4-hours (brief); budget 2.5. The notebook times SFT plus 5 sampled tasks, prints the
  projected total and stops if it is over 2.5.
- **Code:** `exp15.ipynb`, run on Kaggle (pair job, GPU 0) with `jupyter nbconvert --execute`. The report
  runs on the Mac with `python -m rlvr_scheduler.passk report ... --compare prompt=sft`.

## Decision rule (written before the run; the shared rule in `docs/plans/next-experiments.md`)

`prompt` − `sft` on val v2, paired by task, bootstrap 95% CIs (`scipy.stats.bootstrap`):

- **Helped:** pass@64 "optimal" goes up and its CI is above 0 (finds best moves it couldn't before).
- **Sharpened only:** not helped, but pass@1 "optimal" goes up with its CI above 0. Does not count as helped.
- **Did not help:** neither.

Also reported: valid, improved and half at k = 1, 4, 16, 64, and the optimal share among valid answers
(`sft`: 16.5%).

**Limits:** one training seed, so a small gain could be training luck. It tests one detail (the gap), not
every way of showing the counts.

## Results

(pending)

## Observations

(pending)

## Conclusion

(pending)
