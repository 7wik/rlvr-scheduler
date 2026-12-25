# 17-working-steps: does writing short working steps first help the model choose moves?

**Status:** decision rule committed; no run yet.
**Result:** (pending)

## Goal

Today's SFT model writes valid-looking moves but barely chooses: on val v2 answers that parse, 58% of its moves take
a break off a short slot (random moves: 56%, CP-SAT: 95%), and 51% put it only on slots with spare staff (random 43%,
CP-SAT 93%). Exp 14 showed it reads the schedule but can't count. Exp 17 asks: if the model first writes one short
step line per move (which slot it leaves and its state, that the activity is there, the new slots and their states),
does it choose better? Small run first; brief: [`docs/plans/exp-17-and-19-brief.md`](../../docs/plans/exp-17-and-19-brief.md) (Task 1).

## Setup

- **Answer format** (training target and what the model must write):
  ```
  17:45 short 3 | a1_b2 is there | 17:15 spare 1 | a1_b2 -> 17:15
  ANSWER
  MOVE a1_b2 17:15
  END
  ```
  Step line: `<slot it leaves> <state> | <id> is there | <each new slot> <state> | <id> -> <new start>`. State is
  `short N`, `spare N` or `exact` for the agent's queue, before that move. A lunch leaving several slots names the
  shortest-staffed one (earliest on ties); every newly covered slot is listed; slots it already covered are skipped.
- **Step order:** repeatedly the remaining CP-SAT move that leaves the lowest cost (ties: smallest id); numbers are
  updated after each move, so every line is true when written. 38 of 1,344 CP-SAT moves (37 of 500 tasks) don't
  lower the cost on their own; they are kept, with their true state.
- **Numbers** come only from the reoptimizer: `_productive` (staff counts) and `score` (cost).
- **Prompt:** today's prompt (with `*`), only the last line changed to ask for the steps, then `ANSWER`, then the moves.
- **Parsing:** only the text after `ANSWER` goes to today's strict parser; no `ANSWER` line = parse error. The reward,
  the evaluator and the trainer's per-epoch check all use this.
- **How:** `exp17.ipynb` changes the prompt, target and parser in its own process only; no shared code changes.
- **Training:** exp 13's SFT recipe on the 500 v1 train tasks (3 epochs, epoch 3 = `checkpoint-189` used, lr 2e-4,
  warmup 0.1, LoRA r 16 / alpha 32 / dropout 0.05 all-linear, batch 2 × accum 4, seed 0, per-epoch check on the 10 v1
  val tasks). `max_length` and `max_new_tokens` (at least 512, in both the training and sampling policy) are set from
  an exact token count on Kaggle; nothing is truncated. The `max_new_tokens` used is saved next to the samples
  (`max_new_tokens.json`) and the report reads it, so only answers that really hit the limit count as cut off.
- **Sampling:** `val-000`–`val-049` of val v2, 16 answers each, T = 1.0, top_p 1.0, seed 0, 2 chunks of 8.
- **Data:** v1 train, v1 val, v2 val, sha256 checked first. No test split is read.
- **Compute:** one T4 (pair job, GPU 0), budget 2.5 GPU-hours (raised from the brief's 1.5 by the owner, 2026-12-24,
  before the run). SFT plus 5 sampled tasks are timed; over 2.5 projected, the notebook stops. The notebook runs as a script so progress prints live.
- **Baseline:** the first 16 answers per task of exp 13's `sft` (`results/passk/sft/samples.jsonl`), same 50 tasks.
  The metric code reproduces the brief's numbers on it: 1,731 moves, short-slot 60.0% (95% CI 52.4–68.0%),
  spare-slot 51.2%, valid 56.9%, improved 32.6%, optimal 8.25%.

## What is measured

On answers that parse, per final move, judged on the schedule before any move:
1. **Short-slot rate:** the move takes the activity off at least one short slot (a slot it leaves has gap < 0).
2. **Spare-slot rate:** the move newly covers at least one slot, and all of them had spare staff (gap > 0).

Also: valid, improved and optimal on one try; **step truth** per part, each line judged after applying the earlier
written steps: the slot's state is right; the activity is really there; the targets are right, meaning the listed
slots are exactly the slots the move newly covers (`-` if none) and each has the right state. A line that doesn't
follow the format, or names an impossible time like 25:70, counts as false; the number of bad-format lines is reported; whether the final moves match the
steps; the share cut off (hit `max_new_tokens`) or without `ANSWER`; five good and five bad answers. 95% intervals
resample tasks, not single moves.

## Decision rule (written before the run)

| result | next |
|---|---|
| **Works:** short-slot rate ≥ 75% AND improved is not below the baseline's 32.6% | ask the owner about the full run (200 tasks × 64 answers) |
| **Not "works", and some step part is true less than 80% of the time** | Task 2 (exp 19), teaching those parts |
| **Not "works", but every step part is true at least 80% of the time** | stop: reading isn't the problem; discuss how it compares moves |

**Limits:** one training seed; 50 tasks only show large changes; this run can't tell whether pass@64 optimal improved.

## Results

(pending)

## Observations

(pending)

## Conclusion

(pending)
