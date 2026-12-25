# 17-working-steps: does writing short working steps first help the model choose moves?

**Status:** done (2026-12-24, Kaggle T4, ~0.6 GPU-hours).
**Result:** not "works": short-slot rate 63.0% (sft 60.0%), improved 23.3% (sft 32.6%). The steps are mostly false
(slot state true 22.8%, targets 23.8%), so by the decision rule the next step is Task 2 (exp 19).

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

## Results (val-000–val-049 of val v2, 16 answers each; 95% CIs resample tasks)

| | sft (baseline) | steps (exp 17) |
|---|---|---|
| final moves (answers that parse) | 1,731 | 1,350 |
| **short-slot rate** | 60.0% (52.4–68.0) | **63.0% (55.1–71.2)** |
| spare-slot rate | 51.2% (45.5–56.8) | 42.2% (37.8–46.6) |
| valid, one try | 56.9% (49.1–64.5) | 52.0% (44.1–59.6) |
| **improved, one try** | 32.6% (25.9–39.5) | **23.3% (17.1–29.7)** |
| optimal, one try | 8.3% (4.6–12.5) | 4.1% (1.5–7.4) |
| cut off / no `ANSWER` | 0% / – | 0% / 0% |

Step truth (1,720 step lines; 10 did not follow the format and count as false):

| step part | true |
|---|---|
| slot state right | **22.8%** (19.1–27.0) |
| activity really there | 81.2% (77.0–85.6) |
| targets right (exactly the newly covered slots, right states) | **23.8%** (21.4–26.2) |
| final moves match the steps (688 answers) | 97.1% (95.5–98.4) |

Run: token check longest answer 483 tokens, so `max_new_tokens` 576 (saved, read by the report); longest example 2,361
tokens, `max_length` 2560. SFT 0.28 h (epoch 3 = `checkpoint-189`), sampling ~24 s per task, projected 0.59
GPU-hours (budget 2.5). Raw answers in `results/exp17/` (not in git).

**Five good answers** (valid, improving, every step true):
```
val-002 (+1.00)  18:15 short 2 | a2_b2 is there | 17:15 spare 1 | a2_b2 -> 17:15
val-011 (+0.67)  16:00 short 2 | a2_b2 is there | 17:00 spare 1 | a2_b2 -> 17:00
val-013 (+0.50)  16:00 short 2 | a4_b1 is there | 15:45 spare 1 | a4_b1 -> 15:45
                 18:45 short 2 | a4_b2 is there | 18:15 spare 1 | a4_b2 -> 18:15
val-020 (+1.00)  16:30 short 4 | a1_b2 is there | 17:45 spare 1 | a1_b2 -> 17:45
val-020 (+1.00)  16:30 short 4 | a1_b2 is there | 16:15 spare 1 | a1_b2 -> 16:15
```
**Five bad answers** (not improving, with a wrong slot state; the `ANSWER` part repeats the steps' moves):
```
val-000 (invalid)  17:00 short 2 | a2_lunch is there | 17:45 spare 2, 18:15 spare 1 | a2_lunch -> 17:45
                   13:15 short 1 | a3_lunch is there | 12:30 spare 6 | a3_lunch -> 12:30
val-001 (invalid)  18:45 short 2 | a2_b2 is there | 16:15 spare 1 | a2_b2 -> 16:15
                   16:00 short 1 | a0_lunch is there | 15:30 spare 1, 15:45 spare 1 | a0_lunch -> 15:30
                   (two more lines)
val-002 (−0.67)    18:15 short 1 | a2_b2 is there | 17:30 spare 1 | a2_b2 -> 17:30
val-003 (+0.00)    13:45 short 2 | a0_b1 is there | 14:15 spare 1 | a0_b1 -> 14:15
                   16:15 short 1 | a1_b1 is there | 16:30 spare 1 | a1_b1 -> 16:30
val-004 (−0.33)    17:15 short 2 | a0_b2 is there | 17:45 spare 1 | a0_b2 -> 17:45
```

## Observations

- **The steps look right but are mostly not read from the schedule.** The format is learned (10 of 1,720 lines
  broken; the moves follow the written steps 97% of the time), but the numbers in it are mostly wrong.
- **"short" is written by habit** (looked at after the run): of 1,688 slot states written for real slots, 1,663
  (98.5%) say "short", and only 901 of those slots are short; 423 are exactly staffed and 339 have spare staff. In
  training almost every step leaves a short slot, so the model learned to write "short", not to check.
- **Choosing did not get better.** The short-slot rate barely moved (63.0% vs 60.0%, overlapping CIs), the
  spare-slot rate fell (42.2% vs 51.2%), and fewer answers improve the schedule (23.3% vs 32.6%) or are optimal
  (4.1% vs 8.3%). Writing wrong steps first seems to hurt a little rather than help.
- **"Activity is there" is the one part above 80%** (81.2%): it names an activity that covers the slot it named.
  The weak parts are the counting ones, slot state and targets, the same weakness as P3 in exp 14.
- Limits: one training seed; 50 tasks only show large changes; this run says nothing about pass@64.

## Conclusion

Not "works" (short-slot 63.0% < 75%, improved 23.3% < 32.6%), and two step parts are true far less than 80% of
the time: the slot's state (22.8%) and the targets (23.8%); "activity is there" is 81.2%. By the decision rule the
next step is **Task 2 (exp 19), teaching those parts**: from the brief's table, the slot and target states point to
P3 (and P1), the "after an earlier move" states to P4. Task 2 needs the owner's go.
