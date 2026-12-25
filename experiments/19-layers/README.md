# 19-layers: does teaching the skills in layers beat learning the full task directly?

**Status:** decision rule committed; no run yet.
**Result:** (pending)

## Goal

Exp 17's working steps were mostly false ("short" written for 98% of slots). Exp 14's raw answers suggest the model
copies numbers well (P4: the required number right on 139 of 139 slots) but can't look a slot up silently (P3: the
state right only 41% of the time). Exp 19 asks: if the model is taught to **look up**, **calculate**, **track a
change** and **decide**, one layer after another, and copies the numbers before judging them, does it choose better
moves than when it learns the full task directly? Curriculum SFT only, no RL. Brief:
[`docs/plans/exp-19-layers-brief.md`](../../docs/plans/exp-19-layers-brief.md).

## Setup

- **New full answer format:** a scan (one line per movable activity, by id: the slots it covers now, their
  required/productive numbers and state), `STEPS` (one line per CP-SAT move: the slots it leaves,
  the slots it newly covers, the move, `now` with the new numbers; numbers include the earlier moves), `ANSWER`, then
  exactly today's target. Example:
  ```
  a3_b1 16:00 4/1 short 3
  STEPS
  a3_b1 | 16:00 4/1 short 3 | 15:00 0/3 spare 3 | a3_b1 -> 15:00 | now 16:00 4/2, 15:00 0/2
  ANSWER
  MOVE a3_b1 15:00
  END
  ```
  **Step order, changed from exp 17's (owner, 2026-12-25, before the run):** first only moves that don't overlap
  the agent's other activities or fixed events at that point, then the lowest cost left, then the smallest id. With
  exp 17's order, 39 steps in 38 train tasks overlapped; now 0 (a CPU check).
  An activity's slots are the slots of its queue that its time overlaps. Numbers only from the reoptimizer
  (`_productive`, `score`); exp 14's helpers for movable activities, legal times and improving single moves.
- **Prompt:** today's, only the last line changed. Only the text after `ANSWER` goes to the strict parser.
- **Run A (layers, one LoRA trained further at each layer):**

  | layer | skill | data | passes |
  |---|---|---|---|
  | 1 | look up: numbers of 3 named slots; a third of questions name an activity instead | 2,000 | 1 |
  | 2 | calculate: numbers and state of 3 slots (one short, one spare, one exact when the queue has all) | 2,000 + 500 review | 1 |
  | 3 | track a change: an activity moves to a random legal time that doesn't overlap its agent's other activities or fixed events; the slots it leaves and newly covers, before and after | 2,000 + 500 review | 1 |
  | 4 | decide: best new time for an activity with a strictly improving valid single move; answer = its step line | 1,280 (all that exist) + 500 review | 1 |
  | 5 | full task | 500 + 125 review | 3 |

  Questions from the 500 v1 train schedules, no repeats. Review = questions from the earlier layers (20% of the mix).
  Same learning rate and LoRA as exp 17 (lr 2e-4, warmup 0.1, r 16 / alpha 32 / dropout 0.05 all-linear, seed 0);
  batch 1 × accumulation 8 (examples are up to ~3,000 tokens); a fresh optimizer and warmup at each layer.
- **Check after each layer (A):** 200 greedy questions of that layer on val-100 to val-199 (2 per task; layer 4: 164,
  as some tasks have fewer than 2 eligible activities). Layers 1–3 need 80%; below that, one more pass on 2,000 new
  questions; still below, save everything and stop (a continued session stops at the same layer). Layer 4 is reported only (any time as good as the best counts).
  After layer 5, all four checks again. Each score prints as soon as it is known.
- **Run B (control, other T4 at the same time):** layer 5 only, same 500 full tasks, format and recipe. A and B run
  independently: if A stops, B still finishes and is saved.
- **Tokens:** `max_length` and `max_new_tokens` from an exact count on Kaggle (longest full answer 1,466 characters);
  nothing is truncated; the values used are saved (`tokens.json`) and read by the report.
- **Test:** val-050 to val-099 of val v2, 16 answers each, T = 1.0, seed 0, chunks of 8, for A and B.
- **Baseline:** the first 16 answers of exp 13's `sft` on the same 50 tasks. The metric code reproduces the brief's
  numbers: 1,765 moves, short-slot 55.9%, spare-slot 48.2%, valid 54.0%, improved 30.7%, optimal 8.6%.
- **Data:** v1 train and v2 val, sha256 checked. No test split is read.
- **Compute:** budget 5 GPU-hours for A, 2.5 for B (raised by the owner before the run). Projected totals print after
  layer 1 (A) and after 5 sampled tasks (A and B). Over budget: save and stop. Adapters, check answers, samples and
  status are saved as they go; a new Kaggle session with the old output attached continues instead of retraining.
- **Code:** `exp19.ipynb`, run on Kaggle as a script (`RUN=A` on GPU 0, `RUN=B` on GPU 1), so progress prints live.

## What is measured

For sft, A and B, with 95% intervals by resampling tasks:
1. Short-slot rate and spare-slot rate (exp 17's definitions), valid / improved / optimal on one try.
2. In the full task, on scan and step lines: **look up** (the slot is one that line should list, i.e. one the
   activity covers, leaves or newly covers, and its copied numbers are right), the share of movable activities the
   scan leaves out, **calculate** (the state fits the
   numbers it wrote, even if those are wrong), **track** (`now` numbers right), **decide** (share of moved activities
   its own scan calls short); and for each state, how often it is written and how often it is true.
3. A minus B on improved and on short-slot rate, paired by task.
4. Broken lines, cut-off answers, five good and five bad answers; the layer checks.

## Decision rule (written before the run)

"Works" = short-slot rate at least 75% AND improved not below the baseline's 30.7%.

| result | next |
|---|---|
| A works, and A beats B on improved (95% interval above 0) | layers help: ask the owner about the full run (200 tasks × 64 answers) |
| A works, but does not clearly beat B | copying first may be enough: ask the owner which model gets the full run |
| only B works | the layers did not help: ask the owner about the full run for B |
| neither works, some of look up / calculate / track is under 80% in the full task | that skill does not carry over: stop and discuss |
| neither works, those three are at least 80% | deciding is the gap: stop and discuss (RL on choosing, or a bigger model) |

**Limits:** one training seed; 50 tasks show only large changes; A also gets more training than B, so a gain could
partly come from that.

## Results

(pending)

## Observations

(pending)

## Conclusion

(pending)
