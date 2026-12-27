# 19-layers: does teaching the skills in layers beat learning the full task directly?

**Status:** done (2026-12-25, Kaggle, 50 val tasks × 16 answers).
**Result:** A (layers) works and beats B on improved (+4.7 points, 95% interval +0.6 to +9.3); short-slot 88.1% vs
sft 55.9%. But A breaks a rule in half its answers (valid 49.5%), and the old sft+GRPO model still leads on
improved (46.3%). The rule says: ask about the full run; the owner chose exp 18 (GRPO on A and B) instead.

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

Run on Kaggle (two T4s, about 2.9 h wall time; A and B side by side), within budget. Test: val-050..099, 16 answers
per task (800 per model), T 1.0. sft and sft_rl are exp 13's models (first 16 of their 64 answers, max 128 tokens);
A and B allow 1,152 tokens (no answer was cut off). 95% intervals resample tasks.

| one try | sft | sft_rl (old GRPO) | **A (layers)** | B (full task only) |
|---|---|---|---|---|
| valid | .540 [.466, .615] | .771 [.703, .836] | .495 [.407, .583] | .490 [.414, .566] |
| improved | .307 [.236, .380] | .463 [.367, .557] | **.331** [.254, .412] | .284 [.219, .352] |
| optimal | .086 [.041, .140] | .135 [.062, .220] | **.147** [.085, .219] | .119 [.062, .185] |
| optimal within 16 (share of tasks) | .32 | .34 | **.48** | .40 |
| short-slot (per move) | .559 [.489, .629] | .554 [.487, .625] | **.881** [.847, .914] | .760 [.701, .817] |
| spare-slot (per move) | .482 [.432, .528] | .502 [.442, .559] | .377 [.326, .426] | .381 [.334, .430] |
| moves | 1,765 | 2,138 | 1,614 | 1,510 |

**A minus B, paired by task:** improved +.047 [+.006, +.093]; short-slot +.121 [+.076, +.171].

**Are the notes true? (full answers)**

| | A | B |
|---|---|---|
| look up (right slot, right numbers) | .955 | .946 |
| calculate (state fits the written numbers) | 1.000 | .996 |
| track (`now` numbers right) | .881 | .870 |
| decide (moved activity's scan says short) | .899 | .772 |
| movable activities the scan leaves out | .006 | .004 |
| broken lines | 58 of 5,661 | 36 of 5,448 |
| no `ANSWER` | .004 | .003 |

**Layer checks (A, 200 val-100..199 questions each; layer 4: 164):**

| layer | right after the layer | after layer 5 |
|---|---|---|
| 1 look up | 99.5% | 100% |
| 2 calculate | 100% | 100% |
| 3 track a change | 97.5% | 94.0% |
| 4 decide (a best-scoring time) | 40.9% | 43.9% |

No layer needed a retry. Training time: A 1.6 h over five layers, B 0.25 h; sampling about 0.6 h each.

## Observations

- **The notes are now true.** Exp 17's steps were mostly false (slot state right 22.8%); here look up, calculate and
  track are 87–100% in both models. Writing the numbers before judging them is what fixed it: B, which never saw
  the layers, does almost as well on the notes.
- **The layers help choosing which activity to move.** A moves an activity out of a short slot 88% of the time (B
  76%, sft 56%), and finds an optimal answer within 16 tries on 48% of tasks (B 40%, sft 32%).
- **Choosing where to put it is still weak.** Layer 4 (pick a best-scoring time) never got past 44%, and only 38%
  of A's moves land only in spare slots (sft 48%).
- **Rule-breaking is the main loss, and the notes say nothing about the rules.** Of A's 539 broken rules in 277
  invalid answers: 181 "need 1 break before / 1 after lunch" (P4), 126 lunch outside its window (P3), 228 too
  little time between two activities (P5). These are the timing rules the validator checks, not slot counts. B has
  the same mix. The old GRPO model breaks far fewer (222 in 159 answers), which suggests RL teaches these rules.

Good answers (A, optimal; STEPS part and answer, scan left out):
```
val-053  a3_b2 | 17:00 3/1 short 2 | 16:45 0/2 spare 2 | a3_b2 -> 16:45 | now 17:00 3/2, 16:45 0/1      MOVE a3_b2 16:45
val-061  a2_b2 | 14:30 2/0 short 2 | 15:30 0/1 spare 1 | a2_b2 -> 15:30 | now 14:30 2/1, 15:30 0/0      MOVE a2_b2 15:30
val-068  a3_b2 | 15:45 3/1 short 2 | 15:15 0/2 spare 2 | a3_b2 -> 15:15 | now 15:45 3/2, 15:15 0/1      MOVE a3_b2 15:15
val-072  a1_b2 | 17:30 3/0 short 3 | 17:45 0/1 spare 1 | a1_b2 -> 17:45 | now 17:30 3/1, 17:45 0/0      MOVE a1_b2 17:45
val-094  a1_b2 | 15:45 4/0 short 4 | 13:30 1/3 spare 2 | a1_b2 -> 13:30 | now 15:45 4/1, 13:30 1/2      MOVE a1_b2 13:30
```
Bad answers (A, invalid: right slot to leave, but the new time breaks a timing rule or lands where it isn't spare):
```
val-054  a4_b2 | 17:15 2/0 short 2 | 16:00 0/0 exact   | a4_b2 -> 16:00 | now 17:15 2/1, 16:00 0/1      2 broken rules
val-062  a2_b2 | 15:30 1/0 short 1 | 15:15 1/1 exact   | a2_b2 -> 15:15 | now 15:30 1/1, 15:15 1/1      1 broken rule
val-065  a2_b2 | 15:15 3/0 short 3 | 14:15 1/1 exact   | a2_b2 -> 14:15 | now 15:15 3/1, 14:15 1/0      2 broken rules
val-073  a1_b2 | 18:15 2/0 short 2 | 16:00 3/3 exact   | a1_b2 -> 16:00 | now 18:15 2/1, 16:00 3/2      2 broken rules
val-099  a5_b2 | 18:45 4/0 short 4 | 17:00 5/1 short 4 | a5_b2 -> 17:00 | now 18:45 4/1, 17:00 5/0      1 broken rule
```
In val-062, `now 15:15 1/1` should read `1/0` (moving in takes a slot below required): a track mistake.

## Conclusion

By the rule written before the run: **A works, and A beats B on improved** → layers help; ask the owner about the
full run. The owner chose instead to run GRPO on both models (exp 18,
[`docs/plans/exp-18-grpo-curriculum-brief.md`](../../docs/plans/exp-18-grpo-curriculum-brief.md)): A chooses better
but breaks a timing rule in half its answers, and GRPO raised the old model's valid rate from 54% to 77%. Limits as
above: one seed, 50 tasks, and A got more training than B. Raw answers, adapters and checks are in `results/exp19/`
(git-ignored; the layer-5 adapters are exp 18's starting point and must be kept). Numbers: `summary.json`.
