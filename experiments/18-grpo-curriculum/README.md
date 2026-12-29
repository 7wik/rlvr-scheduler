# 18-grpo-curriculum: does GRPO fix the curriculum model's rule-breaking?

**Status:** done (2026-12-28, Kaggle, 50 val tasks × 16 answers).
**Result:** rule line 1 holds, 2 and 3 don't. GRPO helps the curriculum model (A+GRPO improved .471 vs A .331, +.140
[+.095, +.184]), but A+GRPO does not beat the old sft+GRPO (+.009 [−.078, +.100]) or B+GRPO (−.008 [−.092, +.080]).
As in Phase 1, RL taught mostly rule-following: the reward gain is all "follows the rules more". Next, per the rule:
stop tuning GRPO; generate more schedules for the "decide" layer.

## Goal

GRPO raised the old model's valid rate from 54% to 77% but hardly changed how good its valid answers were. Exp 19's
curriculum model (A) chooses better when it follows the rules (optimal within 16 tries: 48% of tasks, old GRPO 34%),
but breaks a timing rule in half its answers (valid 49.5%). **Does GRPO fix the rule-breaking while keeping, or
improving, the better choices?** Brief: [`docs/plans/exp-18-grpo-curriculum-brief.md`](../../docs/plans/exp-18-grpo-curriculum-brief.md).

## Setup

- **Two runs side by side:** `A+GRPO` on GPU 0 starts from exp 19's `A/layer5/adapter`; `B+GRPO` on GPU 1 starts
  from `B/layer5/adapter`. B is the control: does the curriculum still matter after RL?
- **Trainer:** the existing `TRLGRPO`, unchanged: it merges the start adapter into the weights and trains a fresh
  LoRA, with KL measured against the start model.
- **Phase 1's settings and reward** (`configs/tiny_kaggle_sft_rl.yaml`): 4 prompts × 4 answers per step, KL 0.04,
  lr 1e-5, T 1.0, seed 0, v1 train (500 tasks), tiered reward against the optimum. Two differences:
  - answers may be 1,152 tokens long (exp 19's token check), both in training and in sampling;
  - **100 steps, and the step-100 checkpoint is the one tested** (as for the old model). The trainer's own pick uses
    10 val tasks and is too noisy, so `checkpoint-100` is loaded explicitly.
- **Format:** exp 19's full answer (scan, `STEPS`, `ANSWER`, moves), through the same in-process patches of
  `EditCodec.encode` / `decode` (run straight from `exp19.ipynb`). Only the text after `ANSWER` is scored.
- **Every sampled training answer is saved** to `rollouts.jsonl` (step, task, text, reward, parsed, violations,
  improvement), by wrapping the reward function the trainer builds.
- **Test:** val-050..099, 16 answers, T 1.0, seed 0: the same sampling as exp 19.
- **Checks before the GPU:** CPU checks (metric code reproduces exp 19's table; reward tiers through the patched
  codec; a training prompt and a group of A's answers with rewards; wrapper = unwrapped rewards). On the GPU first:
  5 training steps per model in a throwaway folder, printing seconds per step, peak memory, answer lengths and the
  projected total; the start model's greedy result on the 10 v1 val tasks must match the trainer's step-0 eval.
- **Compute:** budget 4 hours of wall time per GPU; over that, save and stop. Out of memory: `MICRO_BATCH` 1 (still
  16 answers per step), noted here; if it still runs out, stop. Checkpoints every 25 steps; a new Kaggle session
  continues from the latest. Stop early only if the no-op rate is above 50% for 10 steps in a row (the `END`
  collapse), and report that as the result.
- **Code:** `exp18.ipynb`, run on Kaggle as a script (`RUN=A` on GPU 0, `RUN=B` on GPU 1).

## What is measured

For sft, old sft+GRPO, A, B, A+GRPO and B+GRPO, with paired 95% intervals by resampling tasks:
1. valid, improved, half, optimal on one try and within 16;
2. optimal among valid and improved among valid (ratio of totals, recomputed in each resample);
3. short-slot and spare-slot rates, number of moves, no-op rate, mean change in start time;
4. are the notes still true: look up, calculate, track, decide (as in exp 19);
5. training curves from the rollouts: reward, valid rate, improvement among valid, length, KL; the reward gain
   split into "follows the rules more" and "better among rule-following answers" (as in H1);
6. five good and five bad answers per model.

## Decision rule (written before the run)

Each line needs a paired 95% interval of the difference entirely above 0.

1. **GRPO helps the curriculum model:** A+GRPO beats A on `improved`, one try.
2. **New best model:** A+GRPO also beats the old sft+GRPO on `improved`, one try (.463).
3. **The curriculum still matters after RL:** A+GRPO beats B+GRPO on `improved`, one try.

"Better choices, not only more obedience" is claimed only if optimal among valid for A+GRPO is above the old
sft+GRPO's, with the interval above 0. A rise in `valid` alone is never called a success.

| Outcome | Next |
|---|---|
| 1 and 2 hold | Confirm once on the other 150 val tasks, then Qwen2.5-1.5B with and without the curriculum |
| 1 holds, 2 doesn't | RL again taught mostly rules. Stop tuning GRPO; generate more schedules for the "decide" layer |
| 1 doesn't hold | Read the rollouts, write it up, same next step: more "decide" data. No GRPO setting sweep |

**Limits:** these 50 tasks have now been used in several comparisons, and there is one training seed per model. No
result here is final before the 150-task confirmation.

## Results

Run on Kaggle (two T4s side by side, about 2.5 h wall time; budget 4 h per GPU). Both step-0 checks were exact
("same"): the merged start model gives the start adapter's greedy result on the 10 v1 val tasks. Timing: A 69 s and
B 66 s per step, peak 5.1 GiB, so `MICRO_BATCH` stayed at 2. No collapse (no-op rate never above 50%). Training
1.95 h (A) and 1.79 h (B), sampling 33–40 s (A) and 29–32 s (B) per task. `checkpoint-100` is tested (the trainer's
own pick would have been step 75 for both).

Test: val-050..099, 16 answers per task (800 per model), T 1.0. 95% intervals resample tasks.

| one try | sft | sft+GRPO (old) | A | B | **A+GRPO** | B+GRPO |
|---|---|---|---|---|---|---|
| valid | .540 | .771 | .495 | .490 | .715 [.642, .784] | .889 [.843, .929] |
| improved | .307 | .463 | .331 | .284 | **.471** [.389, .551] | .479 [.388, .571] |
| half | .190 | .297 | .261 | .209 | .320 [.235, .409] | .231 [.145, .328] |
| optimal | .086 | .135 | .147 | .119 | .160 [.086, .244] | .125 [.055, .210] |
| optimal within 16 (share of tasks) | .32 | .34 | .48 | .40 | .38 [.24, .52] | .20 [.10, .32] |
| optimal among valid | .160 | .175 | .298 | .242 | .224 [.127, .328] | .141 [.062, .234] |
| improved among valid | .569 | .600 | .669 | .579 | .659 [.563, .749] | .539 [.439, .637] |
| short-slot (per move) | .559 | .554 | .881 | .760 | .938 [.913, .962] | .846 [.786, .903] |
| spare-slot (per move) | .482 | .502 | .377 | .381 | .393 [.334, .451] | .365 [.285, .442] |
| moves | 1,765 | 2,138 | 1,614 | 1,510 | 1,246 | 916 |
| no-op | .026 | .009 | .000 | .003 | .005 | .005 |
| mean start change (min per move) | −26 | −17 | −32 | −24 | −25 | −2 |

**Decision rule (paired differences, 95% intervals):**

| line | difference | interval | holds? |
|---|---|---|---|
| 1. A+GRPO − A, improved | +.140 | [+.095, +.184] | **yes** |
| 2. A+GRPO − old sft+GRPO, improved | +.009 | [−.078, +.100] | no |
| 3. A+GRPO − B+GRPO, improved | −.008 | [−.092, +.080] | no |
| better choices: A+GRPO − old sft+GRPO, optimal among valid | +.049 | [−.041, +.147] | no |
| (B+GRPO − B, improved) | +.195 | [+.113, +.275] | (not in the rule) |

**Are the notes still true? (full answers)**

| | A | B | A+GRPO | B+GRPO |
|---|---|---|---|---|
| look up | .955 | .946 | .971 | .970 |
| calculate | 1.000 | .996 | 1.000 | .999 |
| track | .881 | .870 | .922 | .922 |
| decide (moved activity's scan says short) | .899 | .772 | .962 | .871 |
| movable activities the scan leaves out | .006 | .004 | .007 | .005 |
| no `ANSWER` / cut off | .004 / 0 | .003 / 0 | .003 / 0 | 0 / 0 |

**Training (rollouts, first 10 vs last 10 steps; split as in H1):**

| | valid | reward gain | follows the rules more | better among valid | rest (invalid answers) |
|---|---|---|---|---|---|
| A+GRPO | .55 → .70 | +.149 | +.152 | −.024 | +.022 |
| B+GRPO | .51 → .86 | +.264 | +.329 | −.076 | +.011 |

Answers got shorter during training (A about 500 → 260 tokens, B about 400 → 230); KL stayed small (at most
about 0.009). Per-step numbers are noisy (16 answers a step). TRL's `clipped_ratio` showed 0.0625 on most steps, but
only 1 (A) and 2 (B) of the 1,600 rollouts reached 1,152 tokens: it seems to count answers that stop at `END`
without an end-of-text token.

## Observations

- **GRPO again taught the rules, not better choices.** Valid rose a lot (A .495 → .715, B .490 → .889), and in
  training the whole reward gain is "follows the rules more"; quality among valid answers went slightly down. The
  same as Phase 1's H1 result.
- **It got there partly by moving less.** Moves fell from 1,614 to 1,246 (A) and 1,510 to 916 (B). B+GRPO barely
  shifts start times at all (−2 min per move, vs −24 before): fewer, smaller moves break fewer rules.
- **The curriculum's edge in choosing shrank after RL.** Before GRPO, A found an optimal answer within 16 tries on
  48% of tasks; after, 38% (B: 40% → 20%). Optimal among valid fell too (A .298 → .224, B .242 → .141). RL narrowed
  the answers towards safe ones, as in exp 13 (pass@1 up, pass@k flat or down).
- **A+GRPO still chooses which activity to move better than B+GRPO** (short-slot .938 vs .846, decide .962 vs .871,
  optimal among valid .224 vs .141), but that no longer shows in `improved`, where B+GRPO's higher valid rate makes
  up for it.
- **The notes stayed true and got a little better** (track .881 → .922, decide .899 → .962 for A).
- **Where to put the activity is still the weak part:** spare-slot is .393 for A+GRPO, below sft's .482.

Good answers (A+GRPO, optimal; STEPS part and answer):
```
val-053  a3_b2 | 17:00 3/1 short 2 | 16:00 1/2 spare 1 | a3_b2 -> 16:00 | now 17:00 3/2, 16:00 1/1      MOVE a3_b2 16:00
val-061  a2_b2 | 14:30 2/0 short 2 | 15:30 0/1 spare 1 | a2_b2 -> 15:30 | now 14:30 2/1, 15:30 0/0      MOVE a2_b2 15:30
val-068  a3_b2 | 15:45 3/1 short 2 | 15:15 0/2 spare 2 | a3_b2 -> 15:15 | now 15:45 3/2, 15:15 0/1      MOVE a3_b2 15:15
val-072  a1_b2 | 17:30 3/0 short 3 | 16:15 0/2 spare 2 | a1_b2 -> 16:15 | now 17:30 3/1, 16:15 0/1      MOVE a1_b2 16:15
val-094  a1_b2 | 15:45 4/0 short 4 | 13:30 1/3 spare 2 | a1_b2 -> 13:30 | now 15:45 4/1, 13:30 1/2      MOVE a1_b2 13:30
```
Bad answers (A+GRPO, invalid: the right slot to leave, but a new time that breaks a timing rule, often not spare):
```
val-054  a4_b2 | 17:15 2/0 short 2 | 15:30 2/2 exact   | a4_b2 -> 15:30 | now 17:15 2/1, 15:30 2/1      2 broken rules
val-055  a1_b2 | 16:45 1/0 short 1 | 15:15 1/1 exact   | a1_b2 -> 15:15 | now 16:45 1/1, 15:15 1/0      1 broken rule
val-061  a2_b2 | 14:30 2/0 short 2 | 14:15 1/1 exact   | a2_b2 -> 14:15 | now 14:30 2/1, 14:15 1/0      1 broken rule
val-062  a2_b2 | 15:30 1/0 short 1 | 15:15 1/1 exact   | a2_b2 -> 15:15 | now 15:30 1/1, 15:15 1/1      1 broken rule
val-071  a3_b2 | 18:00 2/0 short 2 | 17:00 2/0 short 2 | a3_b2 -> 17:00 | now 18:00 2/1, 17:00 2/1      2 broken rules
```
B+GRPO's examples are in `summary.json`.

## Conclusion

By the rule written before the run: **1 holds, 2 doesn't** → "RL again taught mostly rules. Stop tuning GRPO;
generate more schedules for the 'decide' layer." Line 3 also fails: after RL, the curriculum model is no better than
the full-task-only model on `improved`. No GRPO setting sweep. Limits: these 50 tasks have been used in several
comparisons, one training seed per model, and nothing here is final before a 150-task confirmation (which the rule
only calls for if 1 and 2 hold). Raw answers, rollouts and checkpoints are in `results/exp18/` (git-ignored);
numbers in `summary.json`.
