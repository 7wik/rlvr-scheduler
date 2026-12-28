# 20-more-data: does more training data help?

**Status:** done (2026-12-28, Kaggle, val-050..099 × 16 answers). C's 8,000 stage was resumed from checkpoint-1098 in a second session.
**Result:** more data helps both setups, and both are still climbing at 8,000. C beats S (+12.4 points [3.1, 22.1]). Neither beats sft+GRPO with the interval above 0 (C +10.2 [−0.4, 21.4]).

## Goal

Every model so far trained on the same 500 schedules. Exp 20 asks what happens at 2,000, 4,000 and 8,000 schedules,
for the older setup (prompt, then only `MOVE` lines) and for the curriculum (exp 19's format). Only more data, nothing
new to design. Brief: [`docs/plans/exp-20-more-data-brief.md`](../../docs/plans/exp-20-more-data-brief.md).

## Setup

- **Data:** `data/intraday-v3/` (new; v1 and v2 untouched), built by `scripts/make_dataset_v3.py` with v1/v2's
  generator, filters and CP-SAT settings, hillclimb skipped. 8,000 schedules (train-a 2,000, train-b 6,000), seeds
  100000..110667, none shared with an earlier split (fingerprints). Build time 0.03 h on the Mac (4 processes).
  Solver moves: 1: 2,513, 2: 1,984, 3: 1,478, 4: 958, 5+: 1,067. Stages (nested, same schedules in the same order
  for both runs): 2,000 = train-a; 4,000 = + the first 2,000 of train-b; 8,000 = + the rest.
- **Run S (GPU 0), the older setup:** base model, fresh LoRA, one example per schedule, CP-SAT's answer as `MOVE`
  lines (Phase 1's target). Its 500 point is `sft` (exp 13).
- **Run C (GPU 1), the curriculum:** starts from exp 19's `A/layer3/adapter` (after look up, calculate, track), exp 19's
  format unchanged. Per schedule one decide question (exp 19's `q_decide`, one random eligible activity) and one full
  answer. Stage 1: the decide questions, then the full answers; later stages: the new schedules' decide and full
  examples shuffled together. Plus 10% review questions from layers 1 to 3 (exp 19's saved questions). Its 500 point
  is exp 19's `A`.
- **Training:** exp 19's recipe (lr 2e-4, batch 1 × 8, LoRA r16 / alpha 32 / dropout 0.05 / all-linear, fp16, seed 0),
  one pass over the data. One trainer per run over all stages, so each stage continues the last one's adapter and
  optimizer state; constant learning rate after one warmup (the 500 points used a decaying schedule). Token limits
  from an exact count, so nothing is cut off.
- **Tests after each stage:** val-050..099, 16 answers, T 1.0, seed 0 (the sampling code of exps 18 and 19); the first
  50 schedules of train-a, 4 answers each; one greedy answer per val schedule; C only: exp 19's 164 decide questions.
  Training loss logged. Val and test sets do not change; nothing from val v2 is trained on; test v1 stays closed.
- **Compute:** budget 7 hours of wall time per GPU. First a timing check (100 training examples, 2 sampled tasks).
  Over budget: finish the stages that fit, save, stop. S and C are separate processes; adapter, optimizer state,
  checks and samples are saved after each stage.
- **Code:** `exp20.ipynb`, reusing exp 19's and exp 18's cells. No `src/` changes.

## What is measured

One table with every model so far (sft, old sft+GRPO, A, B, A+GRPO, B+GRPO, S and C at each stage; Phase 1's GRPO-only
model answered `END` on every schedule):
1. valid, improved, made worse, half, optimal on one try and within 16; optimal among valid;
2. right break (moves off a short slot), right place (only spare slots), moves per answer;
3. the same, split by the number of solver moves: 1, 2, 3 or more;
4. C only: exp 19's 164 decide questions after each stage;
5. training schedules (first 50 of train-a, 4 answers): low on both = still learning; high on training, low on val =
   memorizing;
6. one greedy answer per val schedule, its own column (earlier models: missing).

Plus a plot for the blog: `improved` and right place against 500, 2,000, 4,000 and 8,000 schedules, for S and C, with
old sft+GRPO and CP-SAT as lines and 95% intervals.

## Decision rule (written before the run)

Main measure: `improved`, one try, paired by task, 95% intervals.

1. **More data helps a setup** if 8,000 beats its 500 point (`sft` for S, `A` for C) with the interval above 0. It is
   **still climbing** if 4,000 to 8,000 gains at least 3 points.
2. **One setup is better** if C − S at 8,000 has its interval on one side of 0. Else a tie.
3. **SFT with more data beats SFT + RL with little data** if S or C at 8,000 beats old sft+GRPO (.463) with the
   interval above 0.

Next: setups still climbing go to 20,000 (the owner's OK first). If nothing climbs, the limit is the model or the
format, not the data.

**Limits:** one training seed; the 50 test tasks have been used in several comparisons; C trains on more examples per
schedule than S and starts from about 7,000 skill examples; the 500 points used a different learning-rate schedule.

## Results

val-050..099, 16 answers each, `improved` with 95% interval. The full table is in `summary.json` and the plot in `plot.png`.

| model | valid | improved | made worse | optimal |
| --- | --- | --- | --- | --- |
| sft (old, 500) | .540 | .307 [.236, .380] | .114 | .086 |
| sft_rl (old) | .771 | .463 [.367, .557] | .212 | .135 |
| A (old, C's start) | .495 | .331 [.254, .412] | .091 | .147 |
| S 2,000 | .556 | .321 [.261, .384] | .136 | .100 |
| S 4,000 | .711 | .389 [.323, .455] | .131 | .122 |
| S 8,000 | .718 | .441 [.375, .507] | .064 | .146 |
| C 2,000 | .489 | .390 [.311, .472] | .056 | .240 |
| C 4,000 | .556 | .490 [.412, .568] | .024 | .281 |
| C 8,000 | .623 | .565 | .030 | .364 |

Improved, split by the number of solver moves (1 / 2 / 3+): S 8,000 .426 / .486 / .435; C 8,000 .812 / .562 / .391;
sft_rl .489 / .458 / .445.

Decision rule (paired differences in `improved`):
1. **More data helps both.** S 8,000 − sft: +.134 [.060, .205]. C 8,000 − A: +.234 [.167, .305]. **Both still climb**
   from 4,000 to 8,000: S +.052 [−.002, .104], C +.075 [.017, .135]. Both are above the 3-point bar.
2. **C is better than S** at 8,000: +.124 [.031, .221].
3. **Neither beats sft+GRPO:** S −.021 [−.109, .066]. C +.102 [−.004, .214] is just short, because its interval
   touches 0.

Next (from the rule): both setups are still climbing, so both would go to 20,000. That needs the owner's OK first.

Compute: S took 1.58 h for all three stages. C's first session stopped after stage 2 at 3.71 h. Its budget check
projected 11.1 h from the speed of the first 100 examples (2.6 s each), but stage 2 measured 0.50 s per example. The
second session resumed from checkpoint-1098 and took 2.39 h. It used stage 2's measured speed, which projected
2.29 h. Checks in that session: the optimizer, scheduler and RNG state were found; the trainer skipped exactly the
8,784 stage 1–2 examples; the first example trained was stage 3's first; the loss carried on (.022–.024 before step
1098, .019–.022 after); the learning rate stayed at 2e-4.

## Observations

(pending)

## Conclusion

(pending)
