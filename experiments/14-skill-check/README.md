# 14-skill-check: which step of finding a good move can the 0.5B model not learn?

**Status:** done (2026-12-23, Kaggle T4, 1.5 GPU-hours).
**Result:** reading the schedule is learned (P1 92%, P2 94%); counting the gap is not learned at all (P3 27%, at its
baseline); predicting a move (P4 71%), picking the time (P5 47%) and picking the activity (P6 67%, near its
62% baseline) are missing.

## Goal

Exp 13 (H3) showed that an improving answer is almost always in 64 samples, but the optimal one only on 54% of
val v2 tasks, and RL did not change that. Finding a good move takes several small skills. This experiment
measures each one alone, to see where the 0.5B model breaks down. Stage 1 of `docs/plans/next-experiments.md`
(Brief 1).

**Not a gating experiment (owner, 2026-12-23):** all six skills are run and reported side by side. The owner
picks stage 2 from all six results; the plan's "After stage 1" table is a guide, not an automatic rule.

## Setup

- **Compute:** GPU 0 of the Kaggle pair job, six short SFT runs one after another (brief estimate ~2 T4-hours).
  No budget cap (owner, 2026-12-23): the run prints its projected total after each skill and runs to the end. Questions, grading and the report run on the Mac (CPU).
- **Data:** `data/intraday-v1/train.jsonl` (500 tasks, sha256 `76806d12…`) for training, `data/intraday-v2/val.jsonl`
  (200 tasks, sha256 `d07918ac…`) for testing; both checked before use. No test split is read.
- **Model:** for each skill, a fresh LoRA on base Qwen2.5-0.5B (not the Phase 1 SFT model), with the Phase 1 SFT
  recipe: 3 epochs (epoch 3 kept, no checkpoint picking), lr 2e-4, warmup 0.1, batch 2 × accumulation 4,
  LoRA r 16 / alpha 32 / dropout 0.05 on all linear layers, max_length 2304 (never truncated), loss on the
  answer only, fp16 mixed precision, seed 0. Tested greedily, max_new_tokens 160 (P1 answers list up to 24 times; the run checks every target fits).
- **Questions:** the normal task prompt (rules, queues, agents) with its last line (the MOVE answer instruction)
  replaced by the skill question and a one-line answer format. One question per task and skill; which queue,
  slot or activity is asked is drawn with a seed made from the task id and the skill, so it repeats.
- **Answer keys** come only from the reoptimizer's own code: `_productive` (the scorer's count of working
  staff), the codec's decode and apply, and the tiered reward (validator + scorer).

| skill | question | answer format | right when | baseline |
|---|---|---|---|---|
| **P1** spot the problem | Which slots of queue Q are short? | `17:30 17:45` or `none` | exactly the same set | most common train answer |
| **P2** who is away when | Which movable activities cover slot T of queue Q? (T is a slot covered by at least one movable activity of Q) | `a0_b2 a2_b2` | exactly the same set | one random movable activity of Q's agents |
| **P3** count the gap | Spare or missing at slot T of queue Q? (any slot from now on) | `-3`, `0`, `+1` (working − required) | exact | most common train answer |
| **P4** predict a move | Activity A moves to T (a random legal time): what do the slots it touches become? | `17:15 1/1, 17:45 4/2` | exactly the same | the numbers before the move |
| **P5** pick the time | Best new start for activity A? (A has a strictly improving valid move) | `17:15` | valid, and scores as well as A's best single move | a random legal time for A |
| **P6** pick the activity | Which activity is worth moving? | `a1_b2` | it has at least one strictly improving valid single move | a random movable activity |

- P2: an activity covers T if removing it raises `_productive` at T by one.
- P4: the touched slots are the slots of A's queue that its old or new interval overlaps; the numbers are
  required / productive after the move.
- P5 and P6 train on the best single move (earliest time, then smallest id, on ties); grading accepts any
  equally good answer. Only tasks with a strictly improving valid single move are used; counts are reported.

Example (val-160, from the brief): P1 `17:30 17:45`; P2 at 16:15 `a0_b2 a2_b2`; P3 at 17:45 `-3`;
P4 a1_b2 → 17:15 `17:15 1/1, 17:45 4/2`; P5 a1_b2 `17:15`; P6 `a1_b2`.

## Reading rule (written before the run)

Per skill, on the val questions:

- **missing:** accuracy under 80%;
- **not learned at all:** a missing skill within 10 points of its baseline;
- **learned:** otherwise.
- P1 below 80% is flagged "setup suspect" (the prompt already marks short slots with `*`), but does not stop
  the experiment.

Each accuracy gets a bootstrap 95% CI over questions (`scipy.stats.bootstrap`). All six are reported in one
table, with the list of missing skills.

**Limits:** passing means the skill can be learned alone from about 500 examples, not that the Phase 1 SFT model
uses it. One training seed per skill, so a result near a threshold could be training luck.

## Results (val v2, 200 questions per skill)

| skill | accuracy | 95% CI | baseline | label |
|---|---|---|---|---|
| P1 spot the problem | 0.915 | 0.875–0.950 | 0.000 | learned |
| P2 who is away when | 0.940 | 0.905–0.970 | 0.400 | learned |
| P3 count the gap | 0.270 | 0.210–0.330 | 0.285 | **not learned at all** |
| P4 predict a move | 0.710 | 0.645–0.775 | 0.000 | missing |
| P5 pick the time | 0.470 | 0.400–0.540 | 0.225 | missing |
| P6 pick the activity | 0.670 | 0.605–0.735 | 0.620 | **not learned at all** |

`summary.json` has the same numbers. P1 is above 80%, so the setup is not suspect. Every target fit in
`max_new_tokens` 160 (longest: a P1 list of 23 times, 138 tokens). The run took 1.5 T4-hours (projected 1.53 after P1).

## Observations

- **Reading is fine; arithmetic is not.** The model reads which slots are short (P1) and who is away when (P2)
  almost perfectly. But asked for one number, working minus required at a slot (P3), it is no better than always
  answering the most common value. Its answers are near the truth but not on it: about half are off by 1–3
  (looked at after the run). It seems to guess a plausible size rather than count.
- **P4 is partly learned.** 71% from a 0% baseline: it can often update the counts after a move, but not reliably.
  P4 also asks for counts, so its errors may be the same counting weakness as P3 (not checked).
- **Choosing is weak.** P5 doubles its baseline (47% vs 22.5%) but stays under half. P6 barely beats picking a
  random movable activity (67% vs 62%): most activities are worth moving, so the baseline is high and the
  model adds little.
- This fits exp 13: improving answers are easy to sample, optimal ones are not. Finding the optimum needs exact
  counts (P3, P4) to compare moves, and that is what the model lacks.

## Conclusion

The weak link is counting: P3 is not learned at all, and the skills that depend on it (P4, P5, P6) are missing.
Showing the counts in the prompt, so the model doesn't have to compute them, is the direct fix; that is exp 15
(spare and missing staff in the prompt). The owner picks stage 2 from these results.
