# 14-skill-check: which step of finding a good move can the 0.5B model not learn?

**Status:** reading rule committed; no run yet.
**Result:** (pending)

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

## Observations

(pending)

## Conclusion

(pending)
