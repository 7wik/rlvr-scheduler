# 12-h1-reward: does the reward pay validity more than coverage? (H1)

**Status:** done (2026-12-19). Decision rule committed first (`09b9adb`), then computed.
**Result:** H1 **supported by the rule as written** (Δv 0.060 > Δq 0.024 of Δ 0.084), but weak: Δ's 95% interval
includes 0, and the validity gain did not come from the `END` shortcut (2 no-ops in 50). Post hoc, 50 tasks.

**Post hoc.** Everything here is computed after the final test table was seen (2026-12-10). The outcome counts
per bin for SFT and SFT+RL are already known from `docs/reports/final/post_hoc_analysis.md`. The reward split
below had not been computed. This rule was written and committed (`09b9adb`) before computing it.

## Goal

Hypothesis H1: our reward makes "become valid" easier to earn than "improve coverage". An invalid answer gets
−0.5 and `END` (change nothing) gets 0.0, so a model that gives up gains a sure +0.5. Real improvement pays
from 0 to 1.0, but only bit by bit and only when the edit is valid. If H1 holds, RL mostly learns to stop
being wrong rather than to schedule better, and the next fix belongs in the reward, not in training.

## Setup

- **Compute:** CPU only. No GPU, no retraining, no new model generations.
- **Data:** the saved `sft-only` and `sft+rl` rows of `docs/reports/final/tasks.jsonl` (50 test-v1 tasks each).
  The reward is the stored `breakdown.total`, from `TieredReward` with `reference: optimum`.
- **Not done:** the brief's part (3), the reward split during GRPO training. GRPO rollouts were not saved.
- **Scope:** this compares the two finished models on test tasks, so it measures what carried over to new tasks,
  not what RL learned while training. The direct test of H1 is part (3), which needs saved GRPO rollouts.

### Reward split (used by the decision rule)

Every reward splits exactly into two parts:

- validity part `v`: −1.0 if unparsed, −0.5 if invalid, 0 if valid;
- improvement part `q`: the clipped improvement if valid (−0.4 .. 1.0), else 0.

So `reward = v + q` for every answer (checked exactly, per row). Over the 50 tasks, the mean reward gap
SFT+RL − SFT is `Δ = Δv + Δq`: `Δv` is the gain from fewer broken answers, `Δq` the gain from better ones.

### Observations computed

1. **Reward per outcome bin** (optimal, better, same, worse, invalid, unparsed, no-op) for SFT and SFT+RL:
   count, mean reward, total reward. Plus a table of how each task moved between bins from SFT to SFT+RL.
2. **Reward split:** `Δ`, `Δv`, `Δq`, each with a paired bootstrap 95% interval (`scipy.stats.bootstrap`).
3. **Prize vs shortcut, from saved answers (brief part 2, option a).** The best valid answer (CP-SAT) always
   scores 1.0 and `END` 0.0, so that gap is 1.0 on every task by construction; reported as such. Alongside it,
   per task, the reward the saved valid answers actually earned (SFT, SFT+RL, hillclimb), next to the +0.5
   that `END` gives over an invalid answer.
4. **Best single move (brief part 2, option b), a separate observation.** For each test-v1 task, every
   one-line answer `MOVE <movable activity> <HH:MM>` + `END` on the placement grid is scored with the same
   `TieredReward`; the parser and validator decide what is legal. Reported per task: the best single-move
   reward, and how many legal single moves improve coverage at all. This shows what the easiest step up pays.
   It re-uses the test-v1 **instances** (no model is evaluated, nothing is tuned); the sha256 of
   `data/intraday-v1/test.jsonl` is checked against the data README first. It does not feed the decision rule.

## Decision rule

Written before computing the reward split. Judged on observation 2 only.

- **H1 supported** if `Δ > 0` and `Δv > Δq` (more than half of the reward SFT+RL gained over SFT comes from
  fewer unparsed or invalid answers).
- **H1 not supported** if `Δ > 0` and `Δv ≤ Δq`.
- **Inconclusive** if `Δ ≤ 0`: there is no gain to explain. `Δv` and `Δq` are still reported.

There is no minimum size for `Δ`. With 50 tasks the bootstrap intervals are expected to be wide, so the verdict
describes this one table; it is not a significance claim.


## Observations

All numbers are from `summary.json`, written by `python scripts/h1_reward.py` (tests:
`tests/test_h1_reward.py`, written before the code). Every stored reward split exactly into `v + q`.

### 1. Reward per outcome bin (50 tasks)

| bin | SFT n | SFT total reward | SFT+RL n | SFT+RL total reward |
| --- | --- | --- | --- | --- |
| optimal | 9 | 9.0 | 7 | 7.0 |
| better | 14 | 7.62 | 21 | 10.87 |
| same | 7 | 0.0 | 3 | 0.0 |
| worse | 6 | −2.40 | 7 | −2.46 |
| invalid | 12 | −6.0 | 10 | −5.0 |
| unparsed | 2 | −2.0 | 0 | 0.0 |
| no-op (`END`) | 0 | 0.0 | 2 | 0.0 |
| **mean reward** | | **0.124** | | **0.208** |

Each "A → B" below means: on that task, SFT's answer was A and SFT+RL's answer was B. The input schedule is
valid on every task; "invalid" always describes a model's answer. Tasks move in both directions. The most common moves are better → better (10),
invalid → better (6), invalid → invalid (4) and optimal → optimal (4). Broken → fixed: 9 tasks (6 invalid →
better, 1 invalid → optimal, 1 invalid → same, 1 unparsed → worse). Fixed → broken: 5 tasks (2 optimal, 1 better,
1 worse, 1 same → invalid). Only 2 SFT+RL answers are `END` (from better and optimal SFT answers).
Full table: `summary.json` → `obs1_bin_moves`.

### 2. Reward split (the decision rule)

| | mean (SFT+RL − SFT) | 95% paired bootstrap interval |
| --- | --- | --- |
| Δ (total) | 0.084 | [−0.116, 0.283] |
| Δv (validity) | 0.060 | [−0.020, 0.150] |
| Δq (improvement) | 0.024 | [−0.133, 0.182] |

Δ > 0 and Δv > Δq, so by the rule: **supported**. About 72% of the gain is in the validity part. All three
intervals include 0.

### 3. Prize vs shortcut, from saved answers (brief part 2, option a)

The best valid answer minus `END` is 1.0 on every task, by construction. The shortcut, `END` minus invalid, is
0.5. What valid answers actually earned:

| row | valid answers | mean reward when valid | median | valid and > 0.5 | valid and > 0 |
| --- | --- | --- | --- | --- | --- |
| SFT | 36 | 0.395 | 0.500 | 17 | 23 |
| SFT+RL | 40 | 0.385 | 0.426 | 19 | 28 |
| hillclimb | 50 | 0.985 | 1.000 | 49 | 50 |

SFT+RL has 4 more valid answers, and its valid answers earn about the same as SFT's.

### 4. Best single move per task (brief part 2, option b; separate, not in the rule)

Over the 50 test-v1 instances (sha256 checked), scoring every legal one-line `MOVE` with the same reward:

- every task has a legal improving single move; the best one earns mean 0.691, median 0.696, min 0.2, max 1.0;
- on 30 of 50 tasks the best single move earns more than 0.5 (more than the `END` shortcut pays);
- on 17 of 50 tasks one move reaches the optimum (reward 1.0);
- only 18% of legal single moves improve coverage at all, so a random single move rarely pays.

### 5. Coverage (added after the first results; post hoc)

The coverage score in effect per task (a broken answer leaves the published schedule in place; lower is
better). "Gap closed" is the share of the total possible gain (published → CP-SAT) over the 50 tasks.

| row | total score | gap closed | improved / unchanged / worse |
| --- | --- | --- | --- |
| published (no-op) | 5003.5 | 0% | 0 / 50 / 0 |
| SFT | 4873.0 | 25.1% | 23 / 21 / 6 |
| SFT+RL | 4851.5 | 29.3% | 28 / 15 / 7 |
| hillclimb | 4496.5 | 97.7% | 50 / 0 / 0 |
| CP-SAT | 4484.5 | 100% | 50 / 0 / 0 |

Head to head, SFT+RL has better coverage on 19 tasks, SFT on 17, tie on 14. The totals include intervals
before the reoptimization time, which no answer can change; that part cancels in "gap closed".

## Conclusion

By the pre-registered rule H1 is supported: most of SFT+RL's small gain over SFT is in the validity part.
Four things limit what that means:

1. **The gain itself is not distinguishable from zero** (Δ interval [−0.116, 0.283] on 50 tasks), so this
   describes one table, as the rule said it would.
2. **It is not the `END` shortcut H1 describes.** SFT+RL wrote `END` only twice. The validity gain came mostly
   from 6 tasks where SFT's answer was invalid and SFT+RL's answer was valid and better. The split credits the
   +0.5 of each such task to validity, by definition, even though the model also improved the schedule.
3. **The prize is reachable.** One well-chosen move beats the shortcut on 30 of 50 tasks and is optimal on 17,
   but only 18% of single moves help. The reward does not make improving impossible; finding the right move is
   the hard part.

4. **Coverage barely moved.** SFT+RL closes 29% of the possible gain against SFT's 25%, and wins 19 tasks to
   17 head to head. RL made answers a little less broken; it did not make schedules meaningfully better.

For next week: the evidence does not single out the invalid → `END` gap as the problem. A reward change is not
ruled out, but this table does not make the case for it on its own. Part (3) of the brief (the split during GRPO
training) would test H1 directly and needs saved rollouts: listed in `docs/plans/redesign-todo.md` for later.
