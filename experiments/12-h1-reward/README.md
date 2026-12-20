# 12-h1-reward: does the reward pay validity more than coverage? (H1)

**Status:** decision rule committed; nothing computed yet.
**Result:** (pending)

**Post hoc.** Everything here is computed after the final test table was seen (2026-12-10). The outcome counts
per bin for SFT and SFT+RL are already known from `docs/reports/final/post_hoc_analysis.md`. The reward split
below has not been computed. This rule is written and committed before computing it.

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

(pending)

## Conclusion

(pending)
