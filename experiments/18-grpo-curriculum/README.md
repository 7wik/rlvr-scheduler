# 18-grpo-curriculum: does GRPO fix the curriculum model's rule-breaking?

**Status:** decision rule committed; no run yet.
**Result:** (pending)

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

(pending)

## Observations

(pending)

## Conclusion

(pending)
