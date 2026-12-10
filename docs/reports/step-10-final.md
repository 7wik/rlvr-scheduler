# Step 10 report: final test table (evaluation only)

Code at `a0594bf` (`configs/final_kaggle.yaml`, `notebooks/kaggle_run.ipynb` with `JOB = 'final'`). One Kaggle T4
run, one process with one visible GPU, greedy decoding with a 128-token cap. **The test set
(`data/intraday-v1/test.jsonl`, 50 instances) was evaluated exactly once.** No model, config or checkpoint
changed after the numbers were seen. Raw outputs are in `docs/reports/final/`.

## Before the test set: step-0 checks (passed)

They ran from the input datasets before any install. Both pairs match exactly on mean improvement, parse,
valid and no-op rates:
- sft+rl step 0 = sft-only;
- rl-only step 0 = zero-shot.

So the merge and adapter loading are sound. Kept checkpoints: SFT `checkpoint-189` (epoch 3), sft+rl GRPO
step 100, rl-only GRPO step 25 (the collapsed `END` policy). The two-adapter tests
(`tests/test_hf_adapters_colab.py`) passed in the same run's pytest, before evaluation.

## Test table with 95% CIs

Percentile bootstrap over the 50 test instances (1,000 resamples, seed 0).

| row | parse | valid [95% CI] | mean improvement [95% CI] | % optimal [95% CI]* | no-op | mean moved |
|---|---|---|---|---|---|---|
| no-op | 1.00 | 1.00 | 0.000 | 0% | 1.00 | 0.00 |
| Qwen 0.5B zero-shot | 0.00 | 0.00 | 0.000 | 0% | 0.00 | – |
| SFT only | 0.96 | 0.72 [0.60, 0.82] | 0.108 [−0.158, 0.329] | 18% [8, 28] | 0.00 | 2.39 |
| RL only | 1.00 | 1.00 | 0.000 | 0% | 1.00 | 0.00 |
| **SFT + RL** | 1.00 | 0.80 [0.68, 0.90] | **0.228 [0.057, 0.396]** | 14% [4, 24] | 0.04 | 2.62 |
| hillclimb | 1.00 | 1.00 | 0.985 [0.961, 1.000] | 96% [90, 100] | 0.00 | 2.16 |
| CP-SAT | 1.00 | 1.00 | 1.000 | 100% | 0.00 | 2.20 |

\* % optimal is over all 50 tasks (`n_optimal / n` in `evaluators/basic.py`). The `Metrics` docstring in
`interfaces.py` says "share of valid answers", which is out of date. That's flagged, not changed, because
interfaces.py needs owner approval. Its CIs and the McNemar tests below were **added after seeing the test
results**, at the owner's request (`docs/reports/final/post_hoc_optimal.md`).

Outcomes per task:

| | optimal | partial gain | no gain or worse | no-op | invalid | parse error |
|---|---|---|---|---|---|---|
| SFT only | 9 | 14 | 13 | 0 | 12 | 2 (`out_of_range`) |
| SFT + RL | 7 | 21 | 10 | 2 | 10 | 0 |

The worst raw improvements are −3.5 for SFT only and −2.0 for SFT + RL. These valid answers left far more
understaffing than the published schedule. The metric doesn't clip them, which is why SFT only's
improvement CI reaches below 0.

## Paired comparisons

The same resampled tasks are used for both rows. A difference counts as **real** if its 95% CI excludes 0.
McNemar is the exact two-sided test on the tasks where the two rows disagree.

| a − b | metric | diff | 95% CI | real | McNemar p |
|---|---|---|---|---|---|
| SFT+RL − SFT only | mean improvement | +0.121 | [−0.124, 0.410] | **no** | |
| | valid rate | +0.080 | [−0.060, 0.240] | **no** | 0.42 (9 vs 5 tasks) |
| | % optimal* | −0.04 | [−0.14, +0.08] | **no** | 0.73 (3 vs 5 tasks) |
| SFT only − zero-shot | mean improvement | +0.108 | [−0.158, 0.329] | **no** | |
| | valid rate | +0.720 | [0.600, 0.820] | yes | |
| | % optimal* | +0.18 | [+0.08, +0.28] | yes | 0.004 |
| SFT+RL − RL only | mean improvement | +0.228 | [0.057, 0.396] | yes | |
| | valid rate | −0.200 | [−0.320, −0.100] | yes (RL only's `END` is always valid) | |
| | % optimal* | +0.14 | [+0.04, +0.24] | yes | 0.016 |
| SFT+RL − hillclimb | mean improvement | −0.756 | [−0.934, −0.589] | yes | |
| | valid rate | −0.200 | [−0.320, −0.100] | yes | |
| | % optimal* | −0.82 | [−0.92, −0.72] | yes | <0.001 |

**Reading:**
- **SFT + RL is the only model row whose mean improvement is reliably above 0.**
- It is **not measurably better than SFT only** on any metric.
- **SFT clearly beats zero-shot** on validity and on reaching the optimum. Its average improvement is not
  reliably above 0, because of a few valid-but-much-worse answers.
- **All models are far below hillclimb and CP-SAT.**

**Val vs test:** on val, SFT only had mean improvement 0.365 (10 tasks, also used to pick checkpoints). On test
it's 0.108. Val was optimistic, as expected with 10 tasks used for selection.

## 10 sample completions (test-000 … test-009)

| task | SFT only | SFT + RL |
|---|---|---|
| test-000 | +0.00: `MOVE a2_b2 16:30`, `MOVE a4_b2 15:15` | **+1.00 (optimal)**: `MOVE a4_b2 15:15` |
| test-001 | −0.56: `a0_b1 15:45`, `a3_b2 14:45`, `a3_lunch 13:45` | +0.75: `a0_b1 11:30`, `a3_b2 14:15`, `a3_lunch 12:00`, `a4_b1 15:45` |
| test-002 | +0.00: `a0_b2 18:45` | +0.00: `a0_b2 16:45` |
| test-003 | invalid: `a0_b2 16:30`, `a0_lunch 15:45`, `a2_b2 15:45`, `a3_b2 15:45` | +0.25: same but `a0_lunch 14:15` |
| test-004 | +0.62: `a2_b1 14:15`, `a2_b2 18:15`, `a2_lunch 16:30` | +0.69: same + `a3_b2 16:30` |
| test-005 | invalid: `a0_b2 14:30`, `a0_lunch 13:45` | invalid: `a0_b2 16:45`, `a0_lunch 11:30` |
| test-006 | +0.55: 7 moves (a0, a2, a5) | +0.55: same 7 moves, `a0_lunch 14:00` instead of 14:30 |
| test-007 | +0.50: `a0_b2 14:45`, `a3_b2 17:45`, `a3_lunch 15:00` | +0.33: `a0_b2 14:00`, `a3_b2 18:15`, `a3_lunch 15:00` |
| test-008 | invalid: `a2_b2 16:30`, `a2_lunch 15:45` | +0.75: `a2_b2 18:30`, `a2_lunch 15:45` |
| test-009 | +0.00: 8 moves (a0, a1, a4) | −0.21: 8 moves, a1's break/lunch later (17:30 / 15:30) |

(All lines are `MOVE <id> <time>` followed by `END`; full text in `docs/reports/final/tasks.jsonl`.)

The two rows often share most of their moves; GRPO changed details:
- **later second breaks fix spacing violations:** test-003, test-008;
- **dropping a needless move reaches the optimum:** test-000;
- **sometimes a later time lands in a short slot and costs points:** test-007, test-009.

That is the same "push later" pattern seen on val.

## Compute

One Kaggle T4. Setup, tests and evaluation of 7 rows on 50 instances took about 35–45 min.
