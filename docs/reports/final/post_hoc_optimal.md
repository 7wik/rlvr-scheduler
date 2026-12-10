# % optimal: CIs and McNemar tests (added after seeing the test results, at the owner's request)

Computed from `tasks.jsonl` (no model re-run). Optimal = valid and improvement >= 1.0, over all 50 test tasks.
Bootstrap: 1,000 resamples, seed 0, `rlvr_scheduler.stats`. McNemar: exact two-sided binomial test on the tasks
where the two rows disagree.

| row | % optimal | 95% CI |
| --- | --- | --- |
| sft-only | 0.18 | [0.08, 0.28] |
| sft+rl | 0.14 | [0.04, 0.24] |
| hillclimb | 0.96 | [0.90, 1.00] |
| cpsat | 1.00 | [1.00, 1.00] |
| noop, zero-shot, rl-only | 0.00 | [0.00, 0.00] |

| a - b | diff | 95% paired CI | real | only a optimal | only b optimal | McNemar p |
| --- | --- | --- | --- | --- | --- | --- |
| sft+rl - sft-only | -0.04 | [-0.14, +0.08] | no | 3 | 5 | 0.73 |
| sft-only - zero-shot | +0.18 | [+0.08, +0.28] | yes | 9 | 0 | 0.004 |
| sft+rl - rl-only | +0.14 | [+0.04, +0.24] | yes | 7 | 0 | 0.016 |
| sft+rl - hillclimb | -0.82 | [-0.92, -0.72] | yes | 0 | 41 | <0.001 |

Valid rate, sft+rl vs sft-only: valid only for sft+rl on 9 tasks, only for sft-only on 5; McNemar p = 0.42.
