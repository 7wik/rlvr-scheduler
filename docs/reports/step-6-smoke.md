# Report: step 6, smoke run (Phase 1 gate)

Date: 2026-12-08. Code: `run.py`, `registry.py`, `trainers/none.py`, `configs/smoke.yaml`
(plan: `docs/plans/step-6-run-smoke.md`). Reoptimizer pinned at `7bc0fe7`.

## Gate command

`python -m rlvr_scheduler.run configs/smoke.yaml` on CPU: exit code **0**, 1.6 s wall time.
Instances: the 10 fixtures in `tests/fixtures/tiny_tasks.jsonl` (`eval_split: smoke`). All rows untrained
(`trainer: none`); references `optimum` for both reward and evaluator.

```
row        n   parse  valid  mean impr  % optimal  no-op  mean moved  mean agents
noop       10  1.00   1.00   0.000      0%         1.00   0.00        0.00
random     10  1.00   0.30   0.130      0%         0.00   1.67        1.67
hillclimb  10  1.00   1.00   0.915      70%        0.00   2.30        1.60
cpsat      10  1.00   1.00   1.000      100%       0.00   2.80        1.70

PASS  noop: every total == 0.0
PASS  hillclimb: every improvement in [0, 1]
PASS  cpsat: every total == 1.0
PASS  noop: no total above 1.0
PASS  noop: no improvement above 1.0
PASS  random: no total above 1.0
PASS  random: no improvement above 1.0
PASS  hillclimb: no total above 1.0
PASS  hillclimb: no improvement above 1.0
PASS  cpsat: no total above 1.0
PASS  cpsat: no improvement above 1.0
```

Saved to `results/smoke/` (gitignored): `table.md`, `metrics.json`, `tasks.jsonl` (40 lines: 4 rows × 10 tasks).

## Invariants (CLAUDE.md smoke gate), checked per instance

| Invariant | Result |
| --- | --- |
| no-op = 0 | PASS (every total 0.0) |
| 0 ≤ hillclimb ≤ 1 | PASS (mean 0.915; below 1.0 on tiny-02, 03, 06 as cached) |
| cpsat = 1.0 on every instance | PASS |
| nothing above 1.0 | PASS (all rows, totals and raw improvements) |

## Test suite

`pytest -q`: **226 passed, 1 skipped** in 8.8 s (skip: `test_llm_ignores_questions`, until `HFPolicy` exists).
`tests/test_run.py` adds 32 cases: registry, NoTrainer, end to end against the fixtures, command line, saved
files, smoke checks (including a `cpsat` row backed by the no-op policy → exit 1 with FAIL), rows, trainers
per row (chained in order, fresh policy per row), and the < 60 s budget.

## Reading the table

- **random** shows the reward's tiers at work: every answer parses, 70% are invalid (−0.5 each in the reward,
  0 in mean improvement), and the valid ones average a small gain.
- **hillclimb vs cpsat**: hillclimb moves fewer activities (2.3 vs 2.8) and gets 91.5% of the possible gain;
  CP-SAT reaches the proven optimum everywhere. The trained model will be placed on this ladder.
- Smoke rows are untrained, so this proves the measuring pipeline, not learning. Next tier: `tiny`.
