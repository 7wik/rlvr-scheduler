# Plan: step 6, `run.py` + `registry.py` + `configs/smoke.yaml`

Status: **approved by the owner** (yes to all five; per-row runs, see "Owner decisions")

## What it does

`python -m rlvr_scheduler.run configs/smoke.yaml` builds every component from the YAML by name, runs each policy
listed in the config through the evaluator, prints the results table, saves it, and checks the smoke invariants.
This is the last Phase 1 build step. The same `run.py` serves `tiny` and `real` later; only the YAML changes.

## Files

- `src/rlvr_scheduler/registry.py`: `REGISTRY` (kind → name → class) and `build(kind, spec, **deps)`.
- `src/rlvr_scheduler/trainers/none.py`: `NoTrainer`, whose `train` returns the policy unchanged (DESIGN's
  registry has it, and smoke is "trainer: none").
- `src/rlvr_scheduler/run.py`: `main(argv) -> int` (exit code), table printing, saving, smoke checks.
- `configs/smoke.yaml`.
- `tests/test_run.py` (written first by the test-writer).

## The config

```yaml
# configs/smoke.yaml: proves codec, reward and evaluator work. CPU, < 1 min, no model.
device: cpu
dtype: float32
output_dir: results/smoke
source:  {name: intraday, cache_dir: results/cache,
          splits: {smoke: {path: tests/fixtures/tiny_tasks.jsonl}}}
eval_split: smoke               # the split every row is evaluated on (smoke: the fixture file)
codec:   {name: edit, task: intraday}
reward:  {name: tiered, reference: optimum}
eval:    {name: basic, reference: optimum}
rows:                           # one table row each, in this order
  - {name: noop,      policy: {name: noop}}
  - {name: random,    policy: {name: random, seed: 0}}
  - {name: hillclimb, policy: {name: solver, solver: hillclimb}}
  - {name: cpsat,     policy: {name: solver, solver: cpsat}}
checks: smoke                   # enforce the smoke invariants; omit for tiny/real
```

Each row has a `name` (the table label), a `policy` spec, and an optional `trainer`: omitted means `none`; a
single spec (`{name: sft, ...}` or just `sft`) or a list run in order (`[sft, grpo]` for SFT + RL). Every row
builds a **fresh policy from its own spec**, so trained rows always start from the base, never from another
row's result. Later, the three training runs are three rows of one config:

```yaml
rows:
  - {name: sft-only, policy: {name: qwen-0.5b}, trainer: [sft]}
  - {name: rl-only,  policy: {name: qwen-0.5b}, trainer: [grpo]}
  - {name: sft+rl,   policy: {name: qwen-0.5b}, trainer: [sft, grpo]}
```

## Registry

```python
REGISTRY = {
    "source":    {"intraday": IntradaySource},
    "codec":     {"edit": EditCodec},
    "reward":    {"tiered": TieredReward},
    "trainer":   {"none": NoTrainer},
    "policy":    {"noop": NoopPolicy, "random": RandomPolicy, "solver": SolverPolicy},
    "evaluator": {"basic": BasicEvaluator},
}
build("reward", {"name": "tiered", "reference": "optimum"}, codec=codec)
```

- The YAML gives the name and plain settings. Shared objects (the codec, the reward) are passed in by `run.py`
  as `deps`, and `build` hands each class only the deps its constructor asks for (read from its signature).
  So `NoopPolicy()` gets nothing, `SolverPolicy(codec, ...)` gets the codec, `BasicEvaluator` gets codec and reward.
- An unknown name raises `ValueError` listing the choices. An unknown setting reaches the constructor and fails
  there with `TypeError` (a typo in the YAML must not be silently ignored).

## One run

1. Read the YAML; build codec, source, reward, evaluator. Row names must be unique (`ValueError`).
2. `tasks = source.load(cfg["eval_split"])`.
3. For each row: build a fresh policy from its spec; for each trainer in the row's list (default `[none]`),
   `policy = build("trainer", spec, codec=codec).train(policy, source, reward, cfg)`; then
   `result = evaluator.run(policy, tasks)`. The row's metrics are labeled with the row `name`
   (`dataclasses.replace(metrics, policy=row name)`), since several rows may share one base policy.
4. Print the table: row, n, parse, valid, mean improvement, % optimal, no-op, mean moved, mean agents affected
   (`–` when `None`).
5. Save to `output_dir`: `table.md` (the printed table, including mean moved and mean agents affected),
   `metrics.json` (one full Metrics per row, including `mean_moved` and `mean_agents_affected`), and
   `tasks.jsonl` (per policy and task: completion text + breakdown), so the "read 20 completions next to their
   breakdowns" check has a file to read. `results/` is gitignored.
6. If `checks: smoke`, check every instance (from the breakdowns) and print each check as PASS/FAIL:
   - row `noop`: every total == 0.0
   - row `hillclimb`: every improvement in [0, 1]
   - row `cpsat`: every total == 1.0
   - every policy: no total and no improvement above 1.0

   Exit code 0 if all pass, 1 otherwise, so Colab or CI can tell.

## Tests (the test-writer writes them without seeing the code)

1. **Registry:** every name in the smoke config builds; deps are passed only where the constructor takes them;
   an unknown name raises `ValueError` naming the choices; an unknown setting raises `TypeError`.
2. **`NoTrainer`:** `train` returns the very same policy object.
3. **End to end:** `main(["configs/smoke.yaml"])` (with `output_dir` redirected to a tmp dir) returns 0, prints
   one row per config row in order, and the printed values match the fixtures: noop mean 0.000 and no-op rate
   1.00; cpsat mean 1.000 and 100% optimal; hillclimb mean equal to the average of the cached
   `(sb − hillclimb_score)/(sb − so)` and 70% optimal; noop moved 0 and agents 0.
4. **Also via the command line:** `python -m rlvr_scheduler.run <tmp config>` exits 0 and prints the table.
5. **Saved files:** `table.md` (has the moved and agents columns), `metrics.json` (4 rows labeled by row name,
   all Metrics fields including `mean_moved` / `mean_agents_affected`, equal to the printed values) and
   `tasks.jsonl` (4 × 10 lines, each with row, task id, completion, breakdown).
6. **Smoke checks catch failures:** the checker, fed hand-built results, fails for a cpsat total of 0.9, a noop
   total of 0.5, a hillclimb improvement of −0.1 or 1.2, and any total above 1.0; it passes on correct results.
   End to end: a config whose row named `cpsat` uses the `noop` policy makes `main` return 1 and print FAIL.
7. **Rows:** a tmp config with different rows gives exactly those rows, labeled by row name; duplicate row
   names raise `ValueError`; `eval_split` picks the split.
8. **Trainers per row** (test-local recording trainers registered with monkeypatch): an omitted trainer means
   `none`; a list runs in order, each trainer receiving the previous one's returned policy; two rows with the
   same policy spec get two distinct fresh policy objects (no row starts from another row's result).
9. **Fast:** the smoke run finishes in under 60 s (DESIGN: "CPU, < 1 min").

## Gate (CLAUDE.md)

`python -m rlvr_scheduler.run configs/smoke.yaml` prints the table; no-op = 0; 0 ≤ hillclimb ≤ 1; cpsat = 1.0;
nothing above 1.0. Run by the main session and shown to you, plus `pytest -q` in full.

## Order of work

Test-writer → owner approves each test → implementation sub-agent (edits `run.py`, `registry.py`,
`trainers/none.py`, `configs/smoke.yaml`) → main session runs the gate command and the suite, writes
`docs/reports/step-6-smoke.md` (the table, the PASS lines, the pytest summary) → commit
`step 6: smoke run - gate passed`, then push.

## Owner decisions

1. Smoke uses the 10 fixtures via a `{path}` split, named by `eval_split`.
2. `run.py` enforces the smoke invariants: PASS/FAIL lines, exit code 1 on failure.
3. `NoTrainer` is built now.
4. Deps are passed by constructor signature.
5. Outputs are saved to `output_dir`: `table.md`, `metrics.json`, `tasks.jsonl`, with `mean_moved` and
   `mean_agents_affected` in both the table and the JSON.
6. **Per-row runs** (owner change): `rows:` with `name`, `policy` and an optional `trainer` (default `none`; a
   list runs in order). Each row builds a fresh policy from the base. Smoke's rows are noop, random, hillclimb
   and cpsat, all untrained.
7. The gate results go to `docs/reports/step-6-smoke.md`.
