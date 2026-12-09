"""One run: `python -m rlvr_scheduler.run configs/smoke.yaml`.

Builds every component from the YAML by name, evaluates each row's policy, prints and saves the
results table, and (with `checks: smoke`) checks the smoke invariants. Only the YAML changes between
smoke, tiny and real runs.
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import sys
from pathlib import Path
from typing import Any

import yaml

from rlvr_scheduler.interfaces import EvalResult, Metrics
from rlvr_scheduler.registry import REGISTRY, build

COLUMNS = ["row", "n", "parse", "valid", "mean impr", "% optimal", "no-op", "mean moved", "mean agents"]


# ---------------------------------------------------------------- running
def trainer_specs(row: dict[str, Any]) -> list[Any]:
    """A row's trainers as a list: omitted -> ["none"], one spec -> [spec], a list -> as is."""
    spec = row.get("trainer")
    if spec is None:
        return ["none"]
    if isinstance(spec, list):
        return spec
    return [spec]


SHARED_SETTINGS = ("device", "dtype")   # top-level config keys handed to components that take them


def with_shared_settings(kind: str, spec: dict[str, Any] | str, cfg: dict[str, Any]) -> dict[str, Any]:
    """The spec as a dict, plus the top-level `device`/`dtype` for a component whose constructor takes them.

    A value the row sets itself wins, so a key is never passed twice. Mock policies take neither.
    """
    spec = {"name": spec} if isinstance(spec, str) else dict(spec)
    cls = REGISTRY[kind].get(spec["name"])
    if cls is None:
        return spec   # unknown name: build() raises the usual error
    wanted = inspect.signature(cls).parameters
    for key in SHARED_SETTINGS:
        if key in cfg and key in wanted and key not in spec:
            spec[key] = cfg[key]
    return spec


def run_rows(cfg: dict[str, Any]) -> dict[str, EvalResult]:
    """Evaluate every row of the config, in order. Returns row name -> result (metrics labeled by row name)."""
    # The test split is for the final table only, so a config typo can never evaluate (or tune) on it.
    if cfg["eval_split"] == "test" and cfg.get("final_table") is not True:
        raise ValueError("eval_split is 'test', which is for the final table only; "
                         "set final_table: true to confirm, or evaluate on val")
    names = [row["name"] for row in cfg["rows"]]
    if len(names) != len(set(names)):
        raise ValueError(f"row names must be unique, got {names}")

    codec = build("codec", cfg["codec"])
    source = build("source", cfg["source"])
    reward = build("reward", cfg["reward"], codec=codec)
    evaluator = build("evaluator", cfg["eval"], codec=codec, reward=reward)
    tasks = source.load(cfg["eval_split"])

    results: dict[str, EvalResult] = {}
    for row in cfg["rows"]:
        # A fresh policy per row, so no row starts from another row's trained result.
        policy = build("policy", with_shared_settings("policy", row["policy"], cfg), codec=codec, reward=reward)
        for spec in trainer_specs(row):
            trainer = build("trainer", with_shared_settings("trainer", spec, cfg), codec=codec)
            # The row name tells a trainer where its files go (<output_dir>/<row>/...).
            policy = trainer.train(policy, source, reward, dict(cfg, row=row["name"]))
        result = evaluator.run(policy, tasks)
        # Several rows may share one base policy, so label the metrics by row name.
        metrics = dataclasses.replace(result.metrics, policy=row["name"])
        results[row["name"]] = dataclasses.replace(result, metrics=metrics)
    return results


# ---------------------------------------------------------------- the table
def _maybe(x: float | None) -> str:
    """A number to 2 decimals, or "–" when there is nothing to report (no valid answers)."""
    return "–" if x is None else f"{x:.2f}"


def table_cells(m: Metrics) -> list[str]:
    """One table row as text cells, in COLUMNS order."""
    return [
        m.policy, str(m.n), f"{m.parse_rate:.2f}", f"{m.valid_rate:.2f}", f"{m.mean_improvement:.3f}",
        f"{100 * m.pct_optimal:.0f}%", f"{m.noop_rate:.2f}", _maybe(m.mean_moved), _maybe(m.mean_agents_affected),
    ]


def plain_table(rows: list[Metrics]) -> str:
    """Aligned columns for the terminal. Each data line starts with its row name."""
    cells = [COLUMNS] + [table_cells(m) for m in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(COLUMNS))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in cells)


def markdown_table(rows: list[Metrics]) -> str:
    """The same table in markdown, for table.md."""
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + " --- |" * len(COLUMNS)]
    lines += ["| " + " | ".join(table_cells(m)) + " |" for m in rows]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- saving
def save(results: dict[str, EvalResult], out_dir: Path) -> None:
    """Write table.md, metrics.json (one Metrics per row) and tasks.jsonl (one line per row and task)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r.metrics for r in results.values()]
    (out_dir / "table.md").write_text(markdown_table(rows))
    (out_dir / "metrics.json").write_text(json.dumps([dataclasses.asdict(m) for m in rows], indent=2) + "\n")
    with open(out_dir / "tasks.jsonl", "w") as f:
        for name, result in results.items():
            for task_id, breakdown in result.breakdowns.items():
                line = {"row": name, "task_id": task_id, "completion": result.completions[task_id],
                        "breakdown": dataclasses.asdict(breakdown)}
                f.write(json.dumps(line) + "\n")


# ---------------------------------------------------------------- smoke checks
def check_smoke(results: dict[str, EvalResult]) -> list[tuple[str, bool]]:
    """The smoke invariants, checked on every task. Returns (description, passed) pairs.

    Rows are found by name; a check for a row that is absent is skipped.
    """
    def totals(name: str) -> list[float]:
        return [b.total for b in results[name].breakdowns.values()]

    def improvements(name: str) -> list[float]:
        return [b.improvement for b in results[name].breakdowns.values() if b.improvement is not None]

    checks: list[tuple[str, bool]] = []
    if "noop" in results:
        checks.append(("noop: every total == 0.0", all(t == 0.0 for t in totals("noop"))))
    if "hillclimb" in results:
        checks.append(("hillclimb: every improvement in [0, 1]",
                       all(0.0 <= x <= 1.0 for x in improvements("hillclimb"))))
    if "cpsat" in results:
        checks.append(("cpsat: every total == 1.0", all(t == 1.0 for t in totals("cpsat"))))
    for name in results:
        checks.append((f"{name}: no total above 1.0", all(t <= 1.0 for t in totals(name))))
        checks.append((f"{name}: no improvement above 1.0", all(x <= 1.0 for x in improvements(name))))
    return checks


# ---------------------------------------------------------------- entry point
def main(argv: list[str]) -> int:
    """Run the config at argv[0]. Returns the exit code: 1 if a smoke check fails, else 0."""
    with open(argv[0]) as f:
        cfg = yaml.safe_load(f)
    # cfg["device"] and cfg["dtype"] reach the policies and trainers that take them (see with_shared_settings).
    results = run_rows(cfg)
    print(plain_table([r.metrics for r in results.values()]))
    save(results, Path(cfg["output_dir"]))

    if cfg.get("checks") != "smoke":
        return 0
    checks = check_smoke(results)
    print()
    for desc, passed in checks:
        print(f"{'PASS' if passed else 'FAIL'}  {desc}")
    return 0 if all(passed for _, passed in checks) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
