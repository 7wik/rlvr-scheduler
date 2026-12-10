"""Confidence intervals for the final table: `python -m rlvr_scheduler.stats configs/final_kaggle.yaml`.

A table of means on 50 test tasks does not say whether a gap between two rows is real or luck. The bootstrap
answers that: draw the 50 tasks again with replacement many times, recompute the mean each time, and read the
95% interval off the spread of those means (Efron 1979). To compare two rows, draw the same task ids for both
(a paired bootstrap, Koehn 2004), so each task's difficulty cancels out. A difference is "real" when its 95%
interval does not contain 0.

Standard library only. The CLI reads `output_dir/tasks.jsonl` (written by run.py) and writes `stats.json` and
`stats.md` next to it. It never evaluates anything itself.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import yaml

STATS_METRICS = ("mean_improvement", "valid_rate")
STEP0_KEYS = ("mean_improvement", "parse_rate", "valid_rate", "noop_rate")


# ---------------------------------------------------------------- per-task values
def per_task(records: list[dict[str, Any]], row: str) -> dict[str, tuple[float, bool]]:
    """task_id -> (improvement, valid) for one row of tasks.jsonl.

    Valid means parsed with 0 violations. Improvement is the raw improvement when valid, else 0.0, so the mean
    over tasks equals Metrics.mean_improvement and the share of valid tasks equals Metrics.valid_rate.
    """
    out: dict[str, tuple[float, bool]] = {}
    for rec in records:
        if rec["row"] != row:
            continue
        b = rec["breakdown"]
        valid = bool(b["parsed"]) and b["n_violations"] == 0
        improvement = b["improvement"] if valid and b["improvement"] is not None else 0.0
        out[rec["task_id"]] = (float(improvement), valid)
    return out


# ---------------------------------------------------------------- bootstrap
def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _percentiles(means: list[float]) -> tuple[float, float]:
    """The 2.5th and 97.5th percentiles of the resample means (nearest rank)."""
    m = sorted(means)
    n = len(m)
    return m[round(0.025 * (n - 1))], m[round(0.975 * (n - 1))]


def bootstrap_ci(values: list[float], n_resamples: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """(mean, lower, upper): the plain mean of `values` and its 95% percentile bootstrap interval."""
    values = list(values)
    if not values:
        raise ValueError("bootstrap_ci needs at least one value")
    rng = random.Random(seed)
    k = len(values)
    means = [_mean([values[rng.randrange(k)] for _ in range(k)]) for _ in range(n_resamples)]
    lower, upper = _percentiles(means)
    return _mean(values), lower, upper


def paired_bootstrap_ci(a: dict[str, float], b: dict[str, float], n_resamples: int = 1000,
                        seed: int = 0) -> dict[str, Any]:
    """Mean difference a - b over tasks, with a 95% paired bootstrap interval.

    Each resample draws task ids once and uses them for both rows. Returns {mean_diff, lower, upper, real},
    where real is True when the interval excludes 0. `a` and `b` must have the same task ids.
    """
    if set(a) != set(b):
        raise ValueError("paired_bootstrap_ci needs the same task ids in a and b")
    ids = sorted(a)   # a fixed order, so the same seed always pairs the same draws with the same tasks
    diffs = [a[t] - b[t] for t in ids]
    mean_diff, lower, upper = bootstrap_ci(diffs, n_resamples=n_resamples, seed=seed)
    return {"mean_diff": mean_diff, "lower": lower, "upper": upper, "real": lower > 0 or upper < 0}


# ---------------------------------------------------------------- step-0 checks
def step0_checks(grpo_selects: dict[str, dict[str, Any]], job1_metrics: list[dict[str, Any]],
                 pairs: list[tuple[str, str]], tol: float = 1e-9) -> list[dict[str, Any]]:
    """Check that each GRPO row's step-0 eval equals its reference row from job 1.

    `grpo_selects` maps a GRPO row to its grpo_select.json (the first entry of "evals" is step 0).
    `job1_metrics` is job 1's metrics.json. `pairs` lists (row, reference). Each result holds row, reference,
    match (every key within `tol`) and compared: key -> [step-0 value, reference value].
    """
    refs = {m["policy"]: m for m in job1_metrics}
    out = []
    for row, reference in pairs:
        if row not in grpo_selects:
            raise ValueError(f"no grpo_select for row {row!r}")
        if reference not in refs:
            raise ValueError(f"reference row {reference!r} is not in job 1's metrics")
        step0 = grpo_selects[row]["evals"][0]
        compared = {k: [step0[k], refs[reference][k]] for k in STEP0_KEYS}
        match = all(abs(x - y) <= tol for x, y in compared.values())
        out.append({"row": row, "reference": reference, "match": match, "compared": compared})
    return out


# ---------------------------------------------------------------- CLI
def compute(records: list[dict[str, Any]], rows: list[str], comparisons: list[list[str]],
            n_resamples: int, seed: int) -> dict[str, Any]:
    """The stats.json content: a CI per row and metric, and a paired CI per comparison and metric."""
    values = {row: per_task(records, row) for row in rows}

    def metric(row: str, m: str) -> dict[str, float]:
        """task_id -> value of metric m (improvement, or 1.0/0.0 for valid)."""
        return {t: (imp if m == "mean_improvement" else float(valid)) for t, (imp, valid) in values[row].items()}

    out_rows = {}
    for row in rows:
        out_rows[row] = {}
        for m in STATS_METRICS:
            mean, lower, upper = bootstrap_ci(list(metric(row, m).values()), n_resamples, seed)
            out_rows[row][m] = {"mean": mean, "lower": lower, "upper": upper}
    out_comps = []
    for a, b in comparisons:
        comp: dict[str, Any] = {"a": a, "b": b}
        for m in STATS_METRICS:
            comp[m] = paired_bootstrap_ci(metric(a, m), metric(b, m), n_resamples, seed)
        out_comps.append(comp)
    return {"n_resamples": n_resamples, "seed": seed, "rows": out_rows, "comparisons": out_comps}


def _ci(lower: float, upper: float) -> str:
    return f"[{lower:.3f}, {upper:.3f}]"


def markdown(stats: dict[str, Any]) -> str:
    """stats.md: a per-row table of means with 95% CIs, then a comparisons table."""
    lines = [f"95% bootstrap confidence intervals over tasks ({stats['n_resamples']} resamples, "
             f"seed {stats['seed']}).", "",
             "| row | mean impr | 95% CI | valid rate | 95% CI |", "| --- | --- | --- | --- | --- |"]
    for row, r in stats["rows"].items():
        mi, vr = r["mean_improvement"], r["valid_rate"]
        lines.append(f"| {row} | {mi['mean']:.3f} | {_ci(mi['lower'], mi['upper'])} "
                     f"| {vr['mean']:.3f} | {_ci(vr['lower'], vr['upper'])} |")
    lines += ["", "Paired differences a - b (same tasks resampled for both rows). Real = the CI excludes 0.", "",
              "| a - b | metric | diff | 95% CI | real |", "| --- | --- | --- | --- | --- |"]
    for c in stats["comparisons"]:
        for m in STATS_METRICS:
            d = c[m]
            lines.append(f"| {c['a']} - {c['b']} | {m} | {d['mean_diff']:+.3f} | {_ci(d['lower'], d['upper'])} "
                         f"| {'yes' if d['real'] else 'no'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    """Read the config at argv[0] and its output_dir/tasks.jsonl, write stats.json and stats.md."""
    with open(argv[0]) as f:
        cfg = yaml.safe_load(f)
    settings = cfg.get("stats", {})
    out_dir = Path(cfg["output_dir"])
    records = [json.loads(ln) for ln in (out_dir / "tasks.jsonl").read_text().splitlines() if ln.strip()]
    rows = [row["name"] for row in cfg["rows"]]
    stats = compute(records, rows, settings.get("comparisons", []),
                    settings.get("n_resamples", 1000), settings.get("seed", 0))
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    md = markdown(stats)
    (out_dir / "stats.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
