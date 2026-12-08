"""IntradaySource: turns seeds (or a frozen file) into Tasks with a cached answer key.

CP-SAT runs once per instance, here, and the result is written to `cache_dir/<split>.jsonl`.
Training reads the cache and never calls the solver. See docs/plans/step-1-sources.md.
"""
from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

from intraday_activity_reoptimizer.core.model import load_instance
from intraday_activity_reoptimizer.objective import build_objective
from intraday_activity_reoptimizer.scorer import score
# Imported at module level on purpose: tests patch `rlvr_scheduler.sources.intraday.get_optimizer`
# to prove that a cached load never calls the solver.
from intraday_activity_reoptimizer.solvers import get_optimizer
from intraday_activity_reoptimizer.validator import validate

from rlvr_scheduler.interfaces import AnswerKey, InstanceSource, Task
from rlvr_scheduler.sources.intraday_factory import random_valid_instance


# ---------------------------------------------------------------- one task
def _solve(raw: dict, cpsat_time_s: float) -> dict | None:
    """Apply the three filters to one instance dict. Return its answer record, or None if rejected.

    Filters: the published schedule is valid, CP-SAT proves an optimum, and that optimum is
    strictly better than the published score (the reward divides by score_before - score_opt).
    """
    inst = load_instance(raw)
    if validate(inst):
        return None
    before = score(inst).total
    objective = build_objective("moved", "lexicographic")   # coverage first, then fewest moves
    result = get_optimizer("cpsat").optimize(inst, objective, cpsat_time_s)
    if result.status != "OPTIMAL" or not result.score_after < before:
        return None
    revised = {a.id: a for a in result.revised.activities}
    solution = {aid: revised[aid].start.isoformat() for aid in sorted(result.moved)}
    return {"answer": {"score_before": before, "score_opt": result.score_after, "solution": solution},
            "cpsat_status": result.status}


def _record_to_task(rec: dict) -> Task:
    """Build a Task from one JSONL record (the same format as tests/fixtures/tiny_tasks.jsonl)."""
    a = rec["answer"]
    answer = AnswerKey(
        score_before=a["score_before"],
        score_opt=a["score_opt"],
        solution={aid: datetime.fromisoformat(ts) for aid, ts in a["solution"].items()},
    )
    return Task(id=rec["id"], question=load_instance(rec["instance"]), answer=answer)


def make_task(raw: dict, task_id: str, cpsat_time_s: float = 10.0) -> Task | None:
    """Solve one instance dict and return its Task, or None if it fails any filter."""
    solved = _solve(raw, cpsat_time_s)
    if solved is None:
        return None
    return _record_to_task({"id": task_id, "instance": raw, **solved})


# ---------------------------------------------------------------- files
def _check_record(rec: dict) -> None:
    """Cheap integrity check on a record read from disk. Raises ValueError if it looks wrong.

    Recomputing score_before is fast and catches edits or a changed scorer. Re-solving CP-SAT
    would be too slow for every load, so that is left to the gate test.
    """
    a = rec["answer"]
    actual = score(load_instance(rec["instance"])).total
    if actual != a["score_before"]:
        raise ValueError(f"{rec['id']}: score_before is {a['score_before']}, but score() gives {actual}")
    if not a["score_opt"] < a["score_before"]:
        raise ValueError(f"{rec['id']}: score_opt {a['score_opt']} is not below score_before {a['score_before']}")


def _read_jsonl(path: Path) -> tuple[dict | None, list[dict]]:
    """Read a JSONL file. Return (header or None, task records). Fixture files have no header."""
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if lines and "header" in lines[0]:
        return lines[0]["header"], lines[1:]
    return None, lines


def _write_jsonl(path: Path, header: dict, records: list[dict]) -> None:
    """Write the header line, then one record per line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"header": header})] + [json.dumps(r, sort_keys=True) for r in records]
    path.write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- the source
class IntradaySource(InstanceSource):
    """Loads named splits. A split is either generated `{n, seed[, max_tries]}` or frozen `{path}`."""

    def __init__(self, splits: dict, cache_dir: str, cpsat_time_s: float = 10.0) -> None:
        self.splits = splits
        self.cache_dir = Path(cache_dir)
        self.cpsat_time_s = cpsat_time_s
        self._check_no_overlap()

    def _config(self, split: str) -> dict[str, Any]:
        """The split's generation settings, with max_tries filled in (default 20 * n)."""
        cfg = self.splits[split]
        return {"split": split, "n": cfg["n"], "seed": cfg["seed"],
                "max_tries": cfg.get("max_tries", 20 * cfg["n"])}

    def _check_no_overlap(self) -> None:
        """Raise ValueError if two generated splits could use the same seed (train/val leakage).

        Ranges are half-open, [seed, seed + max_tries), so ranges that only touch are fine.
        """
        ranges = []
        for name, cfg in self.splits.items():
            if "path" not in cfg:
                c = self._config(name)
                ranges.append((c["seed"], c["seed"] + c["max_tries"], name))
        ranges.sort()
        for (_, end, a), (start, _, b) in zip(ranges, ranges[1:]):
            if start < end:
                raise ValueError(f"seed ranges of splits {a!r} and {b!r} overlap")

    def load(self, split: str) -> list[Task]:
        """Return the split's tasks: from its frozen file, its cache, or by generating them."""
        if split not in self.splits:
            raise KeyError(f"unknown split {split!r}; valid splits: {sorted(self.splits)}")
        if "path" in self.splits[split]:
            # A frozen file already is a cache: keep its ids and write nothing.
            _, records = _read_jsonl(Path(self.splits[split]["path"]))
        else:
            records = self._cached_or_generated(split)
        for rec in records:
            _check_record(rec)
        return [_record_to_task(r) for r in records]

    def _cached_or_generated(self, split: str) -> list[dict]:
        """Read the cache if it exists and matches the config; otherwise generate and write it."""
        cfg = self._config(split)
        path = self.cache_dir / f"{split}.jsonl"
        if path.exists():
            header, records = _read_jsonl(path)
            saved = {k: v for k, v in (header or {}).items() if k != "kept_seeds"}
            if saved != cfg:
                # A changed config must not silently reuse old tasks.
                raise ValueError(f"stale cache {path}: header {header} does not match config {cfg}")
            return records
        records = self._generate(cfg)
        _write_jsonl(path, {**cfg, "kept_seeds": [r["seed"] for r in records]}, records)
        return records

    def _generate(self, cfg: dict) -> list[dict]:
        """Walk seeds seed, seed+1, ... and keep the first n instances that pass the filters."""
        records: list[dict] = []
        first, n, max_tries = cfg["seed"], cfg["n"], cfg["max_tries"]
        for s in range(first, first + max_tries):
            raw, _ = random_valid_instance(random.Random(s))
            solved = _solve(raw, self.cpsat_time_s)
            if solved is None:
                continue
            records.append({"id": f"{cfg['split']}-{len(records):03d}", "seed": s, "instance": raw, **solved})
            if len(records) == n:
                return records
        raise RuntimeError(f"split {cfg['split']!r}: wanted n={n} tasks, tried {max_tries} seeds "
                           f"from {first}, found only {len(records)}")
