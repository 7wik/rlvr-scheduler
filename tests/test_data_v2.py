"""Checks for the frozen dataset `data/intraday-v2/val.jsonl` (val v2: 200 tasks, seeds from 40000).

Expected values come only from the spec (ids, seeds, filters), from the READMEs' sha256 columns, or
from the reoptimizer itself (`validate`, `score`). No project code is imported.
These tests are meant to fail until the data exists: there is no skip.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from datetime import datetime
from functools import cache
from pathlib import Path

from intraday_activity_reoptimizer.core.model import load_instance
from intraday_activity_reoptimizer.scorer import score
from intraday_activity_reoptimizer.validator import validate

REPO = Path(__file__).resolve().parent.parent
V1 = REPO / "data" / "intraday-v1"
V2 = REPO / "data" / "intraday-v2"
V2_VAL = V2 / "val.jsonl"


@cache
def v2_records() -> tuple[dict, ...]:
    with open(V2_VAL) as f:
        return tuple(json.loads(line) for line in f if line.strip())


def readme_sha(readme: Path, filename: str) -> str:
    """The sha256 in the Files-table row `| `filename` | ... | `sha` |` of a data README."""
    for line in readme.read_text().splitlines():
        if line.startswith(f"| `{filename}` |"):
            return re.findall(r"`([0-9a-f]{64})`", line)[-1]
    raise AssertionError(f"no Files row for {filename} in {readme}")


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(instance: dict) -> str:
    return hashlib.sha256(json.dumps(instance, sort_keys=True).encode()).hexdigest()


def replay(inst, solution: dict[str, str]):
    """Move each activity in `solution` to its new start, keeping its original duration."""
    acts = []
    for a in inst.activities:
        if a.id in solution:
            s = datetime.fromisoformat(solution[a.id])
            a = replace(a, start=s, end=s + (a.end - a.start))
        acts.append(a)
    return replace(inst, activities=acts)


def test_v2_val_shape():
    """The brief says 200 tasks val-000..val-199, seeds walked upward from 40000 with at most
    20*200 tries (so all in [40000, 44000)), and only CP-SAT OPTIMAL tasks are kept."""
    recs = v2_records()
    assert len(recs) == 200
    assert [r["id"] for r in recs] == [f"val-{i:03d}" for i in range(200)]
    seeds = [r["seed"] for r in recs]
    assert all(type(s) is int for s in seeds)
    assert all(a < b for a, b in zip(seeds, seeds[1:]))
    assert all(40000 <= s < 44000 for s in seeds)
    assert all(r["cpsat_status"] == "OPTIMAL" for r in recs)


def test_v2_val_sha_matches_readme():
    """The README is the frozen record of the file, so the file's bytes must hash to its sha256."""
    assert file_sha(V2_VAL) == readme_sha(V2 / "README.md", "val.jsonl")


def test_v1_files_unchanged():
    """v1 is frozen: each split must still hash to the sha256 in data/intraday-v1/README.md."""
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        assert file_sha(V1 / name) == readme_sha(V1 / "README.md", name), name


def test_v2_val_no_overlap():
    """An instance seen twice (inside v2, or also in a v1 split) would leak data, so every
    instance fingerprint must be new."""
    v2_prints = [fingerprint(r["instance"]) for r in v2_records()]
    assert len(set(v2_prints)) == len(v2_prints), "duplicate instance inside v2 val"
    v1_prints = set()
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        with open(V1 / name) as f:
            v1_prints |= {fingerprint(json.loads(line)["instance"]) for line in f if line.strip()}
    assert not set(v2_prints) & v1_prints, "v2 val shares an instance with v1"


def test_v2_val_answers_match_reoptimizer():
    """The reoptimizer's validator and scorer are the ground truth: the published schedule is
    valid and scores score_before, the replayed solution is valid and scores score_opt, the
    filter score_before > score_opt holds, and hillclimb lies between the optimum and no-op."""
    for r in v2_records():
        rid, ans = r["id"], r["answer"]
        inst = load_instance(r["instance"])
        assert validate(inst) == [], rid
        assert score(inst).total == ans["score_before"], rid
        moved = replay(inst, ans["solution"])
        assert validate(moved) == [], rid
        assert score(moved).total == ans["score_opt"], rid
        assert ans["score_before"] > ans["score_opt"], rid
        assert ans["score_opt"] <= r["hillclimb_score"] <= ans["score_before"], rid
