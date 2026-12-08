"""Tests for step 1, `sources` (IntradaySource + make_task).

Written from docs/plans/step-1-sources.md before the implementation exists.
Every expected value comes from the reoptimizer (validate, score, cpsat), from the vendored generator,
or from the hand-01 case worked out in tests/fixtures/README.md.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import replace
from pathlib import Path

import pytest
from intraday_activity_reoptimizer.core.model import Instance, load_instance
from intraday_activity_reoptimizer.objective import build_objective
from intraday_activity_reoptimizer.scorer import score
from intraday_activity_reoptimizer.solvers import get_optimizer
from intraday_activity_reoptimizer.validator import validate

from rlvr_scheduler.interfaces import Task
from rlvr_scheduler.sources.intraday import IntradaySource, make_task
from rlvr_scheduler.sources.intraday_factory import random_valid_instance

FIXTURES = Path(__file__).parent / "fixtures"
TINY_PATH = FIXTURES / "tiny_tasks.jsonl"

TRAIN = {"n": 3, "seed": 10000}          # max_tries defaults to 20 * n = 60
VAL = {"n": 2, "seed": 20000}            # range [20000, 20040): far from train's [10000, 10060)


# ---------------------------------------------------------------- helpers (reoptimizer only)
def cpsat_solve(inst: Instance):
    """The plan's reference solve: cpsat + lexicographic 'moved' objective."""
    return get_optimizer("cpsat").optimize(inst, build_objective("moved", "lexicographic"), 10.0)


def expected_kept_seeds(seed: int, n: int, max_tries: int) -> list[int]:
    """Apply the plan's three filters directly with the reoptimizer (independent of the code under test)."""
    kept = []
    for s in range(seed, seed + max_tries):
        _, inst = random_valid_instance(random.Random(s))
        if validate(inst):
            continue
        res = cpsat_solve(inst)
        if res.status == "OPTIMAL" and res.score_after < score(inst).total:
            kept.append(s)
            if len(kept) == n:
                break
    return kept


def replay(inst: Instance, solution: dict) -> Instance:
    """Move each listed activity to its new start, keeping its duration. Returns a new Instance."""
    acts = []
    for a in inst.activities:
        if a.id in solution:
            new = solution[a.id]
            acts.append(replace(a, start=new, end=new + (a.end - a.start)))
        else:
            acts.append(a)
    return replace(inst, activities=acts)


def read_cache(path: Path) -> tuple[dict, list[dict]]:
    lines = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return lines[0]["header"], lines[1:]


def write_jsonl(path: Path, objs: list[dict]) -> None:
    path.write_text("".join(json.dumps(o) + "\n" for o in objs))


def without_solution(header: dict, records: list[dict]) -> tuple[dict, list[dict]]:
    recs = copy.deepcopy(records)
    for r in recs:
        r["answer"].pop("solution", None)
    return header, recs


def canon_hash(instance_dict: dict) -> str:
    return hashlib.sha256(json.dumps(instance_dict, sort_keys=True).encode()).hexdigest()


def forbid_solver(monkeypatch) -> None:
    def boom(*a, **k):
        raise AssertionError("get_optimizer was called, but the cache should have been used")
    monkeypatch.setattr("rlvr_scheduler.sources.intraday.get_optimizer", boom)


def hand01_raw_both_breaks_at_11() -> dict:
    """hand-01 from the fixture, with both breaks moved to 11:00-11:15 (same date, -07:00)."""
    rec = [json.loads(l) for l in TINY_PATH.read_text().splitlines() if l.strip()][-1]
    assert rec["id"] == "hand-01"
    raw = copy.deepcopy(rec["instance"])
    for act in raw["published_flexible_activities"]:
        assert act["id"] in ("a0_b1", "a1_b1")
        act["start"] = "2026-06-02T11:00:00-07:00"
        act["end"] = "2026-06-02T11:15:00-07:00"
    return raw


# ---------------------------------------------------------------- 1. gate
# Why: CLAUDE.md gate - score() and a fresh CP-SAT solve are ground truth, so they must equal the cached values, and the source keeps only score_before > score_opt.
def test_gate_cache_matches_reoptimizer(tmp_path):
    src = IntradaySource(splits={"train": TRAIN}, cache_dir=str(tmp_path), cpsat_time_s=10.0)
    tasks = src.load("train")
    _, records = read_cache(tmp_path / "train.jsonl")
    assert len(tasks) == 3 and len(records) == 3
    for task, rec in zip(tasks, records):
        before = score(task.question).total
        res = cpsat_solve(task.question)
        assert res.status == "OPTIMAL"
        assert before == task.answer.score_before == rec["answer"]["score_before"]
        assert res.score_after == task.answer.score_opt == rec["answer"]["score_opt"]
        assert task.answer.score_before > task.answer.score_opt


# ---------------------------------------------------------------- 2. rejection
# Why (by hand): with both breaks at 11:00 the hand-01 score is 0 (demand 0 there, 2 = 2 elsewhere); 0 cannot be beaten, so score_opt == score_before and the task is rejected.
def test_make_task_rejects_already_optimal_instance():
    raw = hand01_raw_both_breaks_at_11()
    inst = load_instance(raw)
    assert validate(inst) == []
    assert score(inst).total == 0.0
    assert make_task(raw, "hand-01-optimal", cpsat_time_s=10.0) is None


# Why: the fixture's hand-01 (both breaks at 09:00) has score_before 4 and score_opt 0 (README, by hand), so it passes every filter.
def test_make_task_accepts_improvable_instance():
    rec = [json.loads(l) for l in TINY_PATH.read_text().splitlines() if l.strip()][-1]
    task = make_task(rec["instance"], "hand-01", cpsat_time_s=10.0)
    assert isinstance(task, Task)
    assert task.id == "hand-01"
    assert task.answer.score_before == 4.0
    assert task.answer.score_opt == 0.0


# Why: InstanceSource contract - no task may have score_opt >= score_before, for generated and {path} splits alike.
def test_every_loaded_task_improvable(tmp_path):
    src = IntradaySource(splits={"train": TRAIN, "smoke": {"path": str(TINY_PATH)}},
                         cache_dir=str(tmp_path))
    for split in ("train", "smoke"):
        tasks = src.load(split)
        assert tasks
        for t in tasks:
            assert t.answer.score_opt < t.answer.score_before


# ---------------------------------------------------------------- 3. every generated task
# Why: ids follow the plan's "{split}-{k:03d}" rule; the vendored generator emits 4-6 agents, no VIP and no one-offs; CP-SAT only moves movable activities, and replaying its answer must be valid and score score_opt.
def test_generated_task_properties(tmp_path):
    src = IntradaySource(splits={"train": TRAIN}, cache_dir=str(tmp_path))
    tasks = src.load("train")
    assert [t.id for t in tasks] == ["train-000", "train-001", "train-002"]
    assert len({t.id for t in tasks}) == len(tasks)
    for t in tasks:
        q = t.question
        assert 4 <= len(q.agents) <= 6
        assert q.vip_queue_ids == frozenset()
        assert not any("vip" in qid.lower() for qid in q.queues)
        assert q.one_off_requests == []
        acts = {a.id: a for a in q.activities}
        for aid in t.answer.solution:
            assert aid in acts and q.is_movable(acts[aid])
        revised = replay(q, t.answer.solution)
        assert validate(revised) == []
        assert score(revised).total == t.answer.score_opt


# ---------------------------------------------------------------- 4. cache
# Why: plan decision 4 - when the cache exists, load reads it and never solves, so a solver that raises is never reached and the tasks are equal.
def test_second_source_reads_cache_without_solving(tmp_path, monkeypatch):
    first = IntradaySource(splits={"train": TRAIN}, cache_dir=str(tmp_path)).load("train")
    forbid_solver(monkeypatch)
    second = IntradaySource(splits={"train": TRAIN}, cache_dir=str(tmp_path)).load("train")
    assert second == first


# Why: seeds fix the generator, and a proven optimum has one value, so everything but CP-SAT's (non-deterministic) solution must be identical across two fresh caches.
def test_two_fresh_caches_identical_except_solution(tmp_path):
    d1, d2 = tmp_path / "c1", tmp_path / "c2"
    IntradaySource(splits={"train": TRAIN}, cache_dir=str(d1)).load("train")
    IntradaySource(splits={"train": TRAIN}, cache_dir=str(d2)).load("train")
    a = without_solution(*read_cache(d1 / "train.jsonl"))
    b = without_solution(*read_cache(d2 / "train.jsonl"))
    assert a == b


# Why: the header holds the split config (max_tries = 20 * 3 = 60) and the seeds that pass the plan's filters, recomputed here with the reoptimizer; each seed rebuilds its task's instance.
def test_cache_header_and_kept_seeds(tmp_path):
    tasks = IntradaySource(splits={"train": TRAIN}, cache_dir=str(tmp_path)).load("train")
    header, records = read_cache(tmp_path / "train.jsonl")
    kept = expected_kept_seeds(10000, 3, 60)
    assert header == {"split": "train", "n": 3, "seed": 10000, "max_tries": 60, "kept_seeds": kept}
    assert [r["seed"] for r in records] == kept
    assert [r["id"] for r in records] == ["train-000", "train-001", "train-002"]
    for task, rec, s in zip(tasks, records, kept):
        assert rec["cpsat_status"] == "OPTIMAL"
        _, inst = random_valid_instance(random.Random(s))
        assert load_instance(rec["instance"]) == inst
        assert task.question == inst


# ---------------------------------------------------------------- 5. {path} split
# Why: a {path} split reads the frozen file as-is and solves nothing, so it must equal conftest's tiny_tasks built from the same file.
def test_path_split_equals_tiny_tasks(tmp_path, monkeypatch, tiny_tasks):
    forbid_solver(monkeypatch)
    src = IntradaySource(splits={"smoke": {"path": str(TINY_PATH)}}, cache_dir=str(tmp_path))
    assert src.load("smoke") == tiny_tasks


# ---------------------------------------------------------------- 6. tampered / stale
# Why: plan decision 5 - score(question).total is recomputed on read, so an edited score_before no longer matches and must raise ValueError.
def test_tampered_cache_score_before_raises(tmp_path):
    IntradaySource(splits={"train": TRAIN}, cache_dir=str(tmp_path)).load("train")
    path = tmp_path / "train.jsonl"
    header, records = read_cache(path)
    records[0]["answer"]["score_before"] += 1.0
    write_jsonl(path, [{"header": header}] + records)
    with pytest.raises(ValueError):
        IntradaySource(splits={"train": TRAIN}, cache_dir=str(tmp_path)).load("train")


# Why: plan decision 4 - the header records n=2, so a config with n=3 sees a stale cache and must raise ValueError rather than reuse it.
def test_stale_cache_changed_n_raises(tmp_path):
    IntradaySource(splits={"train": {"n": 2, "seed": 10000}}, cache_dir=str(tmp_path)).load("train")
    with pytest.raises(ValueError):
        IntradaySource(splits={"train": {"n": 3, "seed": 10000}}, cache_dir=str(tmp_path)).load("train")


# Why: the integrity check applies to {path} files too; tiny-00's real score_before is 117 (README), so 118 must be rejected.
def test_tampered_path_file_score_before_raises(tmp_path, tiny_records):
    recs = copy.deepcopy(tiny_records)
    assert recs[0]["answer"]["score_before"] == 117.0
    recs[0]["answer"]["score_before"] = 118.0
    bad = tmp_path / "bad.jsonl"
    write_jsonl(bad, recs)
    src = IntradaySource(splits={"smoke": {"path": str(bad)}}, cache_dir=str(tmp_path / "cache"))
    with pytest.raises(ValueError):
        src.load("smoke")


# Why: the integrity check requires score_opt < score_before; setting tiny-00's score_opt to its score_before (117) breaks that and must raise ValueError.
def test_path_file_score_opt_not_below_before_raises(tmp_path, tiny_records):
    recs = copy.deepcopy(tiny_records)
    recs[0]["answer"]["score_opt"] = recs[0]["answer"]["score_before"]
    bad = tmp_path / "bad.jsonl"
    write_jsonl(bad, recs)
    src = IntradaySource(splits={"smoke": {"path": str(bad)}}, cache_dir=str(tmp_path / "cache"))
    with pytest.raises(ValueError):
        src.load("smoke")


# ---------------------------------------------------------------- 7. bad config
# Why: plan decision 7 - an unknown split name raises KeyError naming the valid splits.
def test_unknown_split_raises_keyerror(tmp_path):
    src = IntradaySource(splits={"train": TRAIN}, cache_dir=str(tmp_path))
    with pytest.raises(KeyError) as e:
        src.load("nope")
    assert "train" in str(e.value)


# Why: train covers [10000, 10040) (max_tries 20*2) and val starts at 10010, inside it, so the constructor must raise ValueError.
def test_overlapping_seed_ranges_raise(tmp_path):
    with pytest.raises(ValueError):
        IntradaySource(splits={"train": {"n": 2, "seed": 10000}, "val": {"n": 2, "seed": 10010}},
                       cache_dir=str(tmp_path))


# Why: max_tries=1 tries one seed, which yields at most 1 task, so n=5 can never be reached and load must raise RuntimeError naming the split.
def test_too_few_tasks_raises_runtimeerror(tmp_path):
    src = IntradaySource(splits={"train": {"n": 5, "seed": 10000, "max_tries": 1}}, cache_dir=str(tmp_path))
    with pytest.raises(RuntimeError) as e:
        src.load("train")
    assert "train" in str(e.value)


# ---------------------------------------------------------------- 8. no repeats
# Why: train and val use disjoint seed ranges, so (plan decision 6) no instance may appear in both, compared by a hash of canonical JSON.
def test_train_and_val_share_no_instance(tmp_path):
    src = IntradaySource(splits={"train": TRAIN, "val": VAL}, cache_dir=str(tmp_path))
    src.load("train")
    src.load("val")
    _, train_recs = read_cache(tmp_path / "train.jsonl")
    _, val_recs = read_cache(tmp_path / "val.jsonl")
    train_h = {canon_hash(r["instance"]) for r in train_recs}
    val_h = {canon_hash(r["instance"]) for r in val_recs}
    assert len(train_h) == 3 and len(val_h) == 2
    assert train_h.isdisjoint(val_h)
