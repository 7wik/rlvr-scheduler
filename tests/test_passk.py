"""Tests for experiment 13 (src/rlvr_scheduler/passk.py): pass@k, signal shares, verdicts, and the sampling CLI.

Definitions and decision rules: experiments/13-passk-h2-h3/README.md. Every expected value below is worked
out by hand (stated in the test's docstring) or recomputed with the real TieredReward + EditCodec.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from conftest import FIXTURES, load_tiny_records, record_to_task
from rlvr_scheduler import passk
from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.interfaces import RewardBreakdown
from rlvr_scheduler.rewards.tiered import TieredReward

FIXTURE_FILE = (FIXTURES / "tiny_tasks.jsonl").resolve()
FIXTURE_SHA = hashlib.sha256(FIXTURE_FILE.read_bytes()).hexdigest()
ALL_IDS = sorted(rec["id"] for rec in load_tiny_records())          # hand-01, tiny-00, ..., tiny-08
BREAKDOWN_KEYS = {f.name for f in dataclasses.fields(RewardBreakdown)}
OUTCOMES = ("valid", "improved", "half", "optimal")


def _bd(parsed: bool = True, n_violations: int | None = 0, improvement: float | None = 0.0) -> dict:
    """A breakdown dict shaped like dataclasses.asdict(RewardBreakdown); total is irrelevant to these tests."""
    return {"total": 0.0, "parsed": parsed, "error": None if parsed else "bad_line",
            "n_violations": n_violations, "score_after": None if not parsed else 1.0,
            "improvement": improvement, "is_noop": False}


UNPARSED = _bd(parsed=False, n_violations=None, improvement=None)
INVALID = _bd(n_violations=2, improvement=None)


# ================================================================ 1. pass_at_k
@pytest.mark.parametrize("n,c,k,expected", [
    (4, 1, 2, 0.5),      # 1 - C(3,2)/C(4,2) = 1 - 3/6
    (4, 0, 2, 0.0),      # no successes: C(n,k)/C(n,k) = 1
    (4, 4, 2, 1.0),      # all succeed: C(0,2) = 0
    (64, 16, 1, 0.25),   # k = 1 reduces to c/n = 16/64
    (5, 2, 3, 0.9),      # 1 - C(3,3)/C(5,3) = 1 - 1/10
    (4, 3, 2, 1.0),      # n - c = 1 < k, so every 2-subset holds a success: C(1,2) = 0
])
def test_pass_at_k_hand_cases(n, c, k, expected):
    """Values worked by hand from 1 - C(n-c,k)/C(n,k) (Chen et al. 2021), as listed per case."""
    assert passk.pass_at_k(n, c, k) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("n,c,k", [(4, 1, 5), (4, -1, 2), (4, 5, 2)])
def test_pass_at_k_rejects_bad_arguments(n, c, k):
    """k > n has no k-subset and c outside [0, n] is not a count of n answers, so both are errors."""
    with pytest.raises(ValueError):
        passk.pass_at_k(n, c, k)


# ================================================================ 2. signal_share (s_G)
@pytest.mark.parametrize("rewards,G,expected", [
    ([0.5, 0.5, 0.5, 0.5], 4, 0.0),       # one reward value, p = 1: 1 - 1^4
    ([0.0, 1.0], 2, 0.5),                  # 1 - (0.5^2 + 0.5^2)
    ([-0.5, 0.0, 0.0, 1.0], 2, 0.625),     # 1 - (0.25^2 + 0.5^2 + 0.25^2) = 1 - 0.375
    ([-0.5, 0.0, 0.0, 1.0], 1, 0.0),       # a group of 1 never holds two rewards: 1 - sum p_v = 0
])
def test_signal_share_hand_cases(rewards, G, expected):
    """1 - sum_v p_v^G with p_v the share of each exact reward value, worked by hand per case."""
    assert passk.signal_share(rewards, G) == pytest.approx(expected, abs=1e-12)


# ================================================================ 3. improvement_signal_share (u_G)
@pytest.mark.parametrize("p,G,expected", [
    (0.5, 2, 0.5),     # 1 - 0.25 - 0.25
    (0.0, 4, 0.0),     # never improves: 1 - 0 - 1
    (1.0, 4, 0.0),     # always improves: 1 - 1 - 0
    (0.5, 4, 0.875),   # 1 - 1/16 - 1/16
])
def test_improvement_signal_share_hand_cases(p, G, expected):
    """1 - p^G - (1-p)^G worked by hand per case."""
    assert passk.improvement_signal_share(p, G) == pytest.approx(expected, abs=1e-12)


# ================================================================ 4. bin_task
@pytest.mark.parametrize("c,n,expected", [(0, 64, "never"), (64, 64, "always"), (1, 64, "sometimes"),
                                          (63, 64, "sometimes")])
def test_bin_task(c, n, expected):
    """README bins: never c = 0, always c = n, sometimes strictly between."""
    assert passk.bin_task(c, n) == expected


# ================================================================ 5. succeeded
@pytest.mark.parametrize("bd,expected", [
    (UNPARSED,                        {"valid": False, "improved": False, "half": False, "optimal": False}),
    (INVALID,                         {"valid": False, "improved": False, "half": False, "optimal": False}),
    (_bd(improvement=0.0),            {"valid": True, "improved": False, "half": False, "optimal": False}),
    (_bd(improvement=-0.3),           {"valid": True, "improved": False, "half": False, "optimal": False}),
    (_bd(improvement=0.25),           {"valid": True, "improved": True, "half": False, "optimal": False}),
    (_bd(improvement=0.5),            {"valid": True, "improved": True, "half": True, "optimal": False}),
    (_bd(improvement=1.0),            {"valid": True, "improved": True, "half": True, "optimal": True}),
])
def test_succeeded_per_outcome(bd, expected):
    """README definitions: valid = parsed and 0 violations; improved > 0; half >= 0.5; optimal >= 1.0, all need valid."""
    assert {o: passk.succeeded(bd, o) for o in OUTCOMES} == expected


def test_succeeded_unknown_outcome():
    """Only the four README outcomes exist, so any other name is an error."""
    with pytest.raises(ValueError):
        passk.succeeded(_bd(improvement=1.0), "excellent")


# ================================================================ 6. best_of_n
@pytest.mark.parametrize("bds,expected", [
    ([INVALID, _bd(improvement=0.3), _bd(improvement=0.7)], 0.7),   # best valid answer is 0.7
    ([INVALID, UNPARSED], 0.0),                                    # no valid answer: each counts as 0
    ([_bd(improvement=-0.5), _bd(improvement=-0.2)], -0.2),         # all valid, so no 0 floor: max is -0.2
    ([_bd(improvement=-0.5), INVALID], 0.0),                        # invalid counts as 0 > -0.5
])
def test_best_of_n(bds, expected):
    """max over answers of (improvement if valid else 0.0), worked by hand per case."""
    assert passk.best_of_n(bds) == pytest.approx(expected, abs=1e-12)


# ================================================================ 7. h2_verdict
# The exact 0.15 boundary on u16 - u4 is not representable in binary floats, so it is not tested;
# values below are exact binary fractions with a clear margin.
@pytest.mark.parametrize("u4,u16,expected", [
    (0.25, 0.5, "supported"),        # u4 < 0.5 and gain 0.25 >= 0.15
    (0.5, 0.9, "not supported"),     # u4 = 0.5 is not < 0.5
    (0.75, 0.75, "not supported"),   # u4 >= 0.5 regardless of the gain
    (0.25, 0.375, "ability-limited"),  # u4 < 0.5, gain 0.125 < 0.15
    (0.2, 0.3, "ability-limited"),   # u4 < 0.5, gain ~0.1 < 0.15
])
def test_h2_verdict(u4, u16, expected):
    """README H2 rule: supported iff u4 < 0.5 and u16 - u4 >= 0.15; not supported iff u4 >= 0.5; else ability-limited."""
    assert passk.h2_verdict(u4, u16) == expected


# ================================================================ 8. h3_verdict
@pytest.mark.parametrize("pass1,pass64,expected", [
    (0.1, 0.25, "ability"),     # pass@64 < 0.3
    (0.1, 0.3, "both"),         # pass@64 = 0.3 is not < 0.3, and < 0.6
    (0.29, 0.6, "rl levers"),   # pass@64 >= 0.6 and pass@1 < 0.3
    (0.3, 0.6, "both"),         # pass@1 = 0.3 is not < 0.3
    (0.5, 0.9, "both"),         # high pass@64 but pass@1 not rare
])
def test_h3_verdict(pass1, pass64, expected):
    """README H3 table: ability if pass@64 < 0.3; rl levers if pass@64 >= 0.6 and pass@1 < 0.3; else both."""
    assert passk.h3_verdict(pass1, pass64) == expected


# ================================================================ 9-12. the `sample` CLI
N_SAMPLES = 5
TRAIN_LIMIT = 3


def _config(tmp_path: Path, sha: str = FIXTURE_SHA, passk_splits: dict | None = None) -> Path:
    splits = passk_splits or {"train": TRAIN_LIMIT, "val": None}
    cfg = {
        "device": "cpu",
        "dtype": "float32",
        "output_dir": str(tmp_path / "out"),
        "source": {"name": "intraday", "cache_dir": str(tmp_path / "cache"),
                   "splits": {"train": {"path": str(FIXTURE_FILE)}, "val": {"path": str(FIXTURE_FILE)}}},
        "codec": {"name": "edit", "task": "intraday"},
        "reward": {"name": "tiered", "reference": "optimum"},
        "policy": {"name": "random", "seed": 0},
        "name": "random-test",
        "passk": {"n": N_SAMPLES,
                  "splits": splits,
                  "sha256": {name: sha for name in splits}},
    }
    path = tmp_path / "passk.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _samples(tmp_path: Path) -> Path:
    return tmp_path / "out" / "samples.jsonl"


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _expected_pairs() -> set[tuple[str, str]]:
    return {("train", i) for i in ALL_IDS[:TRAIN_LIMIT]} | {("val", i) for i in ALL_IDS}


def _fails(fn) -> bool:
    """True if fn() raises SystemExit/an exception or returns a nonzero code."""
    try:
        return fn() not in (0, None)
    except (SystemExit, Exception):
        return True


def test_sample_with_limit_writes_exactly_limit_records(tmp_path):
    """--limit caps the total tasks processed in one call, so 2 records, each an expected (split, task_id)."""
    passk.main(["sample", str(_config(tmp_path)), "--limit", "2"])
    recs = _read(_samples(tmp_path))
    assert len(recs) == 2
    assert {(r["split"], r["task_id"]) for r in recs} <= _expected_pairs()


def test_sample_full_run_records_and_rewards(tmp_path):
    """train takes the first 3 ids sorted and val (null) all 10; each breakdown equals the real TieredReward on that text."""
    assert passk.main(["sample", str(_config(tmp_path))]) in (0, None)
    recs = _read(_samples(tmp_path))
    pairs = [(r["split"], r["task_id"]) for r in recs]
    assert len(pairs) == len(set(pairs))
    assert set(pairs) == _expected_pairs()

    tasks = {rec["id"]: record_to_task(rec) for rec in load_tiny_records()}
    reward = TieredReward(EditCodec(), reference="optimum")
    for r in recs:
        assert r["model"] == "random-test"
        assert len(r["completions"]) == N_SAMPLES and all(isinstance(c, str) for c in r["completions"])
        assert len(r["breakdowns"]) == N_SAMPLES
        assert r["num_tokens"] is None or len(r["num_tokens"]) == N_SAMPLES
        for text, bd in zip(r["completions"], r["breakdowns"]):
            assert set(bd) == BREAKDOWN_KEYS
            assert bd == dataclasses.asdict(reward(tasks[r["task_id"]], text))


def test_sample_resumes_without_duplicates(tmp_path):
    """A second call skips tasks already in samples.jsonl, so each pair appears once and old lines stay byte-identical."""
    cfg = _config(tmp_path)
    passk.main(["sample", str(cfg), "--limit", "2"])
    first_lines = _samples(tmp_path).read_text().splitlines()
    passk.main(["sample", str(cfg)])
    lines = [ln for ln in _samples(tmp_path).read_text().splitlines() if ln.strip()]
    assert lines[:2] == first_lines
    pairs = [(json.loads(ln)["split"], json.loads(ln)["task_id"]) for ln in lines]
    assert len(pairs) == len(set(pairs))
    assert set(pairs) == _expected_pairs()


def test_sample_sha_mismatch_stops_before_writing(tmp_path):
    """Frozen-data rule: a data file whose sha256 differs from the config must stop the run before any sample."""
    cfg = _config(tmp_path, sha="0" * 64)
    assert _fails(lambda: passk.main(["sample", str(cfg)]))
    assert not _samples(tmp_path).exists()


def test_sample_unknown_split_is_an_error(tmp_path):
    """A passk split that the source does not define cannot be loaded, so the run must fail."""
    cfg = _config(tmp_path, passk_splits={"train": TRAIN_LIMIT, "test": None})
    assert _fails(lambda: passk.main(["sample", str(cfg)]))


def test_sample_in_chunks_keeps_n_answers(tmp_path):
    """n = 6 drawn as 3 calls of chunk = 2 must still store 6 scored answers per task (2 + 2 + 2)."""
    path = _config(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    cfg["passk"].update(n=6, chunk=2)
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    passk.main(["sample", str(path), "--limit", "2"])
    recs = _read(_samples(tmp_path))
    assert len(recs) == 2
    assert all(len(r["completions"]) == 6 and len(r["breakdowns"]) == 6 for r in recs)


def test_sample_chunk_must_divide_n(tmp_path):
    """n = 5 cannot be split into equal chunks of 2, so the run must stop instead of drawing 4 or 6 answers."""
    path = _config(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    cfg["passk"]["chunk"] = 2
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    assert _fails(lambda: passk.main(["sample", str(path)]))
