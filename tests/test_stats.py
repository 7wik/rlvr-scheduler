"""Tests for step 10, `rlvr_scheduler.stats` (spec: docs/plans/step-10-final.md, "Code changes", and the contract
given to the test-writer).

Written before the implementation. Standard library, yaml and the reoptimizer only (no torch).

Expected values come from tiny hand-worked cases (constant values, constant differences, all-positive differences,
records built by hand) or from the evaluator's own numbers in metrics.json, written by a real smoke run of
configs/smoke.yaml. The exact bootstrap draws are not pinned (the contract fixes the seed and the percentile
indices, not how ids are drawn), so no test depends on a particular random sequence.

The test split (data/intraday-v1/test.jsonl) is never read here.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from rlvr_scheduler.interfaces import RewardBreakdown
from rlvr_scheduler.run import main
from rlvr_scheduler.stats import bootstrap_ci, paired_bootstrap_ci, per_task, step0_checks

ROOT = Path(__file__).parents[1]
SMOKE_ROWS = ["noop", "random", "hillclimb", "cpsat"]
STEP0_KEYS = ("mean_improvement", "parse_rate", "valid_rate", "noop_rate")
CI_KEYS = {"mean", "lower", "upper"}
DIFF_KEYS = {"mean_diff", "lower", "upper", "real"}
STAT_METRICS = ("mean_improvement", "valid_rate")


# ---------------------------------------------------------------- helpers
def _bd(**fields) -> dict:
    """A breakdown dict with every RewardBreakdown field, as run.py writes it to tasks.jsonl."""
    return dataclasses.asdict(RewardBreakdown(**fields))


def _rec(row: str, task_id: str, **fields) -> dict:
    return {"row": row, "task_id": task_id, "completion": "END", "breakdown": _bd(**fields)}


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def _metrics_by_row(out_dir: Path) -> dict[str, dict]:
    return {r["policy"]: r for r in json.loads((out_dir / "metrics.json").read_text())}


def _run_main(cfg: dict, tmp: Path) -> int:
    """Write cfg to tmp and run run.main on it with cwd = repo root (the smoke config's paths are relative)."""
    path = tmp / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return main([str(path)])
    finally:
        os.chdir(old)


# ================================================================ 1. bootstrap_ci
def test_bootstrap_constant_values_give_point_interval():
    """Every resample of five copies of 0.25 has mean 0.25, so the mean and both percentiles are exactly 0.25."""
    assert bootstrap_ci([0.25] * 5) == (0.25, 0.25, 0.25)


def test_bootstrap_single_value():
    """With one value every resample is that value, so (mean, lower, upper) are all that value."""
    assert bootstrap_ci([-0.5], n_resamples=50, seed=3) == (-0.5, -0.5, -0.5)


def test_bootstrap_mean_is_plain_mean():
    """The contract says mean is the plain mean of values, and (0 + 1 + 0.5 + 0.5) / 4 = 0.5 exactly."""
    mean, _, _ = bootstrap_ci([0.0, 1.0, 0.5, 0.5])
    assert mean == 0.5


VARIED = [0.1, 0.7, 1.3, 2.9, 3.1, 5.5, 8.2, 13.0, 21.4, 34.6]


def test_bootstrap_mean_inside_interval_and_inside_data_range():
    """A resample mean can never leave [min, max] of the data, and the sample mean sits near the middle of 1000 resample means, far from the 2.5th and 97.5th percentiles."""
    mean, lower, upper = bootstrap_ci(VARIED)
    assert mean == pytest.approx(_mean(VARIED), abs=1e-12)
    assert min(VARIED) <= lower <= mean <= upper <= max(VARIED)
    assert lower < upper


def test_bootstrap_two_values_hits_the_extremes():
    """Resampling [0, 1] gives means 0, 0.5, 1 with chances 1/4, 1/2, 1/4, so among 1000 resamples about 250 are 0 and 250 are 1; positions 25 and 974 (round(0.025*999), round(0.975*999)) are therefore 0 and 1."""
    assert bootstrap_ci([0.0, 1.0], n_resamples=1000, seed=0) == (0.5, 0.0, 1.0)


def test_bootstrap_deterministic_for_fixed_seed():
    """The resamples come from random.Random(seed), so the same seed gives the same draws and the same result."""
    assert bootstrap_ci(VARIED, seed=7) == bootstrap_ci(VARIED, seed=7)


def test_bootstrap_changes_with_seed_when_values_vary():
    """Different seeds give different draws, and with 10 distinct spread-out values the resample means are almost all distinct, so the percentiles of seeds 0, 1 and 2 cannot all coincide."""
    results = {bootstrap_ci(VARIED, seed=s)[1:] for s in (0, 1, 2)}
    assert len(results) > 1


def test_bootstrap_default_arguments():
    """The contract's defaults are n_resamples=1000 and seed=0, so passing them explicitly must not change the result."""
    assert bootstrap_ci(VARIED) == bootstrap_ci(VARIED, n_resamples=1000, seed=0)


# ================================================================ 2. paired_bootstrap_ci
IDS = ["t0", "t1", "t2", "t3", "t4"]
A_VALS = {"t0": 0.5, "t1": 0.25, "t2": 1.0, "t3": 0.0, "t4": 0.75}


def test_paired_identical_rows_is_zero_and_not_real():
    """Every per-task difference a - b is 0, so every resample mean is 0: mean_diff 0, CI [0, 0], and 0 is not excluded."""
    res = paired_bootstrap_ci(A_VALS, dict(A_VALS))
    assert DIFF_KEYS <= set(res)
    assert res["mean_diff"] == 0.0
    assert res["lower"] == 0.0 and res["upper"] == 0.0
    assert res["real"] is False


def test_paired_constant_positive_shift():
    """b = a - 0.25 on every task (exact in binary), so every difference and every resample mean is 0.25: CI exactly [0.25, 0.25], which excludes 0."""
    b = {k: v - 0.25 for k, v in A_VALS.items()}
    res = paired_bootstrap_ci(A_VALS, b)
    assert res["mean_diff"] == 0.25
    assert res["lower"] == 0.25 and res["upper"] == 0.25
    assert res["real"] is True


def test_paired_constant_negative_shift():
    """b = a + 0.5 on every task, so every difference is -0.5: CI exactly [-0.5, -0.5], and real is True because upper < 0."""
    b = {k: v + 0.5 for k, v in A_VALS.items()}
    res = paired_bootstrap_ci(A_VALS, b)
    assert res["mean_diff"] == -0.5
    assert res["lower"] == -0.5 and res["upper"] == -0.5
    assert res["real"] is True


def test_paired_uses_same_ids_for_both_rows():
    """a and b both vary a lot across tasks but a - b is 0.25 on every task; only pairing (same ids for both) makes every resample difference exactly 0.25 (unpaired draws would spread it)."""
    a = {"t0": 0.0, "t1": 10.0, "t2": -5.0, "t3": 3.0}
    b = {k: v - 0.25 for k, v in a.items()}
    res = paired_bootstrap_ci(a, b, n_resamples=200, seed=1)
    assert (res["lower"], res["upper"]) == (0.25, 0.25)


def test_paired_all_positive_differences_are_real():
    """Differences 0.25, 0.5, 0.75 are all > 0, so every resample mean is > 0, lower > 0 and real is True; mean_diff is (0.25+0.5+0.75)/3 = 0.5."""
    a = {"x": 1.0, "y": 1.0, "z": 1.0}
    b = {"x": 0.75, "y": 0.5, "z": 0.25}
    res = paired_bootstrap_ci(a, b)
    assert res["mean_diff"] == pytest.approx(0.5, abs=1e-12)
    assert 0.25 <= res["lower"] <= res["mean_diff"] <= res["upper"] <= 0.75
    assert res["lower"] > 0
    assert res["real"] is True


def test_paired_balanced_signs_not_real():
    """Ten differences, five +1 and five -1 (mean 0): resample means are symmetric around 0 with spread ~0.3, so the 2.5th percentile is below 0 and the 97.5th above, and real is False."""
    a = {f"t{i}": (1.0 if i % 2 == 0 else 0.0) for i in range(10)}
    b = {f"t{i}": (0.0 if i % 2 == 0 else 1.0) for i in range(10)}
    res = paired_bootstrap_ci(a, b)
    assert res["mean_diff"] == 0.0
    assert res["lower"] < 0 < res["upper"]
    assert res["real"] is False


def test_paired_mean_diff_hand_case():
    """Differences are 0.5, -0.5, 0.5, so the mean difference is 0.5/3 = 1/6."""
    a = {"x": 1.0, "y": 0.0, "z": 0.5}
    b = {"x": 0.5, "y": 0.5, "z": 0.0}
    res = paired_bootstrap_ci(a, b)
    assert res["mean_diff"] == pytest.approx(1 / 6, abs=1e-12)
    assert res["lower"] <= res["mean_diff"] <= res["upper"]
    assert res["real"] == (res["lower"] > 0 or res["upper"] < 0)


def test_paired_deterministic_for_fixed_seed():
    """Resamples come from random.Random(seed), so two calls with the same inputs and seed agree exactly."""
    a = {"x": 1.0, "y": 0.0, "z": 0.5, "w": 0.3}
    b = {"x": 0.5, "y": 0.5, "z": 0.0, "w": 0.9}
    assert paired_bootstrap_ci(a, b, seed=4) == paired_bootstrap_ci(a, b, seed=4)


def test_paired_mismatched_keys_raise():
    """The contract requires the same task ids in a and b, otherwise ValueError."""
    with pytest.raises(ValueError):
        paired_bootstrap_ci({"x": 1.0, "y": 0.0}, {"x": 1.0, "z": 0.0})
    with pytest.raises(ValueError):
        paired_bootstrap_ci({"x": 1.0, "y": 0.0}, {"x": 1.0})


# ================================================================ 3. per_task
def test_per_task_hand_records():
    """valid = parsed and 0 violations; improvement = breakdown improvement when valid, else 0.0 (as in Metrics.mean_improvement)."""
    records = [
        _rec("r", "valid", total=0.5, parsed=True, n_violations=0, score_after=10.0, improvement=0.5),
        _rec("r", "invalid", total=-0.5, parsed=True, n_violations=2, score_after=8.0, improvement=None),
        _rec("r", "parse-error", total=-1.0, parsed=False, error="missing_end"),
        _rec("r", "worse", total=0.0, parsed=True, n_violations=0, score_after=13.0, improvement=-0.75),
        _rec("r", "noop", total=0.0, parsed=True, n_violations=0, score_after=12.0, improvement=0.0, is_noop=True),
        _rec("other", "valid", total=1.0, parsed=True, n_violations=0, score_after=9.0, improvement=1.0),
    ]
    got = per_task(records, "r")
    assert got == {
        "valid": (0.5, True),
        "invalid": (0.0, False),
        "parse-error": (0.0, False),
        "worse": (-0.75, True),          # raw, unclipped: a valid answer worse than before keeps its negative value
        "noop": (0.0, True),
    }


def test_per_task_selects_only_its_row():
    """Records of other rows must be ignored, so row "other" sees only its own task with improvement 1.0."""
    records = [
        _rec("r", "a", total=0.5, parsed=True, n_violations=0, score_after=1.0, improvement=0.5),
        _rec("other", "a", total=1.0, parsed=True, n_violations=0, score_after=1.0, improvement=1.0),
    ]
    assert per_task(records, "other") == {"a": (1.0, True)}


# ================================================================ 4. step0_checks
def _grpo_select(step0: dict, later: dict | None = None) -> dict:
    evals = [{"step": 0, "checkpoint": "checkpoint-0", "mean_reward": 0.1, **step0}]
    if later is not None:
        evals.append({"step": 25, "checkpoint": "checkpoint-25", "mean_reward": 0.2, **later})
    return {"evals": evals, "kept_step": 0, "kept_checkpoint": "checkpoint-0", "rl_improved": False}


SFT_ROW = {"policy": "sft-only", "n": 50, "mean_improvement": 0.3, "parse_rate": 0.9, "valid_rate": 0.8,
           "pct_optimal": 0.1, "noop_rate": 0.2, "mean_moved": 1.5, "mean_agents_affected": 1.2}
ZS_ROW = {"policy": "qwen-0.5b-zeroshot", "n": 50, "mean_improvement": 0.0, "parse_rate": 0.1, "valid_rate": 0.05,
          "pct_optimal": 0.0, "noop_rate": 0.05, "mean_moved": None, "mean_agents_affected": None}
JOB1 = [{"policy": "noop", "n": 50, "mean_improvement": 0.0, "parse_rate": 1.0, "valid_rate": 1.0,
         "pct_optimal": 0.0, "noop_rate": 1.0, "mean_moved": 0.0, "mean_agents_affected": 0.0},
        ZS_ROW, SFT_ROW]
PAIRS = [("sft+rl", "sft-only"), ("rl-only", "qwen-0.5b-zeroshot")]


def _step0_of(row: dict) -> dict:
    return {k: row[k] for k in STEP0_KEYS}


def test_step0_exact_match():
    """Each step-0 eval is a copy of its reference row's four metrics, so every pair matches and compared holds [step0, reference] equal values."""
    selects = {"sft+rl": _grpo_select(_step0_of(SFT_ROW), later={k: 0.99 for k in STEP0_KEYS}),
               "rl-only": _grpo_select(_step0_of(ZS_ROW))}
    out = step0_checks(selects, JOB1, PAIRS)
    assert [(r["row"], r["reference"]) for r in out] == PAIRS
    for r, ref in zip(out, (SFT_ROW, ZS_ROW)):
        assert r["match"] is True
        assert set(r["compared"]) == set(STEP0_KEYS)
        for k in STEP0_KEYS:
            assert list(r["compared"][k]) == [ref[k], ref[k]]


def test_step0_mismatch_on_one_key():
    """sft+rl's step-0 valid_rate is 0.7 against sft-only's 0.8 (a 0.1 gap, far above 1e-9), so that pair does not match while rl-only still does."""
    bad = dict(_step0_of(SFT_ROW), valid_rate=0.7)
    selects = {"sft+rl": _grpo_select(bad), "rl-only": _grpo_select(_step0_of(ZS_ROW))}
    out = {r["row"]: r for r in step0_checks(selects, JOB1, PAIRS)}
    assert out["sft+rl"]["match"] is False
    assert list(out["sft+rl"]["compared"]["valid_rate"]) == [0.7, 0.8]
    assert out["rl-only"]["match"] is True


def test_step0_uses_first_eval_only():
    """The contract says the first entry of evals is step 0; a later eval that differs must not affect the result."""
    selects = {"sft+rl": _grpo_select(_step0_of(SFT_ROW), later={k: 0.0 for k in STEP0_KEYS})}
    out = step0_checks(selects, JOB1, [("sft+rl", "sft-only")])
    assert out[0]["match"] is True


def test_step0_difference_within_tol_matches():
    """A gap of 1e-12 on mean_improvement is below tol = 1e-9, so it counts as a match; a gap of 1e-6 is above it and does not."""
    close = dict(_step0_of(SFT_ROW), mean_improvement=SFT_ROW["mean_improvement"] + 1e-12)
    far = dict(_step0_of(SFT_ROW), mean_improvement=SFT_ROW["mean_improvement"] + 1e-6)
    assert step0_checks({"sft+rl": _grpo_select(close)}, JOB1, [("sft+rl", "sft-only")])[0]["match"] is True
    assert step0_checks({"sft+rl": _grpo_select(far)}, JOB1, [("sft+rl", "sft-only")])[0]["match"] is False


def test_step0_custom_tol():
    """With tol=1e-3 a 1e-6 gap is inside the tolerance, so it matches."""
    far = dict(_step0_of(SFT_ROW), mean_improvement=SFT_ROW["mean_improvement"] + 1e-6)
    out = step0_checks({"sft+rl": _grpo_select(far)}, JOB1, [("sft+rl", "sft-only")], tol=1e-3)
    assert out[0]["match"] is True


def test_step0_missing_row_raises():
    """The contract says a row absent from grpo_selects raises ValueError (nothing to compare)."""
    with pytest.raises(ValueError):
        step0_checks({"sft+rl": _grpo_select(_step0_of(SFT_ROW))}, JOB1, PAIRS)


def test_step0_missing_reference_raises():
    """The contract says a reference absent from job 1's metrics raises ValueError."""
    selects = {"sft+rl": _grpo_select(_step0_of(SFT_ROW))}
    with pytest.raises(ValueError):
        step0_checks(selects, [ZS_ROW], [("sft+rl", "sft-only")])


# ================================================================ 5. integration with a real smoke run
@pytest.fixture(scope="module")
def smoke_out(tmp_path_factory):
    """configs/smoke.yaml run by run.main with only output_dir redirected to a tmp folder."""
    tmp = tmp_path_factory.mktemp("stats_smoke")
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text())
    cfg["output_dir"] = str(tmp / "out")
    assert _run_main(cfg, tmp) == 0
    return tmp / "out"


def test_per_task_means_equal_evaluator_metrics(smoke_out):
    """Metrics.mean_improvement averages the raw improvement over all tasks with invalid ones as 0, and valid_rate is the share that parse with 0 violations, so the per_task means must reproduce metrics.json for every row."""
    records = _read_jsonl(smoke_out / "tasks.jsonl")
    metrics = _metrics_by_row(smoke_out)
    assert set(metrics) == set(SMOKE_ROWS)
    for row in SMOKE_ROWS:
        got = per_task(records, row)
        assert len(got) == metrics[row]["n"]
        assert _mean(imp for imp, _ in got.values()) == pytest.approx(metrics[row]["mean_improvement"], abs=1e-12)
        assert _mean(float(v) for _, v in got.values()) == pytest.approx(metrics[row]["valid_rate"], abs=1e-12)


STATS_SECTION = {"n_resamples": 1000, "seed": 0, "comparisons": [["hillclimb", "noop"], ["cpsat", "hillclimb"]]}


@pytest.fixture(scope="module")
def stats_out(tmp_path_factory):
    """The smoke config plus a stats section, run by run.main and then by the stats CLI (as a subprocess, cwd = repo root)."""
    tmp = tmp_path_factory.mktemp("stats_cli")
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text())
    cfg["output_dir"] = str(tmp / "out")
    cfg["stats"] = STATS_SECTION
    assert _run_main(cfg, tmp) == 0
    proc = subprocess.run([sys.executable, "-m", "rlvr_scheduler.stats", str(tmp / "cfg.yaml")],
                          cwd=ROOT, capture_output=True, text=True, timeout=300)
    return proc, tmp / "out"


def test_cli_exits_zero_and_writes_files(stats_out):
    """The CLI contract: read output_dir/tasks.jsonl and write output_dir/stats.json and stats.md."""
    proc, out = stats_out
    assert proc.returncode == 0, proc.stderr
    assert (out / "stats.json").is_file()
    md = (out / "stats.md").read_text()
    assert md.strip()
    for row in SMOKE_ROWS:
        assert row in md


def test_cli_per_row_results_match_metrics(stats_out):
    """Per-row means are the plain means of per_task values, which equal metrics.json's mean_improvement and valid_rate; noop (all 0) and cpsat (all 1, valid) are constant, so their CIs are points."""
    proc, out = stats_out
    assert proc.returncode == 0, proc.stderr
    stats = json.loads((out / "stats.json").read_text())
    metrics = _metrics_by_row(out)
    rows = stats["rows"]
    assert set(rows) == set(SMOKE_ROWS)
    for row in SMOKE_ROWS:
        for m in STAT_METRICS:
            ci = rows[row][m]
            assert CI_KEYS <= set(ci)
            assert ci["mean"] == pytest.approx(metrics[row][m], abs=1e-12)
            assert ci["lower"] <= ci["mean"] + 1e-12 and ci["mean"] <= ci["upper"] + 1e-12
    assert (rows["noop"]["mean_improvement"]["lower"], rows["noop"]["mean_improvement"]["upper"]) == (0.0, 0.0)
    assert (rows["cpsat"]["mean_improvement"]["lower"], rows["cpsat"]["mean_improvement"]["upper"]) == (1.0, 1.0)
    assert (rows["cpsat"]["valid_rate"]["lower"], rows["cpsat"]["valid_rate"]["upper"]) == (1.0, 1.0)


def test_cli_comparisons_match_metrics(stats_out):
    """noop scores 0 on every task, so hillclimb - noop's mean improvement difference is hillclimb's metrics.json mean_improvement minus 0; each valid_rate difference is the difference of the two rows' valid_rate."""
    proc, out = stats_out
    assert proc.returncode == 0, proc.stderr
    stats = json.loads((out / "stats.json").read_text())
    metrics = _metrics_by_row(out)
    comps = stats["comparisons"]
    assert [[c["a"], c["b"]] for c in comps] == STATS_SECTION["comparisons"]
    for c in comps:
        for m in STAT_METRICS:
            d = c[m]
            assert DIFF_KEYS <= set(d)
            assert d["mean_diff"] == pytest.approx(metrics[c["a"]][m] - metrics[c["b"]][m], abs=1e-12)
            assert d["lower"] <= d["mean_diff"] + 1e-12 and d["mean_diff"] <= d["upper"] + 1e-12
            assert d["real"] == (d["lower"] > 0 or d["upper"] < 0)
    hc_noop = comps[0]["mean_improvement"]
    assert hc_noop["mean_diff"] == pytest.approx(metrics["hillclimb"]["mean_improvement"] - 0.0, abs=1e-12)
