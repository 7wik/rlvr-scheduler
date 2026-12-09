"""Tests for step 6: registry.py, trainers/none.py, run.py and configs/smoke.yaml.

Written from docs/plans/step-6-run-smoke.md before the implementation exists.
Expected values come only from the cached fixtures (score_before, score_opt, hillclimb_score),
or from facts known by hand: no-op scores 0 and moves nothing; the cpsat answer scores 1.0.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from conftest import load_tiny_records
from rlvr_scheduler.interfaces import (
    EvalResult,
    Metrics,
    Policy,
    RewardBreakdown,
    Trainer,
)
from rlvr_scheduler.registry import REGISTRY, build
from rlvr_scheduler.run import check_smoke, main
from rlvr_scheduler.trainers.none import NoTrainer

ROOT = Path(__file__).parents[1]
FIXTURE_FILE = ROOT / "tests" / "fixtures" / "tiny_tasks.jsonl"
SMOKE_ROWS = ["noop", "random", "hillclimb", "cpsat"]
METRIC_FIELDS = {f.name for f in dataclasses.fields(Metrics)}
BREAKDOWN_FIELDS = {f.name for f in dataclasses.fields(RewardBreakdown)}


# ---------------------------------------------------------------- expected values from the fixtures
def _hillclimb_improvements() -> list[float]:
    """(sb - hillclimb_score) / (sb - so) for each cached record."""
    out = []
    for rec in load_tiny_records():
        sb, so = rec["answer"]["score_before"], rec["answer"]["score_opt"]
        out.append((sb - rec["hillclimb_score"]) / (sb - so))
    return out


HC_IMPROVEMENTS = _hillclimb_improvements()
HC_MEAN = sum(HC_IMPROVEMENTS) / len(HC_IMPROVEMENTS)
HC_PCT_OPTIMAL = sum(1 for x in HC_IMPROVEMENTS if x >= 1.0) / len(HC_IMPROVEMENTS)
N_TASKS = len(HC_IMPROVEMENTS)
TASK_IDS = [rec["id"] for rec in load_tiny_records()]


# ---------------------------------------------------------------- helpers
def _source_spec(tmp_path: Path, splits: dict | None = None) -> dict:
    return {
        "name": "intraday",
        "cache_dir": str(tmp_path / "cache"),
        "splits": splits or {"smoke": {"path": str(FIXTURE_FILE)}},
    }


def _config(tmp_path: Path, rows: list[dict], **overrides) -> dict:
    cfg = {
        "device": "cpu",
        "dtype": "float32",
        "output_dir": str(tmp_path / "out"),
        "source": _source_spec(tmp_path),
        "eval_split": "smoke",
        "codec": {"name": "edit", "task": "intraday"},
        "reward": {"name": "tiered", "reference": "optimum"},
        "eval": {"name": "basic", "reference": "optimum"},
        "rows": rows,
    }
    cfg.update(overrides)
    return cfg


def _write(cfg: dict, path: Path) -> Path:
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _metrics_by_row(out_dir: Path) -> dict[str, dict]:
    rows = json.loads((Path(out_dir) / "metrics.json").read_text())
    return {r["policy"]: r for r in rows}


def _row_line(stdout: str, name: str) -> str:
    for line in stdout.splitlines():
        if line.strip().startswith(name):
            return line
    raise AssertionError(f"no printed line starts with row name {name!r}")


def _row_positions(stdout: str, names: list[str]) -> list[int]:
    lines = [ln.strip() for ln in stdout.splitlines()]
    pos = []
    for name in names:
        hits = [i for i, ln in enumerate(lines) if ln.startswith(name)]
        assert hits, f"row {name!r} not printed"
        pos.append(hits[0])
    return pos


def _codec():
    return build("codec", {"name": "edit", "task": "intraday"})


# ---------------------------------------------------------------- the smoke run, once per module
@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    """Run main on configs/smoke.yaml with only output_dir redirected; cwd = repo root so its relative
    paths resolve. Returns (exit code, stdout, output dir, seconds)."""
    tmp = tmp_path_factory.mktemp("smoke")
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text())
    cfg["output_dir"] = str(tmp / "out")
    cfg_path = _write(cfg, tmp / "smoke.yaml")
    buf = io.StringIO()
    old_cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        start = time.perf_counter()
        with contextlib.redirect_stdout(buf):
            code = main([str(cfg_path)])
        elapsed = time.perf_counter() - start
    finally:
        os.chdir(old_cwd)
    return code, buf.getvalue(), tmp / "out", elapsed


# ================================================================ 1. registry
def test_registry_has_every_smoke_name():
    """The plan's REGISTRY lists exactly these kinds and names for the smoke config."""
    assert {"intraday"} <= set(REGISTRY["source"])
    assert {"edit"} <= set(REGISTRY["codec"])
    assert {"tiered"} <= set(REGISTRY["reward"])
    assert {"none"} <= set(REGISTRY["trainer"])
    assert {"noop", "random", "solver"} <= set(REGISTRY["policy"])
    assert {"basic"} <= set(REGISTRY["evaluator"])


def test_registry_builds_every_smoke_component(tmp_path):
    """Each name in the smoke config maps to a class implementing its interface, so every build must succeed."""
    from rlvr_scheduler.interfaces import Codec, Evaluator, InstanceSource, Reward

    codec = _codec()
    reward = build("reward", {"name": "tiered", "reference": "optimum"}, codec=codec)
    source = build("source", _source_spec(tmp_path))
    evaluator = build("evaluator", {"name": "basic", "reference": "optimum"}, codec=codec, reward=reward)
    trainer = build("trainer", {"name": "none"}, codec=codec)
    assert isinstance(codec, Codec)
    assert isinstance(reward, Reward)
    assert isinstance(source, InstanceSource)
    assert isinstance(evaluator, Evaluator)
    assert isinstance(trainer, Trainer)
    for spec in ({"name": "noop"}, {"name": "random", "seed": 0},
                 {"name": "solver", "solver": "hillclimb"}, {"name": "solver", "solver": "cpsat"}):
        # Extra deps must be dropped for constructors that do not ask for them (NoopPolicy takes none).
        assert isinstance(build("policy", spec, codec=codec, reward=reward), Policy)


def test_build_passes_only_deps_the_constructor_asks_for(monkeypatch):
    """By the plan's rule, a constructor taking only `codec` gets codec and not reward, one taking none gets none."""
    seen = {}

    class WantsCodec(Policy):
        name = "wants-codec"

        def __init__(self, codec, k=1):
            seen["codec_args"] = (codec, k)

        def generate(self, prompts, n=1, questions=None):
            return [["END"] * n for _ in prompts]

    class WantsNothing(Policy):
        name = "wants-nothing"

        def __init__(self):
            seen["nothing"] = True

        def generate(self, prompts, n=1, questions=None):
            return [["END"] * n for _ in prompts]

    monkeypatch.setitem(REGISTRY["policy"], "wants-codec", WantsCodec)
    monkeypatch.setitem(REGISTRY["policy"], "wants-nothing", WantsNothing)
    codec_obj, reward_obj = object(), object()
    build("policy", {"name": "wants-codec", "k": 3}, codec=codec_obj, reward=reward_obj)
    build("policy", {"name": "wants-nothing"}, codec=codec_obj, reward=reward_obj)
    assert seen["codec_args"] == (codec_obj, 3)
    assert seen["nothing"] is True


def test_build_unknown_name_raises_value_error_listing_choices():
    """The plan says an unknown name raises ValueError naming the choices, which for policy are noop, random, solver."""
    with pytest.raises(ValueError) as exc:
        build("policy", {"name": "no-such-policy"})
    msg = str(exc.value)
    for choice in ("noop", "random", "solver"):
        assert choice in msg


def test_build_unknown_setting_raises_type_error():
    """The plan says a typo'd setting reaches the constructor, and NoopPolicy() accepts no settings, so TypeError."""
    with pytest.raises(TypeError):
        build("policy", {"name": "noop", "sede": 0})


# ================================================================ 2. NoTrainer
def test_no_trainer_returns_the_same_policy_object(tmp_path):
    """NoTrainer means "no training", so train must hand back the very object it received."""
    codec = _codec()
    reward = build("reward", {"name": "tiered", "reference": "optimum"}, codec=codec)
    source = build("source", _source_spec(tmp_path))
    policy = build("policy", {"name": "noop"})
    trainer = build("trainer", {"name": "none"}, codec=codec)
    assert isinstance(trainer, NoTrainer)
    assert trainer.train(policy, source, reward, {}) is policy


# ================================================================ 3. end to end (configs/smoke.yaml)
def test_smoke_main_returns_zero_and_prints_pass(smoke_run):
    """All smoke invariants hold for correct policies (noop 0, cpsat 1, hillclimb in [0,1]), so exit 0 and no FAIL."""
    code, out, _, _ = smoke_run
    assert code == 0
    assert "PASS" in out
    assert "FAIL" not in out


def test_smoke_prints_one_line_per_row_in_config_order(smoke_run):
    """configs/smoke.yaml lists rows noop, random, hillclimb, cpsat in that order (plan, "The config")."""
    _, out, _, _ = smoke_run
    pos = _row_positions(out, SMOKE_ROWS)
    assert pos == sorted(pos)


def test_smoke_noop_row_values(smoke_run):
    """The no-op answer is the published schedule: parses, valid, improvement 0, nothing moved, so no-op rate 1."""
    _, _, out_dir, _ = smoke_run
    m = _metrics_by_row(out_dir)["noop"]
    assert m["n"] == N_TASKS
    assert m["parse_rate"] == 1.0
    assert m["valid_rate"] == 1.0
    assert m["mean_improvement"] == 0.0
    assert m["pct_optimal"] == 0.0
    assert m["noop_rate"] == 1.0
    assert m["mean_moved"] == 0
    assert m["mean_agents_affected"] == 0


def test_smoke_cpsat_row_values(smoke_run):
    """CP-SAT reaches score_opt on every task (fixtures are OPTIMAL), so improvement 1.0 and 100% optimal."""
    _, _, out_dir, _ = smoke_run
    m = _metrics_by_row(out_dir)["cpsat"]
    assert m["n"] == N_TASKS
    assert m["valid_rate"] == 1.0
    assert m["mean_improvement"] == pytest.approx(1.0, abs=1e-9)
    assert m["pct_optimal"] == 1.0
    assert m["noop_rate"] == 0.0


def test_smoke_hillclimb_row_values(smoke_run):
    """Hillclimb's mean equals the average of cached (sb - hillclimb_score)/(sb - so), ~0.9148, optimal on 7 of 10."""
    _, _, out_dir, _ = smoke_run
    m = _metrics_by_row(out_dir)["hillclimb"]
    assert HC_PCT_OPTIMAL == 0.7  # sanity on the fixture itself (README table)
    assert m["n"] == N_TASKS
    assert m["valid_rate"] == 1.0
    assert m["mean_improvement"] == pytest.approx(HC_MEAN, abs=1e-6)
    assert m["pct_optimal"] == pytest.approx(HC_PCT_OPTIMAL)


def test_smoke_printed_means_match_metrics(smoke_run):
    """The plan prints mean improvement to 3 decimals ("noop mean 0.000", "cpsat mean 1.000"), from the same Metrics."""
    _, out, out_dir, _ = smoke_run
    metrics = _metrics_by_row(out_dir)
    assert f"{0.0:.3f}" in _row_line(out, "noop")
    assert f"{1.0:.3f}" in _row_line(out, "cpsat")
    assert f"{HC_MEAN:.3f}" in _row_line(out, "hillclimb")
    for name in SMOKE_ROWS:
        assert f"{metrics[name]['mean_improvement']:.3f}" in _row_line(out, name)


# ================================================================ 4. command line
def test_command_line_exits_zero_and_prints_table(tmp_path):
    """The gate command is `python -m rlvr_scheduler.run <config>`; on correct policies it must exit 0 with every row."""
    cfg = yaml.safe_load((ROOT / "configs" / "smoke.yaml").read_text())
    cfg["output_dir"] = str(tmp_path / "out")
    cfg_path = _write(cfg, tmp_path / "smoke.yaml")
    proc = subprocess.run(
        [sys.executable, "-m", "rlvr_scheduler.run", str(cfg_path)],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    pos = _row_positions(proc.stdout, SMOKE_ROWS)
    assert pos == sorted(pos)
    assert "FAIL" not in proc.stdout


# ================================================================ 5. saved files
def test_saved_table_md_has_rows_and_disruption_columns(smoke_run):
    """Owner decision 5: table.md is the printed table and includes mean moved and mean agents affected."""
    _, _, out_dir, _ = smoke_run
    text = (out_dir / "table.md").read_text()
    lower = text.lower()
    assert "moved" in lower
    assert "agents" in lower
    for name in SMOKE_ROWS:
        assert name in text


def test_saved_metrics_json_has_four_full_rows(smoke_run):
    """Owner decision 5: metrics.json holds one full Metrics per row, labeled by row name, in config order."""
    _, _, out_dir, _ = smoke_run
    rows = json.loads((out_dir / "metrics.json").read_text())
    assert [r["policy"] for r in rows] == SMOKE_ROWS
    for r in rows:
        assert METRIC_FIELDS <= set(r)


def test_saved_tasks_jsonl_has_every_row_and_task(smoke_run):
    """Plan step 5: one line per (row, task) = 4 x 10 lines, each with completion and breakdown."""
    _, _, out_dir, _ = smoke_run
    lines = [json.loads(ln) for ln in (out_dir / "tasks.jsonl").read_text().splitlines() if ln.strip()]
    assert len(lines) == len(SMOKE_ROWS) * N_TASKS
    pairs = {(ln["row"], ln["task_id"]) for ln in lines}
    assert pairs == {(r, t) for r in SMOKE_ROWS for t in TASK_IDS}
    for ln in lines:
        assert isinstance(ln["completion"], str)
        assert BREAKDOWN_FIELDS <= set(ln["breakdown"])
        # Hand-known: noop totals 0.0 and cpsat totals 1.0 on every task.
        if ln["row"] == "noop":
            assert ln["breakdown"]["total"] == 0.0
        if ln["row"] == "cpsat":
            assert ln["breakdown"]["total"] == 1.0


# ================================================================ 6. smoke checks
def _result(name: str, per_task: list[tuple[float, float | None]]) -> EvalResult:
    """Hand-built EvalResult: per_task is a list of (total, improvement)."""
    bds = {}
    for i, (total, imp) in enumerate(per_task):
        bds[f"t{i}"] = RewardBreakdown(
            total=total, parsed=True, n_violations=0 if imp is not None else 1,
            score_after=0.0, improvement=imp, is_noop=(imp == 0.0),
        )
    valid = [x for x in per_task if x[1] is not None]
    metrics = Metrics(
        policy=name, n=len(per_task), parse_rate=1.0, valid_rate=len(valid) / len(per_task),
        mean_improvement=sum(x[1] for x in valid) / len(per_task),
        pct_optimal=sum(1 for x in valid if x[1] >= 1.0) / len(per_task),
        noop_rate=sum(1 for x in valid if x[1] == 0.0) / len(per_task),
        mean_moved=None, mean_agents_affected=None,
    )
    return EvalResult(metrics=metrics, breakdowns=bds, completions={k: "END" for k in bds})


def _good_results() -> dict[str, EvalResult]:
    return {
        "noop": _result("noop", [(0.0, 0.0), (0.0, 0.0)]),
        "random": _result("random", [(-0.5, None), (0.3, 0.3)]),
        "hillclimb": _result("hillclimb", [(1.0, 1.0), (0.5, 0.5)]),
        "cpsat": _result("cpsat", [(1.0, 1.0), (1.0, 1.0)]),
    }


def _all_pass(checks) -> bool:
    return all(passed for _, passed in checks)


def test_check_smoke_passes_on_correct_results():
    """Hand-built results satisfying all four invariants (noop 0, hillclimb in [0,1], cpsat 1, nothing > 1) must pass."""
    checks = check_smoke(_good_results())
    assert checks, "expected at least one check"
    assert all(isinstance(desc, str) for desc, _ in checks)
    assert _all_pass(checks)


@pytest.mark.parametrize(
    "row, per_task",
    [
        ("cpsat", [(1.0, 1.0), (0.9, 0.9)]),        # cpsat total must be exactly 1.0
        ("noop", [(0.0, 0.0), (0.5, 0.5)]),         # noop total must be exactly 0.0
        ("hillclimb", [(1.0, 1.0), (0.0, -0.1)]),   # hillclimb improvement below 0
        ("hillclimb", [(1.0, 1.0), (1.0, 1.2)]),    # hillclimb improvement above 1
        ("random", [(1.1, 0.3), (0.3, 0.3)]),       # any total above 1.0
        ("random", [(1.0, 1.3), (0.3, 0.3)]),       # any improvement above 1.0
    ],
    ids=["cpsat-0.9", "noop-0.5", "hillclimb-neg", "hillclimb-1.2", "total-above-1", "improvement-above-1"],
)
def test_check_smoke_fails_on_broken_results(row, per_task):
    """Each case breaks exactly one smoke invariant listed in plan step 6, so at least one check must fail."""
    results = _good_results()
    results[row] = _result(row, per_task)
    assert not _all_pass(check_smoke(results))


def test_main_returns_one_when_cpsat_row_is_really_noop(tmp_path, capsys):
    """A row named cpsat running the noop policy totals 0.0, not 1.0, so the cpsat check fails: exit 1 and FAIL."""
    cfg = _config(tmp_path, [{"name": "cpsat", "policy": {"name": "noop"}}], checks="smoke")
    code = main([str(_write(cfg, tmp_path / "bad.yaml"))])
    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL" in out


# ================================================================ 7. rows
def test_custom_rows_give_exactly_those_rows_labeled_by_name(tmp_path, capsys):
    """Rows come only from `rows:` and are labeled by their `name`, so metrics.json has exactly zzz then aaa."""
    rows = [
        {"name": "zzz", "policy": {"name": "noop"}},
        {"name": "aaa", "policy": {"name": "noop"}},
    ]
    cfg = _config(tmp_path, rows)
    assert main([str(_write(cfg, tmp_path / "rows.yaml"))]) == 0
    out = capsys.readouterr().out
    saved = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert [r["policy"] for r in saved] == ["zzz", "aaa"]
    for r in saved:  # both are the noop policy: hand-known improvement 0, no-op rate 1
        assert r["mean_improvement"] == 0.0
        assert r["noop_rate"] == 1.0
    pos = _row_positions(out, ["zzz", "aaa"])
    assert pos == sorted(pos)


def test_duplicate_row_names_raise_value_error(tmp_path):
    """Plan step 1: row names must be unique, else ValueError."""
    rows = [
        {"name": "same", "policy": {"name": "noop"}},
        {"name": "same", "policy": {"name": "random", "seed": 0}},
    ]
    cfg = _config(tmp_path, rows)
    with pytest.raises(ValueError):
        main([str(_write(cfg, tmp_path / "dup.yaml"))])


def test_eval_split_picks_the_split(tmp_path):
    """With eval_split = mini (a file of the first 3 fixture records), every row is evaluated on exactly those 3 tasks."""
    mini = tmp_path / "mini.jsonl"
    mini_lines = FIXTURE_FILE.read_text().splitlines()[:3]
    mini.write_text("\n".join(mini_lines) + "\n")
    mini_ids = [json.loads(ln)["id"] for ln in mini_lines]
    splits = {"smoke": {"path": str(FIXTURE_FILE)}, "mini": {"path": str(mini)}}
    cfg = _config(tmp_path, [{"name": "noop", "policy": {"name": "noop"}}],
                  source=_source_spec(tmp_path, splits), eval_split="mini")
    assert main([str(_write(cfg, tmp_path / "mini.yaml"))]) == 0
    saved = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert saved[0]["n"] == 3
    lines = [json.loads(ln) for ln in (tmp_path / "out" / "tasks.jsonl").read_text().splitlines() if ln.strip()]
    assert sorted(ln["task_id"] for ln in lines) == sorted(mini_ids)


# ================================================================ 8. trainers per row
class CountingPolicy(Policy):
    """Always answers "END" (the no-op); records every instance created."""
    name = "counting"
    created: list = []

    def __init__(self):
        CountingPolicy.created.append(self)

    def generate(self, prompts, n=1, questions=None):
        return [["END"] * n for _ in prompts]


class WrappedPolicy(Policy):
    """What a recording trainer returns: a new object delegating to the policy it was given."""
    name = "wrapped"

    def __init__(self, inner):
        self.inner = inner

    def generate(self, prompts, n=1, questions=None):
        return self.inner.generate(prompts, n=n, questions=questions)


class RecordingTrainer(Trainer):
    """Logs (tag, policy received, policy returned) and returns a fresh wrapper."""
    log: list = []

    def __init__(self, tag=None):
        self.tag = tag

    def train(self, policy, source, reward, cfg):
        out = WrappedPolicy(policy)
        RecordingTrainer.log.append((self.tag, policy, out))
        return out


class RecordingNone(Trainer):
    """Stands in for `none` to prove an omitted trainer means `none`."""
    log: list = []

    def __init__(self, **kwargs):
        pass

    def train(self, policy, source, reward, cfg):
        RecordingNone.log.append(policy)
        return policy


@pytest.fixture
def recorders(monkeypatch):
    CountingPolicy.created = []
    RecordingTrainer.log = []
    RecordingNone.log = []
    monkeypatch.setitem(REGISTRY["policy"], "counting", CountingPolicy)
    monkeypatch.setitem(REGISTRY["trainer"], "record", RecordingTrainer)
    monkeypatch.setitem(REGISTRY["trainer"], "none", RecordingNone)


def test_omitted_trainer_means_none(tmp_path, recorders):
    """Plan: an omitted trainer defaults to [none], so `none` is called exactly once, on that row's fresh policy."""
    cfg = _config(tmp_path, [{"name": "plain", "policy": {"name": "counting"}}])
    assert main([str(_write(cfg, tmp_path / "t.yaml"))]) == 0
    assert len(CountingPolicy.created) == 1
    assert RecordingNone.log == [CountingPolicy.created[0]]
    assert RecordingTrainer.log == []


def test_trainer_list_runs_in_order_chaining_policies(tmp_path, recorders):
    """Plan: a list runs in order, so `second` must receive exactly the object `first` returned."""
    rows = [{"name": "chain", "policy": {"name": "counting"},
             "trainer": [{"name": "record", "tag": "first"}, {"name": "record", "tag": "second"}]}]
    cfg = _config(tmp_path, rows)
    assert main([str(_write(cfg, tmp_path / "t.yaml"))]) == 0
    assert [tag for tag, _, _ in RecordingTrainer.log] == ["first", "second"]
    (_, in1, out1), (_, in2, _) = RecordingTrainer.log
    assert in1 is CountingPolicy.created[0]
    assert in2 is out1


def test_trainer_single_spec_dict_or_bare_string(tmp_path, recorders):
    """Plan: a row's trainer may be one spec, either `{name: record}` or just `record`; each runs once."""
    rows = [
        {"name": "as-dict", "policy": {"name": "counting"}, "trainer": {"name": "record", "tag": "d"}},
        {"name": "as-string", "policy": {"name": "counting"}, "trainer": "record"},
    ]
    cfg = _config(tmp_path, rows)
    assert main([str(_write(cfg, tmp_path / "t.yaml"))]) == 0
    assert [tag for tag, _, _ in RecordingTrainer.log] == ["d", None]
    saved = json.loads((tmp_path / "out" / "metrics.json").read_text())
    assert [r["policy"] for r in saved] == ["as-dict", "as-string"]


def test_rows_with_same_policy_spec_get_fresh_policies(tmp_path, recorders):
    """Plan: every row builds a fresh policy from its own spec, so row 2's trainer gets a new object, not row 1's result."""
    rows = [
        {"name": "r1", "policy": {"name": "counting"}, "trainer": [{"name": "record", "tag": "r1"}]},
        {"name": "r2", "policy": {"name": "counting"}, "trainer": [{"name": "record", "tag": "r2"}]},
    ]
    cfg = _config(tmp_path, rows)
    assert main([str(_write(cfg, tmp_path / "t.yaml"))]) == 0
    assert len(CountingPolicy.created) == 2
    p1, p2 = CountingPolicy.created
    assert p1 is not p2
    (_, in1, out1), (_, in2, _) = RecordingTrainer.log
    assert in1 is p1
    assert in2 is p2
    assert in2 is not out1


# ================================================================ 9. fast
def test_smoke_run_under_60_seconds(smoke_run):
    """DESIGN's config tiers table: smoke runs on CPU in < 1 min."""
    _, _, _, elapsed = smoke_run
    assert elapsed < 60.0
