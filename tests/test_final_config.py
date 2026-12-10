"""Tests for step 10, `configs/final_kaggle.yaml` (spec: docs/plans/step-10-final.md, "Final evaluation job").

Written before the config exists. The config is loaded with yaml only: no policy, source or model is built, and
data/intraday-v1/test.jsonl is never opened (its path is only compared as a string).

Expected values come from the approved plan and from the committed job configs it builds on
(configs/tiny_kaggle_sft_rl.yaml holds the SFT kept checkpoint that sft+rl's GRPO started from).
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
FINAL = ROOT / "configs" / "final_kaggle.yaml"
ROW_NAMES = ["noop", "qwen-0.5b-zeroshot", "sft-only", "rl-only", "sft+rl", "hillclimb", "cpsat"]
RL_ONLY_KEPT = "/tmp/rlvr-kept/rl-only"
SFT_RL_KEPT = "/tmp/rlvr-kept/sft+rl"
COMPARISONS = [["sft+rl", "sft-only"], ["sft-only", "qwen-0.5b-zeroshot"], ["sft+rl", "rl-only"],
               ["sft+rl", "hillclimb"]]


def _sft_adapter_job2() -> str:
    """The SFT adapter job 2's sft+rl row trained on top of (configs/tiny_kaggle_sft_rl.yaml)."""
    cfg = yaml.safe_load((ROOT / "configs" / "tiny_kaggle_sft_rl.yaml").read_text())
    (row,) = cfg["rows"]
    return row["policy"]["adapter"]


@pytest.fixture(scope="module")
def cfg() -> dict:
    return yaml.safe_load(FINAL.read_text())


@pytest.fixture(scope="module")
def rows(cfg) -> dict[str, dict]:
    return {r["name"]: r for r in cfg["rows"]}


def test_eval_split_is_test_with_final_table(cfg):
    """The plan says eval_split: test and final_table: true (run.py refuses test without final_table)."""
    assert cfg["eval_split"] == "test"
    assert cfg["final_table"] is True


def test_only_split_is_test(cfg):
    """The plan says the only split is test: {path: data/intraday-v1/test.jsonl}, so no train or val data can be touched."""
    assert cfg["source"]["splits"] == {"test": {"path": "data/intraday-v1/test.jsonl"}}


def test_row_names_in_order(cfg):
    """The plan lists the rows noop, zero-shot, sft-only, rl-only, sft+rl, hillclimb, cpsat in that order."""
    assert [r["name"] for r in cfg["rows"]] == ROW_NAMES


def test_no_trainers(cfg):
    """The plan says no trainers (evaluation only), so no row has a trainer other than none."""
    for r in cfg["rows"]:
        tr = r.get("trainer")
        if tr is None:
            continue
        specs = tr if isinstance(tr, list) else [tr]
        assert all(s.get("name") == "none" for s in specs), (r["name"], tr)


def test_policy_kinds(rows):
    """noop and the solvers keep their job-1 policies; the three LLM rows and zero-shot are qwen-0.5b, and zero-shot has no adapter."""
    assert rows["noop"]["policy"]["name"] == "noop"
    assert rows["hillclimb"]["policy"] == {"name": "solver", "solver": "hillclimb"}
    assert rows["cpsat"]["policy"] == {"name": "solver", "solver": "cpsat"}
    for name in ("qwen-0.5b-zeroshot", "sft-only", "rl-only", "sft+rl"):
        assert rows[name]["policy"]["name"] == "qwen-0.5b"
    assert rows["qwen-0.5b-zeroshot"]["policy"].get("adapter") is None


def test_greedy_decoding(rows):
    """The plan says greedy decoding, so no row turns sampling on."""
    for r in rows.values():
        assert r["policy"].get("do_sample", False) is False


def test_sft_only_adapter_is_sft_kept_checkpoint(rows):
    """sft-only is the SFT kept checkpoint, the same one job 2's sft+rl trained on top of in tiny_kaggle_sft_rl.yaml."""
    adapter = rows["sft-only"]["policy"]["adapter"]
    assert isinstance(adapter, str) and adapter
    assert adapter == _sft_adapter_job2()


def test_rl_only_adapter_is_fixed_kept_path(rows):
    """The plan says the notebook links rl-only's kept GRPO checkpoint to /tmp/rlvr-kept/rl-only, so the config never changes."""
    assert rows["rl-only"]["policy"]["adapter"] == RL_ONLY_KEPT


def test_sft_rl_adapter_is_sft_then_grpo(rows):
    """The plan says sft+rl loads [SFT kept checkpoint, sft+rl kept GRPO checkpoint] (merge the first, then the second), with the same SFT path as sft-only."""
    adapter = rows["sft+rl"]["policy"]["adapter"]
    assert isinstance(adapter, list) and len(adapter) == 2
    assert adapter == [rows["sft-only"]["policy"]["adapter"], SFT_RL_KEPT]


def test_stats_section(cfg):
    """The plan's stats section: n_resamples 1000, seed 0, and the four comparisons in the listed order."""
    stats = cfg["stats"]
    assert stats["n_resamples"] == 1000
    assert stats["seed"] == 0
    assert [list(c) for c in stats["comparisons"]] == COMPARISONS


def test_comparisons_name_existing_rows(cfg):
    """A comparison can only use rows that are evaluated, so each name must be one of the table's rows."""
    names = {r["name"] for r in cfg["rows"]}
    for a, b in cfg["stats"]["comparisons"]:
        assert a in names and b in names


def test_device_and_dtype(cfg):
    """Same as the Kaggle training jobs: device cuda (one pinned GPU) and float32 weights."""
    assert cfg["device"] == "cuda"
    assert cfg["dtype"] == "float32"


def test_reference_and_components(cfg):
    """The test instances are generated and CP-SAT labelled like train and val, so the codec, reward and eval settings match the job configs (edit/intraday, tiered, reference optimum)."""
    assert cfg["codec"] == {"name": "edit", "task": "intraday"}
    assert cfg["reward"] == {"name": "tiered", "reference": "optimum"}
    assert cfg["eval"] == {"name": "basic", "reference": "optimum"}


def test_output_dir_is_results_final(cfg):
    """The plan's outputs go to results/final/ (on Kaggle under /kaggle/working, next to step0_checks.json)."""
    assert cfg["output_dir"].rstrip("/").endswith("results/final")


def test_no_smoke_checks(cfg):
    """Smoke invariants (cpsat = 1.0 etc.) are for the smoke config only; the plan's final run omits them."""
    assert cfg.get("checks") in (None, "none")
