"""Tests for step 8, SFT warm start: the pure-Python half (spec: docs/plans/step-8-sft.md, "The training data",
"TRLSFT", "Tests" 1-5 and 11, "Owner decisions" incl. 11 check_resume_config).

Written before the implementation. These run on the Mac: they never import torch / transformers / peft / trl
(the spec promises `rlvr_scheduler.trainers.sft` imports those only inside methods). The torch tests (6-10)
live in tests/test_sft_colab.py and skip locally.

Expected values come from the reoptimizer (`validate()`, `score()`), from the cached CP-SAT answer key in
tests/fixtures/tiny_tasks.jsonl, from hand-01 (worked out by hand in tests/fixtures/README.md), or from tiny
hand cases for the selection rule.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from intraday_activity_reoptimizer.scorer import score
from intraday_activity_reoptimizer.validator import validate

from conftest import FIXTURES, load_tiny_records
from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.interfaces import Edits, Policy, Task
from rlvr_scheduler.registry import REGISTRY, build
from rlvr_scheduler.run import main
from rlvr_scheduler.trainers.sft import TRLSFT, build_sft_examples, check_resume_config, select_epoch


def fmt(p: str) -> str:
    """Stand-in for HFPolicy.format_prompt: visibly wraps the codec prompt, so a test can tell it was applied."""
    return "<<" + p + ">>"


def apply_cached_solution(task: Task):
    """The cached CP-SAT answer applied to the question by hand: each moved activity keeps its duration."""
    sol = task.answer.solution
    acts = [dataclasses.replace(a, start=sol[a.id], end=sol[a.id] + (a.end - a.start)) if a.id in sol else a
            for a in task.question.activities]
    return dataclasses.replace(task.question, activities=acts)


@pytest.fixture
def codec() -> EditCodec:
    return EditCodec()


# ---------------------------------------------------------------- 1. targets reproduce the optimum
def test_targets_reproduce_optimum(tiny_tasks, codec):
    """CP-SAT's cached answer is optimal, so decoding+applying each completion must give validate()==[] and score().total == the cached score_opt."""
    examples = build_sft_examples(tiny_tasks, codec, fmt)
    assert len(examples) == len(tiny_tasks)
    for task, ex in zip(tiny_tasks, examples):
        edits = codec.decode(ex["completion"], task.question)
        assert isinstance(edits, Edits), f"{task.id}: completion rejected: {edits}"
        revised = codec.apply(edits, task.question)
        assert validate(revised) == [], task.id
        assert score(revised).total == pytest.approx(task.answer.score_opt), task.id


def test_targets_equal_render_of_diff(tiny_tasks, codec):
    """Spec: completion = codec.render(codec.diff(question, revised)) with revised = the cached solution applied, so the strings are equal."""
    examples = build_sft_examples(tiny_tasks, codec, fmt)
    assert len(examples) == len(tiny_tasks)
    for task, ex in zip(tiny_tasks, examples):
        expected = codec.render(codec.diff(task.question, apply_cached_solution(task)))
        assert ex["completion"] == expected, task.id


def test_hand01_target_literal(tiny_tasks, codec):
    """Worked by hand (fixtures README): hand-01's only zero-cost answer moves both breaks to 11:00, rendered sorted by id then END."""
    hand = [t for t in tiny_tasks if t.id == "hand-01"]
    (ex,) = build_sft_examples(hand, codec, fmt)
    assert ex["completion"] == "MOVE a0_b1 11:00\nMOVE a1_b1 11:00\nEND"


def test_completion_has_no_end_of_turn_token(tiny_tasks, codec):
    """Spec: the completion string is render() output (edit lines then END); the trainer appends the eos, not build_sft_examples."""
    examples = build_sft_examples(tiny_tasks, codec, fmt)
    assert len(examples) == len(tiny_tasks)
    for ex in examples:
        assert ex["completion"].endswith("END")
        for tok in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
            assert tok not in ex["completion"]


# ---------------------------------------------------------------- 2. prompts are the evaluation prompts
def test_prompts_are_format_prompt_of_encode(tiny_tasks, codec):
    """Spec: prompt = format_prompt(codec.encode(question)), so with the stand-in each prompt equals "<<" + encode(q) + ">>"."""
    examples = build_sft_examples(tiny_tasks, codec, fmt)
    assert len(examples) == len(tiny_tasks)
    for task, ex in zip(tiny_tasks, examples):
        assert isinstance(ex["prompt"], str) and isinstance(ex["completion"], str)
        assert ex["prompt"] == fmt(codec.encode(task.question)), task.id


# ---------------------------------------------------------------- 3. deterministic, one per task, task order
def test_examples_deterministic(tiny_tasks, codec):
    """render sorts lines and encode is a pure function, so building twice from the same tasks gives identical lists."""
    a = build_sft_examples(tiny_tasks, codec, fmt)
    b = build_sft_examples(tiny_tasks, codec, fmt)
    assert len(a) == len(tiny_tasks)
    assert a == b


def test_examples_follow_task_order(tiny_tasks, codec):
    """Spec: one example per task in task order, so reversing the tasks reverses the examples exactly."""
    fwd = build_sft_examples(tiny_tasks, codec, fmt)
    rev = build_sft_examples(list(reversed(tiny_tasks)), codec, fmt)
    assert len(fwd) == len(tiny_tasks)
    assert rev == list(reversed(fwd))


def test_examples_do_not_mutate_questions(codec):
    """Contract: questions are never mutated, so each question equals a freshly loaded copy after building examples."""
    from conftest import record_to_task
    tasks = [record_to_task(r) for r in load_tiny_records()]
    fresh = [record_to_task(r) for r in load_tiny_records()]
    build_sft_examples(tasks, codec, fmt)
    assert [t.question for t in tasks] == [t.question for t in fresh]


# ---------------------------------------------------------------- 4. test-split guard
@pytest.mark.parametrize("kwargs", [{"train_split": "test"}, {"val_split": "test"}])
def test_trlsft_refuses_test_split(codec, kwargs):
    """Owner decision 5: trainers refuse "test" as a train or val split, in the constructor, with ValueError."""
    with pytest.raises(ValueError):
        TRLSFT(codec, **kwargs)


def test_trlsft_defaults_construct(codec):
    """Spec signature: TRLSFT(codec) with the default splits train/val is allowed (and needs no torch to construct)."""
    TRLSFT(codec)


def _write_subset(path: Path, ids: tuple[str, ...]) -> Path:
    recs = [r for r in load_tiny_records() if r["id"] in ids]
    assert len(recs) == len(ids)
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path


def _write_cfg(tmp_path: Path, cfg: dict[str, Any]) -> str:
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return str(p)


def _test_split_cfg(tmp_path: Path) -> dict[str, Any]:
    data = _write_subset(tmp_path / "test.jsonl", ("hand-01", "tiny-00"))
    return {
        "device": "cpu", "dtype": "float32",
        "output_dir": str(tmp_path / "out"),
        "source": {"name": "intraday", "cache_dir": str(tmp_path / "cache"),
                   "splits": {"test": {"path": str(data)}}},
        "eval_split": "test",
        "codec": {"name": "edit", "task": "intraday"},
        "reward": {"name": "tiered", "reference": "optimum"},
        "eval": {"name": "basic", "reference": "optimum"},
        "rows": [{"name": "noop", "policy": {"name": "noop"}}],
    }


def test_run_refuses_test_split_without_final_table(tmp_path):
    """Owner decision 5: run.py refuses eval_split "test" unless the config says final_table: true, with ValueError."""
    path = _write_cfg(tmp_path, _test_split_cfg(tmp_path))
    with pytest.raises(ValueError):
        main([path])


def test_run_allows_test_split_with_final_table(tmp_path):
    """Owner decision 5: with final_table: true the same config is allowed; main returns 0 (no smoke checks configured)."""
    cfg = _test_split_cfg(tmp_path)
    cfg["final_table"] = True
    assert main([_write_cfg(tmp_path, cfg)]) == 0


# ---------------------------------------------------------------- 5. registry and device pass-through
def test_registry_sft_is_trlsft():
    """Spec: the registry maps trainer "sft" to TRLSFT."""
    assert REGISTRY["trainer"]["sft"] is TRLSFT


def test_build_sft_with_codec(codec):
    """build() offers shared deps by constructor name, and TRLSFT's constructor takes codec, so build gives a TRLSFT."""
    t = build("trainer", {"name": "sft", "epochs": 1}, codec=codec)
    assert isinstance(t, TRLSFT)


class _Recorder(Policy):
    """Test-local policy that records the device/dtype it was built with, keyed by a per-row tag. Answers no-op."""
    seen: dict[str, tuple[Any, Any]] = {}

    def __init__(self, tag: str, device: str = "default-device", dtype: str = "default-dtype",
                 name: str = "recorder"):
        self.name = name
        _Recorder.seen[tag] = (device, dtype)

    def generate(self, prompts, n=1, questions=None):
        return [["END"] * n for _ in prompts]


def test_device_dtype_pass_through(tmp_path, monkeypatch):
    """Owner decision 7: top-level device/dtype reach a policy that takes them, a row's own value wins for that key, and policies without them (noop) still build."""
    monkeypatch.setitem(REGISTRY["policy"], "recorder", _Recorder)
    monkeypatch.setattr(_Recorder, "seen", {})
    data = _write_subset(tmp_path / "eval.jsonl", ("hand-01", "tiny-00"))
    cfg = {
        "device": "cpu", "dtype": "float16",
        "output_dir": str(tmp_path / "out"),
        "source": {"name": "intraday", "cache_dir": str(tmp_path / "cache"),
                   "splits": {"dev": {"path": str(data)}}},
        "eval_split": "dev",
        "codec": {"name": "edit", "task": "intraday"},
        "reward": {"name": "tiered", "reference": "optimum"},
        "eval": {"name": "basic", "reference": "optimum"},
        "rows": [
            {"name": "noop", "policy": {"name": "noop"}},
            {"name": "inherits", "policy": {"name": "recorder", "tag": "inherits"}},
            {"name": "overrides", "policy": {"name": "recorder", "tag": "overrides", "device": "meta"}},
        ],
    }
    assert main([_write_cfg(tmp_path, cfg)]) == 0
    assert _Recorder.seen["inherits"] == ("cpu", "float16")
    assert _Recorder.seen["overrides"] == ("meta", "float16")


# ---------------------------------------------------------------- 11. selection rule
def _epochs(rewards: list[float], improvements: list[float]) -> list[dict]:
    return [{"mean_reward": r, "mean_improvement": i, "parse_rate": 0.0, "valid_rate": 0.0, "noop_rate": 0.0}
            for r, i in zip(rewards, improvements)]


@pytest.mark.parametrize("rewards, improvements, expected", [
    # spec hand case: -0.5 ties for best at epochs 2 and 3; epoch 3 has the higher improvement
    ([-0.9, -0.5, -0.5], [0.0, 0.0, 0.1], 3),
    # spec hand case: full tie on reward and improvement -> the earlier epoch
    ([-0.5, -0.5], [0.0, 0.0], 1),
    # spec hand case: -0.2 > -0.6, so epoch 1 wins on reward alone
    ([-0.2, -0.6], [0.0, 0.0], 1),
    # reward beats improvement: epoch 2 has the higher reward even though epoch 1 improves more
    ([0.1, 0.3], [0.9, 0.0], 2),
    # best reward last
    ([-1.0, -0.5, 0.4], [0.0, 0.0, 0.0], 3),
    # a single epoch is epoch 1 (1-based)
    ([-1.0], [0.0], 1),
    # tie on reward, improvement tie-break picks the less negative improvement (epoch 2)
    ([0.0, 0.0, -0.3], [-0.2, -0.1, 0.5], 2),
    # three-way full tie -> the earliest epoch
    ([0.2, 0.2, 0.2], [0.1, 0.1, 0.1], 1),
])
def test_select_epoch(rewards, improvements, expected):
    """Owner decision 9: highest mean_reward, then higher mean_improvement, then the earlier epoch; 1-based."""
    assert select_epoch(_epochs(rewards, improvements)) == expected


# ---------------------------------------------------------------- owner decision 11: safe resume
# Hand-built config dicts. Only the rule matters here (equal, or only a larger epochs), not the trainer's key names.
_SAVED = {
    "train_path": "data/intraday-v1/train.jsonl", "train_sha256": "a" * 64,
    "lr": 2e-4, "warmup_ratio": 0.1, "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "target_modules": "all-linear", "batch_size": 4, "grad_accum": 2, "seed": 0, "max_length": 1536,
    "epochs": 1, "model": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "main",
}


def _with(**changes) -> dict:
    return {**_SAVED, **changes}


@pytest.mark.parametrize("saved, current, must_name", [
    # identical configs: nothing differs, so resuming is allowed
    (_with(), _with(), None),
    # only epochs grows 1 -> 3: the one allowed difference (train longer)
    (_with(epochs=1), _with(epochs=3), None),
    # epochs shrinks 3 -> 1: a smaller epochs counts as a difference
    (_with(epochs=3), _with(epochs=1), ["epochs"]),
    # lr changed: a hyperparameter difference must be named
    (_with(), _with(lr=1e-4), ["lr"]),
    # lr and seed changed: every differing key is named
    (_with(), _with(lr=1e-4, seed=1), ["lr", "seed"]),
    # train data changed (different hash): the sha key is named
    (_with(), _with(train_sha256="b" * 64), ["train_sha256"]),
    # lr changed while epochs grows: the larger epochs is allowed, lr still blocks the resume
    (_with(epochs=1), _with(lr=1e-4, epochs=3), ["lr"]),
])
def test_check_resume_config(saved, current, must_name):
    """Owner decision 11: resume only if the configs are equal or differ only by a larger epochs, else ValueError naming every differing key."""
    if must_name is None:
        assert check_resume_config(saved, current) is None
    else:
        with pytest.raises(ValueError) as err:
            check_resume_config(saved, current)
        for key in must_name:
            assert key in str(err.value), f"{key!r} not named in: {err.value}"
