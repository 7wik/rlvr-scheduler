"""Tests for step 9, GRPO trainer: the pure-Python half (spec: docs/plans/step-9-grpo.md, "API fixed for the
test-writer and implementer", "Tests" Local).

Written before the implementation. These run on the Mac: they never import torch / transformers / peft / trl
(the spec puts the dataset rows, reward wrapper and step metrics in pure-Python helpers). The torch tests live in
tests/test_grpo_colab.py and skip locally.

Expected values come from the reoptimizer (`validate()`, `score()`), from the cached CP-SAT answer key in
tests/fixtures/tiny_tasks.jsonl, from hand-01 (worked out by hand in tests/fixtures/README.md), from DESIGN's
reward tiers, or from tiny hand cases.
"""
from __future__ import annotations

import dataclasses
import inspect

import pytest
from intraday_activity_reoptimizer.scorer import score
from intraday_activity_reoptimizer.validator import validate

from conftest import load_tiny_records, record_to_task
from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.interfaces import AnswerKey, Edits, RewardBreakdown, Task
from rlvr_scheduler.policies.hf import HFPolicy
from rlvr_scheduler.registry import REGISTRY, build
from rlvr_scheduler.rewards.tiered import TieredReward
from rlvr_scheduler.trainers.grpo import TRLGRPO, build_grpo_rows, make_reward_fn, step_metrics
from rlvr_scheduler.trainers.sft import check_resume_config

# hand-01 answers, worked out by hand in tests/fixtures/README.md (and used the same way in tests/test_rewards.py)
HAND_OPTIMAL = "MOVE a0_b1 11:00\nMOVE a1_b1 11:00\nEND"     # score 0 -> (4-0)/(4-0) = 1.0
HAND_PARTIAL_1 = "MOVE a0_b1 11:00\nEND"                     # score 1 -> (4-1)/(4-0) = 0.75
GARBAGE = "hello world"                                      # no END line -> parse error -> -1.0
# A single move on tiny-00 that decodes but breaks the schedule (found by searching single moves with validate();
# test_invalid_answer_really_is_invalid re-checks it with validate() instead of trusting this comment).
TINY00_INVALID = "MOVE a2_b2 15:00\nEND"


def fmt(p: str) -> str:
    """Stand-in for HFPolicy.format_prompt: visibly wraps the codec prompt, so a test can tell it was applied."""
    return "<<" + p + ">>"


def by_id(tasks: list[Task], task_id: str) -> Task:
    return next(t for t in tasks if t.id == task_id)


def solution_text(codec: EditCodec, task: Task) -> str:
    """The cached CP-SAT answer rendered by the codec: apply the cached starts (keep durations), diff, render."""
    q = task.question
    sol = task.answer.solution
    acts = [dataclasses.replace(a, start=sol[a.id], end=sol[a.id] + (a.end - a.start)) if a.id in sol else a
            for a in q.activities]
    return codec.render(codec.diff(q, dataclasses.replace(q, activities=acts)))


@pytest.fixture
def codec() -> EditCodec:
    return EditCodec()


@pytest.fixture
def reward(codec) -> TieredReward:
    return TieredReward(codec, reference="optimum")


# ================================================================ build_grpo_rows
def test_rows_one_per_task_in_order(tiny_tasks, codec):
    """Spec: one row per task in task order, so the task_id column is exactly the fixture ids in file order."""
    rows = build_grpo_rows(tiny_tasks, codec, fmt)
    assert [r["task_id"] for r in rows] == [t.id for t in tiny_tasks]


def test_rows_have_exactly_prompt_and_task_id(tiny_tasks, codec):
    """Spec: a row is {"prompt", "task_id"} and nothing else (TRL passes every extra column to the reward)."""
    rows = build_grpo_rows(tiny_tasks, codec, fmt)
    assert rows
    for r in rows:
        assert set(r) == {"prompt", "task_id"}
        assert isinstance(r["prompt"], str) and isinstance(r["task_id"], str)


def test_rows_prompt_is_format_prompt_of_encode(tiny_tasks, codec):
    """Spec: prompt = format_prompt(codec.encode(question)), the same text as SFT and eval, so with the stand-in it is "<<" + encode(q) + ">>"."""
    rows = build_grpo_rows(tiny_tasks, codec, fmt)
    assert len(rows) == len(tiny_tasks)
    for task, r in zip(tiny_tasks, rows):
        assert r["prompt"] == fmt(codec.encode(task.question)), task.id


def test_rows_ignore_answer_key(tiny_tasks, codec):
    """The answer key never enters the prompt, so replacing every task's answer key with a different one gives identical rows."""
    fake = AnswerKey(score_before=123456.25, score_opt=-98765.5, solution={})
    swapped = [Task(id=t.id, question=t.question, answer=fake) for t in tiny_tasks]
    assert build_grpo_rows(swapped, codec, fmt) == build_grpo_rows(tiny_tasks, codec, fmt)


def test_rows_do_not_contain_cpsat_answer(tiny_tasks, codec):
    """No answer-key data in the prompt: none of the cached CP-SAT answer's MOVE lines appears in any prompt."""
    rows = build_grpo_rows(tiny_tasks, codec, fmt)
    for task, r in zip(tiny_tasks, rows):
        lines = [ln for ln in solution_text(codec, task).splitlines() if ln.startswith("MOVE")]
        assert lines, task.id                                  # every fixture's optimum moves something
        for ln in lines:
            assert ln not in r["prompt"], f"{task.id}: answer line {ln!r} leaked into the prompt"


def test_rows_train_tasks_one_keeps_first(tiny_tasks, codec):
    """Spec: train_tasks=k keeps the first k tasks, so k=1 gives only the first fixture's row (tiny-00)."""
    rows = build_grpo_rows(tiny_tasks, codec, fmt, train_tasks=1)
    assert rows == [{"prompt": fmt(codec.encode(tiny_tasks[0].question)), "task_id": tiny_tasks[0].id}]
    assert rows[0]["task_id"] == "tiny-00"


def test_rows_train_tasks_three_keeps_first_three(tiny_tasks, codec):
    """Spec: train_tasks=k keeps the first k, so k=3 equals the full list's first three rows."""
    full = build_grpo_rows(tiny_tasks, codec, fmt)
    assert build_grpo_rows(tiny_tasks, codec, fmt, train_tasks=3) == full[:3]


def test_rows_train_tasks_none_keeps_all(tiny_tasks, codec):
    """Spec: train_tasks=None (the default) keeps every task."""
    rows = build_grpo_rows(tiny_tasks, codec, fmt, train_tasks=None)
    assert len(rows) == len(tiny_tasks) == 10


def test_rows_do_not_mutate_questions(codec):
    """Contract: questions are never mutated, so each question equals a freshly loaded copy after building rows."""
    tasks = [record_to_task(r) for r in load_tiny_records()]
    fresh = [record_to_task(r) for r in load_tiny_records()]
    build_grpo_rows(tasks, codec, fmt)
    assert [t.question for t in tasks] == [t.question for t in fresh]


# ================================================================ make_reward_fn
def call(fn, task_ids, completions):
    """Call the reward fn the way TRL does: keyword arguments, the prompt column, plus extra kwargs it must ignore."""
    return fn(prompts=["<prompt>"] * len(completions), completions=list(completions), task_id=list(task_ids),
              completion_ids=[[1, 2, 3]] * len(completions), trainer_state=None)


def test_invalid_answer_really_is_invalid(tiny_tasks, codec):
    """Sanity from the reoptimizer: TINY00_INVALID decodes, and validate() reports violations on the applied schedule."""
    task = by_id(tiny_tasks, "tiny-00")
    edits = codec.decode(TINY00_INVALID, task.question)
    assert isinstance(edits, Edits)
    assert validate(codec.apply(edits, task.question)) != []


def test_reward_fn_cpsat_answer_is_one(tiny_tasks, codec, reward):
    """The cached CP-SAT answer reaches score_opt (checked with validate/score here), so (sb-so)/(sb-so) = 1.0 on every fixture."""
    fn = make_reward_fn(reward, tiny_tasks)
    texts = [solution_text(codec, t) for t in tiny_tasks]
    for t, text in zip(tiny_tasks, texts):
        revised = codec.apply(codec.decode(text, t.question), t.question)
        assert validate(revised) == [] and score(revised).total == t.answer.score_opt, t.id
    assert call(fn, [t.id for t in tiny_tasks], texts) == [1.0] * len(tiny_tasks)


def test_reward_fn_end_is_zero(tiny_tasks, reward):
    """"END" changes nothing, so the improvement is (sb-sb)/(sb-so) = 0.0 on every fixture."""
    fn = make_reward_fn(reward, tiny_tasks)
    assert call(fn, [t.id for t in tiny_tasks], ["END"] * len(tiny_tasks)) == [0.0] * len(tiny_tasks)


def test_reward_fn_garbage_is_minus_one(tiny_tasks, reward):
    """Text with no END line is a parse error, which DESIGN's tiers score -1.0 on every fixture."""
    fn = make_reward_fn(reward, tiny_tasks)
    assert call(fn, [t.id for t in tiny_tasks], [GARBAGE] * len(tiny_tasks)) == [-1.0] * len(tiny_tasks)


def test_reward_fn_invalid_is_minus_half(tiny_tasks, reward):
    """TINY00_INVALID parses but validate() rejects the result (see the sanity test), so DESIGN's tier is -0.5."""
    fn = make_reward_fn(reward, tiny_tasks)
    assert call(fn, ["tiny-00"], [TINY00_INVALID]) == [-0.5]


def test_reward_fn_mixed_ids_map_to_their_tasks(tiny_tasks, reward):
    """Each completion is graded against its own row's task: hand-01 optimum 1.0, tiny-00 END 0.0, hand-01 one break at 11:00 0.75 (hand-worked), tiny-00 invalid -0.5."""
    fn = make_reward_fn(reward, tiny_tasks)
    out = call(fn, ["hand-01", "tiny-00", "hand-01", "tiny-00"],
               [HAND_OPTIMAL, "END", HAND_PARTIAL_1, TINY00_INVALID])
    assert out == [1.0, 0.0, 0.75, -0.5]


def test_reward_fn_equals_reward_total(tiny_tasks, codec, reward):
    """Spec: the wrapper returns exactly reward(task, completion).total, for a mix of tiers over several tasks."""
    fn = make_reward_fn(reward, tiny_tasks)
    ids, texts = [], []
    for t in tiny_tasks:
        for text in (solution_text(codec, t), "END", GARBAGE):
            ids.append(t.id)
            texts.append(text)
    ids.append("tiny-00")
    texts.append(TINY00_INVALID)
    out = call(fn, ids, texts)
    tasks = {t.id: t for t in tiny_tasks}
    assert out == [reward(tasks[i], s).total for i, s in zip(ids, texts)]
    assert all(isinstance(v, float) for v in out)


def test_reward_fn_positional_call(tiny_tasks, reward):
    """Spec signature fn(prompts, completions, task_id, **kwargs): a positional call gives the same values (END 0.0, garbage -1.0)."""
    fn = make_reward_fn(reward, tiny_tasks)
    assert fn(["p", "p"], ["END", GARBAGE], ["hand-01", "hand-01"]) == [0.0, -1.0]


def test_reward_fn_ignores_unknown_kwargs(tiny_tasks, reward):
    """TRL may pass more keyword arguments than today's (e.g. log_extra, log_metric); the wrapper must accept and ignore them."""
    fn = make_reward_fn(reward, tiny_tasks)
    out = fn(prompts=["p"], completions=["END"], task_id=["hand-01"], completion_ids=[[7]],
             trainer_state={"global_step": 3}, log_extra=lambda *a, **k: None, log_metric=lambda *a, **k: None,
             some_future_column=["x"])
    assert out == [0.0]


def test_reward_fn_last_breakdowns(tiny_tasks, reward):
    """Spec: fn.last_breakdowns holds the breakdowns of the last call, in order, each equal to reward(task, text)."""
    fn = make_reward_fn(reward, tiny_tasks)
    tasks = {t.id: t for t in tiny_tasks}
    call(fn, ["hand-01"], [HAND_OPTIMAL])
    ids = ["tiny-00", "hand-01", "tiny-00"]
    texts = [TINY00_INVALID, GARBAGE, "END"]
    call(fn, ids, texts)
    expected = [reward(tasks[i], s) for i, s in zip(ids, texts)]
    assert list(fn.last_breakdowns) == expected
    assert [b.total for b in fn.last_breakdowns] == [-0.5, -1.0, 0.0]
    assert all(isinstance(b, RewardBreakdown) for b in fn.last_breakdowns)


def test_reward_fn_unknown_task_id_raises(tiny_tasks, reward):
    """Spec: a task id the wrapper was not built with raises KeyError (it must never guess a task)."""
    fn = make_reward_fn(reward, tiny_tasks)
    with pytest.raises(KeyError):
        call(fn, ["no-such-task"], ["END"])


def test_reward_fn_only_knows_its_tasks(tiny_tasks, reward):
    """A wrapper built over a subset knows only that subset: hand-01 works (END 0.0), tiny-00 raises KeyError."""
    fn = make_reward_fn(reward, [by_id(tiny_tasks, "hand-01")])
    assert call(fn, ["hand-01"], ["END"]) == [0.0]
    with pytest.raises(KeyError):
        call(fn, ["tiny-00"], ["END"])


# ================================================================ step_metrics
# Hand-built breakdowns (field meanings from interfaces.RewardBreakdown).
BAD = RewardBreakdown(total=-1.0, parsed=False, error="missing_end")
INVALID = RewardBreakdown(total=-0.5, parsed=True, n_violations=2, score_after=99.0)
NOOP = RewardBreakdown(total=0.0, parsed=True, n_violations=0, score_after=4.0, improvement=0.0, is_noop=True)
HALF = RewardBreakdown(total=0.5, parsed=True, n_violations=0, score_after=2.0, improvement=0.5)
OPT = RewardBreakdown(total=1.0, parsed=True, n_violations=0, score_after=0.0, improvement=1.0)
STEP_KEYS = {"reward", "parse_rate", "valid_rate", "noop_rate", "zero_adv_share"}


def check(m: dict, **expected: float) -> None:
    assert STEP_KEYS <= set(m), sorted(m)
    for k, v in expected.items():
        assert m[k] == pytest.approx(v), (k, m[k], v)


def test_step_metrics_spec_example_group2():
    """Hand case: groups [-1,-1] and [0.5,1.0]; mean -0.125, 2/4 parse, 2/4 valid, 0 no-op, 1 of 2 groups all-equal -> 0.5."""
    m = step_metrics([BAD, BAD, HALF, OPT], group_size=2)
    check(m, reward=-0.125, parse_rate=0.5, valid_rate=0.5, noop_rate=0.0, zero_adv_share=0.5)


def test_step_metrics_group4():
    """Hand case, G=4: [-1,-1,-1,-1] is all-equal, [0,0.5,-0.5,1] is not -> 0.5; mean -3/8; parse 4/8; valid 3/8 (noop, half, opt); no-op 1/8."""
    m = step_metrics([BAD, BAD, BAD, BAD, NOOP, HALF, INVALID, OPT], group_size=4)
    check(m, reward=-0.375, parse_rate=0.5, valid_rate=0.375, noop_rate=0.125, zero_adv_share=0.5)


def test_step_metrics_groups_are_consecutive_runs():
    """Spec: consecutive runs of group_size form a group, so [-1,0.5],[-1,0.5] has no all-equal group (0.0), though sorting the totals would make two."""
    m = step_metrics([BAD, HALF, BAD, HALF], group_size=2)
    check(m, reward=-0.25, parse_rate=0.5, valid_rate=0.5, noop_rate=0.0, zero_adv_share=0.0)


def test_step_metrics_same_list_different_group_size():
    """Hand case: [-1,-1,0.5,0.5] is two all-equal groups with G=2 (1.0) but one mixed group with G=4 (0.0)."""
    xs = [BAD, BAD, HALF, HALF]
    check(step_metrics(xs, group_size=2), zero_adv_share=1.0, reward=-0.25)
    check(step_metrics(xs, group_size=4), zero_adv_share=0.0, reward=-0.25)


def test_step_metrics_all_noop():
    """Hand case: four no-ops (G=2) -> mean 0.0, everything parses and is valid, no-op rate 1.0, both groups all-equal."""
    m = step_metrics([NOOP] * 4, group_size=2)
    check(m, reward=0.0, parse_rate=1.0, valid_rate=1.0, noop_rate=1.0, zero_adv_share=1.0)


def test_step_metrics_invalid_is_parsed_not_valid():
    """valid = parsed AND no violations (interfaces.Metrics), so [invalid, opt] has parse 1.0 but valid 0.5; mean 0.25."""
    m = step_metrics([INVALID, OPT], group_size=2)
    check(m, reward=0.25, parse_rate=1.0, valid_rate=0.5, noop_rate=0.0, zero_adv_share=0.0)


# ================================================================ TRLGRPO construction and registry
@pytest.mark.parametrize("kwargs", [{"train_split": "test"}, {"val_split": "test"}])
def test_trlgrpo_refuses_test_split(codec, kwargs):
    """Spec: "test" as train or val split raises ValueError in the constructor (test is never trained or tuned on)."""
    with pytest.raises(ValueError):
        TRLGRPO(codec, **kwargs)


def test_trlgrpo_defaults_construct(codec):
    """Spec signature: TRLGRPO(codec) with default splits train/val is allowed and needs no torch to construct."""
    TRLGRPO(codec)


def test_registry_grpo_is_trlgrpo():
    """Spec: the registry maps trainer "grpo" to TRLGRPO."""
    assert REGISTRY["trainer"]["grpo"] is TRLGRPO


def test_build_grpo_with_codec(codec):
    """build() passes the shared codec by constructor name, and DESIGN's config shape {name: grpo, group_size: 4} gives a TRLGRPO."""
    t = build("trainer", {"name": "grpo", "group_size": 4, "kl_beta": 0.04}, codec=codec)
    assert isinstance(t, TRLGRPO)


# ================================================================ check_resume_config with growable="max_steps"
_SAVED = {
    "train_path": "data/intraday-v1/train.jsonl", "train_sha256": "a" * 64,
    "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": "all-linear",
    "group_size": 4, "kl_beta": 0.04, "lr": 1e-5, "max_steps": 50, "prompts_per_step": 4,
    "temperature": 1.0, "max_completion_length": 128, "eval_every": 25, "train_tasks": None, "seed": 0,
    "model": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "main", "start_adapter": None,
}


def _with(**changes) -> dict:
    return {**_SAVED, **changes}


@pytest.mark.parametrize("saved, current, must_name", [
    # identical configs: nothing differs
    (_with(), _with(), None),
    # only max_steps grows 50 -> 200: the one allowed difference (train longer)
    (_with(max_steps=50), _with(max_steps=200), None),
    # max_steps shrinks 200 -> 50: counts as a difference
    (_with(max_steps=200), _with(max_steps=50), ["max_steps"]),
    # lr changed: named
    (_with(), _with(lr=2e-5), ["lr"]),
    # start adapter changed (rl-only folder reused for sft+rl): named
    (_with(), _with(start_adapter="ckpt/checkpoint-189"), ["start_adapter"]),
    # lr changed while max_steps grows: the growth is allowed, lr still blocks
    (_with(max_steps=50), _with(max_steps=200, lr=2e-5), ["lr"]),
    # two keys differ: both named
    (_with(), _with(kl_beta=0.02, group_size=8), ["kl_beta", "group_size"]),
])
def test_check_resume_config_max_steps(saved, current, must_name):
    """Spec: with growable="max_steps", resume only if configs are equal or differ only by a larger max_steps, else ValueError naming every differing key."""
    if must_name is None:
        assert check_resume_config(saved, current, growable="max_steps") is None
    else:
        with pytest.raises(ValueError) as err:
            check_resume_config(saved, current, growable="max_steps")
        for key in must_name:
            assert key in str(err.value), f"{key!r} not named in: {err.value}"


def test_check_resume_config_epochs_not_growable_under_max_steps():
    """Only the named growable key may grow: with growable="max_steps", a larger epochs is an ordinary difference and is named."""
    with pytest.raises(ValueError, match="epochs"):
        check_resume_config({"epochs": 1, "lr": 1e-5}, {"epochs": 3, "lr": 1e-5}, growable="max_steps")


def test_check_resume_config_default_growable_is_epochs():
    """Owner decision (step 8) unchanged: by default only epochs may grow, so a larger epochs passes and a larger max_steps is named."""
    assert check_resume_config({"epochs": 1, "lr": 1e-5}, {"epochs": 3, "lr": 1e-5}) is None
    with pytest.raises(ValueError, match="max_steps"):
        check_resume_config({"max_steps": 50, "lr": 1e-5}, {"max_steps": 200, "lr": 1e-5})


# ================================================================ HFPolicy cap
def test_hfpolicy_default_max_new_tokens_is_128():
    """Owner decision 4 (revised): the default cap is 128, because generation stops at END and the longest train target is 110 Qwen tokens, so 128 never cuts a correct answer (read from the signature, no torch needed)."""
    assert inspect.signature(HFPolicy).parameters["max_new_tokens"].default == 128


def test_trlgrpo_default_cap_matches_hfpolicy():
    """Owner decision 4 (revised): GRPO's max_completion_length default equals eval's max_new_tokens (both 128, above the longest 110-token train target), so train and eval see the same cap."""
    assert inspect.signature(TRLGRPO).parameters["max_completion_length"].default == 128
