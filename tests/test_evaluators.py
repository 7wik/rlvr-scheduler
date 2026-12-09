"""Tests for step 5, `BasicEvaluator` (spec: docs/plans/step-5-evaluators.md, "Tests" 1-11 + "Owner decisions").

Written before the implementation. Every expected value comes from the reoptimizer (`validate`, `score`,
`MovedCount`, `AgentsAffected`), from the cached answer key / `hillclimb_score` in tests/fixtures/tiny_tasks.jsonl,
or from the hand-worked hand-01 numbers (tests/fixtures/README.md). The evaluator is never used to compute an
expected value.

hand-01 recap (score_before 4, score_opt 0, verified with the reoptimizer):
  "MOVE a0_b1 11:00\nMOVE a1_b1 11:00\nEND" -> score 0, improvement 1.0, moved 2, agents 2 (the only optimum)
  "MOVE a0_b1 10:00\nMOVE a1_b1 10:30\nEND" -> score 2, improvement 0.5, moved 2, agents 2
  "MOVE a0_b1 11:00\nEND"                   -> score 1, improvement 0.75, moved 1, agents 1
  "END"                                     -> score 4, moved 0, agents 0
"""
from __future__ import annotations

import copy
import dataclasses
from datetime import timedelta

import pytest
from intraday_activity_reoptimizer.objective.disruption import AgentsAffected, MovedCount
from intraday_activity_reoptimizer.scorer import score
from intraday_activity_reoptimizer.validator import validate

from conftest import load_tiny_records, record_to_task
from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.evaluators.basic import BasicEvaluator
from rlvr_scheduler.interfaces import (
    AnswerKey,
    EvalResult,
    Metrics,
    ParseError,
    Policy,
    RewardBreakdown,
    Task,
)
from rlvr_scheduler.policies.mock import NoopPolicy, RandomPolicy, SolverPolicy
from rlvr_scheduler.rewards.tiered import TieredReward

HAND_OPTIMAL = "MOVE a0_b1 11:00\nMOVE a1_b1 11:00\nEND"     # score 0 -> 1.0, moved 2, agents 2
HAND_HALF = "MOVE a0_b1 10:00\nMOVE a1_b1 10:30\nEND"        # score 2 -> 0.5, moved 2, agents 2
HAND_ONE_BREAK = "MOVE a0_b1 11:00\nEND"                     # score 1 -> 0.75, moved 1, agents 1
PARSE_ERROR_TEXT = "MOVE nope 09:00\nEND"                    # unknown_id on every fixture

GENERATED_IDS = [f"tiny-0{i}" for i in range(9)]


# ---------------------------------------------------------------- test-local policies
class ScriptedPolicy(Policy):
    """Returns fixed texts, one per prompt, in order."""

    def __init__(self, texts: list[str], name: str = "scripted"):
        self.texts = list(texts)
        self.name = name

    def generate(self, prompts, n=1, questions=None):
        assert len(prompts) == len(self.texts), "test setup: one scripted text per task"
        return [[t] for t in self.texts]


class SpyPolicy(Policy):
    """Delegates to an inner policy and records every call and every answer it returned."""

    def __init__(self, inner: Policy):
        self.inner = inner
        self.name = f"spy-{inner.name}"
        self.calls: list[dict] = []
        self.returned: list[list[list[str]]] = []

    def generate(self, prompts, n=1, questions=None):
        self.calls.append({"prompts": list(prompts), "n": n,
                           "questions": None if questions is None else list(questions)})
        out = self.inner.generate(prompts, n=n, questions=questions)
        self.returned.append(out)
        return out


class OverridePolicy(Policy):
    """Delegates to an inner policy, then replaces chosen positions with fixed texts."""

    def __init__(self, inner: Policy, overrides: dict[int, str]):
        self.inner = inner
        self.overrides = overrides
        self.name = "override"

    def generate(self, prompts, n=1, questions=None):
        out = [list(x) for x in self.inner.generate(prompts, n=n, questions=questions)]
        for i, text in self.overrides.items():
            out[i] = [text]
        return out


class BrokenPolicy(Policy):
    """Returns a wrong-shaped answer built by `make(n_prompts)`."""

    name = "broken"

    def __init__(self, make):
        self.make = make

    def generate(self, prompts, n=1, questions=None):
        return self.make(len(prompts))


# ---------------------------------------------------------------- helpers
def fresh_tasks() -> list[Task]:
    return [record_to_task(r) for r in load_tiny_records()]


def by_id(tasks: list[Task], task_id: str) -> Task:
    return next(t for t in tasks if t.id == task_id)


def make_evaluator(codec: EditCodec | None = None) -> BasicEvaluator:
    codec = codec if codec is not None else EditCodec()
    return BasicEvaluator(codec, TieredReward(codec), reference="optimum")


def hhmm(dt, question) -> str:
    tz = question.activities[0].start.tzinfo
    return dt.astimezone(tz).strftime("%H:%M")


def candidate_single_moves(codec: EditCodec, question):
    """Every decodable 'MOVE <id> <HH:MM>\\nEND' to a time different from the current start -> (text, revised)."""
    step = timedelta(minutes=question.interval_minutes)
    for a in question.activities:
        if not question.is_movable(a):
            continue
        shift = question.agents[a.agent_id].shift
        t = shift.start
        while t < shift.end:
            if t != a.start:
                text = f"MOVE {a.id} {hhmm(t, question)}\nEND"
                edits = codec.decode(text, question)
                if not isinstance(edits, ParseError):
                    yield text, codec.apply(edits, question)
            t += step


def find_invalid_move(codec: EditCodec, task: Task) -> str:
    """First decodable single move that validate() rejects (search verified: tiny-00 has one)."""
    for text, revised in candidate_single_moves(codec, task.question):
        if validate(revised):
            return text
    raise AssertionError(f"{task.id}: no invalid single move found")


def find_most_worsening_move(codec: EditCodec, task: Task) -> tuple[str, float]:
    """The valid single move with the lowest raw improvement, from validate()/score() only."""
    sb, so = task.answer.score_before, task.answer.score_opt
    best = None
    for text, revised in candidate_single_moves(codec, task.question):
        if not validate(revised):
            raw = (sb - score(revised).total) / (sb - so)
            if best is None or raw < best[1]:
                best = (text, raw)
    assert best is not None
    return best


def reoptimizer_view(codec: EditCodec, task: Task, text: str):
    """(valid, raw improvement or None, moved or None, agents or None), computed only with the reoptimizer."""
    q = task.question
    edits = codec.decode(text, q)
    if isinstance(edits, ParseError):
        return False, None, None, None
    revised = codec.apply(edits, q)
    if validate(revised):
        return False, None, None, None
    sb, so = task.answer.score_before, task.answer.score_opt
    return (True, (sb - score(revised).total) / (sb - so),
            MovedCount().evaluate(q, revised), AgentsAffected().evaluate(q, revised))


def hand_case_tasks_and_texts(codec: EditCodec) -> tuple[list[Task], list[str]]:
    """4 distinct ids: hand-01 optimum (1.0), hand-01 half (0.5), hand-01 parse error, tiny-00 invalid move."""
    tasks = fresh_tasks()
    hand = by_id(tasks, "hand-01")
    tiny0 = by_id(tasks, "tiny-00")
    out_tasks = [
        dataclasses.replace(hand, id="hand-opt"),
        dataclasses.replace(hand, id="hand-half"),
        dataclasses.replace(hand, id="hand-parse"),
        tiny0,
    ]
    texts = [HAND_OPTIMAL, HAND_HALF, PARSE_ERROR_TEXT, find_invalid_move(codec, tiny0)]
    return out_tasks, texts


# ---------------------------------------------------------------- module-scoped solver runs
@dataclasses.dataclass
class Run:
    tasks: list[Task]
    result: EvalResult


@pytest.fixture(scope="module")
def cpsat_run() -> Run:
    codec = EditCodec()
    tasks = fresh_tasks()
    return Run(tasks, make_evaluator(codec).run(SolverPolicy(codec, "cpsat"), tasks))


@pytest.fixture(scope="module")
def hillclimb_run() -> Run:
    codec = EditCodec()
    tasks = fresh_tasks()
    return Run(tasks, make_evaluator(codec).run(SolverPolicy(codec, "hillclimb"), tasks))


@pytest.fixture(scope="module")
def noop_run() -> Run:
    tasks = fresh_tasks()
    return Run(tasks, make_evaluator().run(NoopPolicy(), tasks))


# ---------------------------------------------------------------- 1. hand case
def test_hand_case_metrics():
    """Answers worth 1.0, 0.5, a parse error and a validate()-invalid move give mean (1+0.5+0+0)/4 = 0.375, parse 3/4, valid 2/4, optimal 1/4, no-op 0."""
    codec = EditCodec()
    tasks, texts = hand_case_tasks_and_texts(codec)
    # sanity from the reoptimizer: the 4th text really is invalid, the 3rd really fails to parse
    assert validate(codec.apply(codec.decode(texts[3], tasks[3].question), tasks[3].question))
    assert isinstance(codec.decode(texts[2], tasks[2].question), ParseError)

    m = make_evaluator(codec).run(ScriptedPolicy(texts), tasks).metrics
    assert m.mean_improvement == 0.375       # 1.5 / 4, exact in binary
    assert m.parse_rate == 0.75
    assert m.valid_rate == 0.5
    assert m.pct_optimal == 0.25
    assert m.noop_rate == 0.0


def test_hand_case_disruption_ignores_invalid_answers():
    """Only the two valid hand-01 answers count, and both move 2 breaks of 2 agents (MovedCount/AgentsAffected), so both means are 2.0; the invalid tiny-00 move (1 activity) is excluded."""
    codec = EditCodec()
    tasks, texts = hand_case_tasks_and_texts(codec)
    m = make_evaluator(codec).run(ScriptedPolicy(texts), tasks).metrics
    assert m.mean_moved == 2.0
    assert m.mean_agents_affected == 2.0


# ---------------------------------------------------------------- 2. smoke invariants
def test_noop_policy_every_fixture(noop_run):
    """END leaves every schedule as published (valid fixtures), so improvement (sb-sb)/(sb-so) = 0 everywhere and every answer is a no-op."""
    m = noop_run.result.metrics
    assert m.parse_rate == 1.0
    assert m.valid_rate == 1.0
    assert m.mean_improvement == 0.0
    assert m.pct_optimal == 0.0
    assert m.noop_rate == 1.0
    assert set(noop_run.result.breakdowns) == {t.id for t in noop_run.tasks}
    for tid, bd in noop_run.result.breakdowns.items():
        assert bd.total == 0.0, tid


def test_noop_policy_disruption_is_zero(noop_run):
    """MovedCount and AgentsAffected of an unchanged schedule are 0 (verified on hand-01 END), so both means are 0."""
    assert noop_run.result.metrics.mean_moved == 0
    assert noop_run.result.metrics.mean_agents_affected == 0


def test_cpsat_policy_every_fixture(cpsat_run):
    """CP-SAT reaches the cached proven optimum, so every improvement is (sb-so)/(sb-so) = 1.0 exactly."""
    m = cpsat_run.result.metrics
    assert m.parse_rate == 1.0
    assert m.valid_rate == 1.0
    assert m.mean_improvement == 1.0
    assert m.pct_optimal == 1.0
    for t in cpsat_run.tasks:
        bd = cpsat_run.result.breakdowns[t.id]
        assert bd.total == 1.0, t.id
        assert bd.score_after == t.answer.score_opt, t.id


def test_hillclimb_policy_matches_cached_scores(hillclimb_run, tiny_records):
    """Hillclimb is deterministic, so each task scores its cached hillclimb_score, improvement (sb-hc)/(sb-so), and 7 of 10 reach the optimum (README)."""
    rec = {r["id"]: r for r in tiny_records}
    expected = {}
    for t in hillclimb_run.tasks:
        sb, so = t.answer.score_before, t.answer.score_opt
        hc = rec[t.id]["hillclimb_score"]
        expected[t.id] = (sb - hc) / (sb - so)
        bd = hillclimb_run.result.breakdowns[t.id]
        assert bd.score_after == hc, t.id
        assert bd.improvement == expected[t.id], t.id
        assert 0.0 <= expected[t.id] <= 1.0, t.id
    m = hillclimb_run.result.metrics
    assert m.valid_rate == 1.0
    # average of non-representable quotients (e.g. 12/24): summation order may change the last bit
    assert m.mean_improvement == pytest.approx(sum(expected.values()) / len(expected))
    assert 0.0 <= m.mean_improvement <= 1.0
    assert m.pct_optimal == pytest.approx(0.7)   # 7/10 is not exact in binary
    assert sum(1 for v in expected.values() if v >= 1.0) == 7   # README: below optimum on tiny-02, 03, 06


# ---------------------------------------------------------------- 3. raw, not clipped
def test_mean_improvement_uses_raw_not_clipped():
    """A valid tiny-05 move found with validate()/score() has raw (sb-sa)/(sb-so) < -0.4; the mean over n=1 is that raw value while the reward clips its total to -0.4."""
    codec = EditCodec()
    task = by_id(fresh_tasks(), "tiny-05")
    text, raw = find_most_worsening_move(codec, task)
    assert raw < -0.4
    res = make_evaluator(codec).run(ScriptedPolicy([text]), [task])
    assert res.breakdowns[task.id].total == -0.4
    assert res.metrics.valid_rate == 1.0
    assert res.metrics.mean_improvement == raw
    assert res.metrics.pct_optimal == 0.0


# ---------------------------------------------------------------- 4. breakdowns
def test_breakdowns_one_per_task_and_equal_reward():
    """The evaluator must use the same reward as the trainer, so each breakdown equals reward(task, text) for the text the policy returned."""
    codec = EditCodec()
    reward = TieredReward(codec)
    tasks = fresh_tasks()
    spy = SpyPolicy(RandomPolicy(codec, seed=1, max_moves=3))
    res = BasicEvaluator(codec, reward, reference="optimum").run(spy, tasks)
    assert set(res.breakdowns) == {t.id for t in tasks}
    returned = spy.returned[0]
    for t, out in zip(tasks, returned):
        assert isinstance(res.breakdowns[t.id], RewardBreakdown)
        assert res.breakdowns[t.id] == reward(t, out[0]), t.id


# ---------------------------------------------------------------- 5. policy called once
def test_policy_called_once_with_prompts_and_questions_only():
    """The plan fixes one generate call with n=1, prompts = codec.encode(question) and the matching questions, and the policy may never see a Task or AnswerKey."""
    codec = EditCodec()
    tasks = fresh_tasks()
    spy = SpyPolicy(NoopPolicy())
    make_evaluator(codec).run(spy, tasks)
    assert len(spy.calls) == 1
    call = spy.calls[0]
    assert call["n"] == 1
    assert call["prompts"] == [codec.encode(t.question) for t in tasks]
    assert call["questions"] == [t.question for t in tasks]
    for x in call["prompts"] + call["questions"]:
        assert not isinstance(x, (Task, AnswerKey))


# ---------------------------------------------------------------- 6. same numbers as the reward
def test_phase1_improvement_matches_reward_and_reoptimizer():
    """With both references optimum, each task's improvement is (sb-score(revised))/(sb-so) from the reoptimizer (0 for failures), equals breakdown.improvement, and the mean is their average."""
    codec = EditCodec()
    tasks = fresh_tasks()
    # RandomPolicy never fails to parse, so one position is replaced with a parse error to cover all tiers
    policy = SpyPolicy(OverridePolicy(RandomPolicy(codec, seed=1, max_moves=3), {0: PARSE_ERROR_TEXT}))
    res = make_evaluator(codec).run(policy, tasks)
    texts = [o[0] for o in policy.returned[0]]
    per_task = []
    tiers = set()
    for t, text in zip(tasks, texts):
        valid, raw, _, _ = reoptimizer_view(codec, t, text)
        bd = res.breakdowns[t.id]
        if valid:
            assert bd.improvement == raw, t.id
            per_task.append(raw)
            tiers.add("valid")
        else:
            per_task.append(0.0)
            tiers.add("parse_error" if not bd.parsed else "invalid")
    assert tiers == {"valid", "invalid", "parse_error"}, "test setup must cover every tier"
    # average of non-representable quotients: summation order may change the last bit
    assert res.metrics.mean_improvement == pytest.approx(sum(per_task) / len(per_task))


# ---------------------------------------------------------------- 7. bad input
def test_empty_tasks_raises_value_error():
    """The plan requires a non-empty task list (a mean over 0 tasks is undefined)."""
    with pytest.raises(ValueError):
        make_evaluator().run(NoopPolicy(), [])


def test_duplicate_task_ids_raise_value_error():
    """Breakdowns are keyed by task id, so duplicate ids would silently overwrite and must raise ValueError."""
    hand = by_id(fresh_tasks(), "hand-01")
    with pytest.raises(ValueError):
        make_evaluator().run(NoopPolicy(), [hand, dataclasses.replace(hand)])


@pytest.mark.parametrize("make", [
    pytest.param(lambda k: [["END"]] * (k - 1), id="one_list_too_few"),
    pytest.param(lambda k: [["END"]] * (k + 1), id="one_list_too_many"),
    pytest.param(lambda k: [["END", "END"]] * k, id="two_strings_per_task"),
    pytest.param(lambda k: [[]] * k, id="zero_strings_per_task"),
    pytest.param(lambda k: [[None]] * k, id="not_a_string"),
])
def test_wrong_shape_policy_raises_runtime_error(make):
    """The plan says a policy not returning exactly one list of one string per task is a broken policy: RuntimeError."""
    tasks = fresh_tasks()
    with pytest.raises(RuntimeError):
        make_evaluator().run(BrokenPolicy(make), tasks)


@pytest.mark.parametrize("reference", ["best_known", "bound", "none", "not_a_reference"])
def test_unsupported_reference_raises_value_error(reference):
    """Owner decision 1: only reference='optimum' exists in Phase 1; anything else raises ValueError."""
    codec = EditCodec()
    with pytest.raises(ValueError):
        BasicEvaluator(codec, TieredReward(codec), reference=reference).run(NoopPolicy(), fresh_tasks())


def test_valid_answer_below_score_opt_raises_value_error_naming_task():
    """Owner decision 2: hand-01's optimal answer scores 0 (reoptimizer), below a (wrong) cached score_opt of 1, so the evaluator itself (reward uses reference="none" and never compares to score_opt) must raise ValueError naming the task id."""
    codec = EditCodec()
    hand = by_id(fresh_tasks(), "hand-01")
    bad = Task(id="hand-wrong-opt", question=hand.question,
               answer=dataclasses.replace(hand.answer, score_opt=1.0))   # score_before stays 4
    reward = TieredReward(codec, reference="none")
    # Sanity: the reward alone does not raise on this task and text, so any ValueError must come from the evaluator.
    reward(bad, HAND_OPTIMAL)
    with pytest.raises(ValueError) as exc:
        BasicEvaluator(codec, reward, reference="optimum").run(ScriptedPolicy([HAND_OPTIMAL]), [bad])
    assert "hand-wrong-opt" in str(exc.value)


# ---------------------------------------------------------------- 8. purity
def test_run_does_not_mutate_tasks():
    """Questions must never be mutated (interfaces.py), so tasks equal their deepcopies taken before run."""
    codec = EditCodec()
    tasks = fresh_tasks()
    snapshot = copy.deepcopy(tasks)
    make_evaluator(codec).run(RandomPolicy(codec, seed=1, max_moves=3), tasks)
    assert tasks == snapshot


# ---------------------------------------------------------------- 9. labels
def test_metrics_labels():
    """The Metrics docstring defines policy as the policy's name and n as the number of tasks."""
    codec = EditCodec()
    tasks, texts = hand_case_tasks_and_texts(codec)
    res = make_evaluator(codec).run(ScriptedPolicy(texts, name="my-scripted"), tasks)
    assert isinstance(res, EvalResult)
    assert isinstance(res.metrics, Metrics)
    assert res.metrics.policy == "my-scripted"
    assert res.metrics.n == 4


# ---------------------------------------------------------------- 10. disruption metrics
def test_disruption_hand_optimum():
    """hand-01's only optimum moves both breaks of both agents: MovedCount 2, AgentsAffected 2 (reoptimizer)."""
    hand = by_id(fresh_tasks(), "hand-01")
    m = make_evaluator().run(ScriptedPolicy([HAND_OPTIMAL]), [hand]).metrics
    assert m.mean_moved == 2.0
    assert m.mean_agents_affected == 2.0


def test_disruption_hand_cpsat_answer():
    """CP-SAT must return hand-01's only optimum (both breaks at 11:00), so MovedCount 2 and AgentsAffected 2."""
    codec = EditCodec()
    hand = by_id(fresh_tasks(), "hand-01")
    m = make_evaluator(codec).run(SolverPolicy(codec, "cpsat"), [hand]).metrics
    assert m.mean_moved == 2.0
    assert m.mean_agents_affected == 2.0


def test_disruption_hand_single_break():
    """Moving only a0_b1 changes 1 activity of 1 agent: MovedCount 1, AgentsAffected 1 (reoptimizer)."""
    hand = by_id(fresh_tasks(), "hand-01")
    m = make_evaluator().run(ScriptedPolicy([HAND_ONE_BREAK]), [hand]).metrics
    assert m.mean_moved == 1.0
    assert m.mean_agents_affected == 1.0


def test_disruption_mean_over_two_valid_answers():
    """Optimum (2 moved, 2 agents) and single break (1, 1) on two hand-01 copies average to 1.5 and 1.5."""
    hand = by_id(fresh_tasks(), "hand-01")
    tasks = [dataclasses.replace(hand, id="h-a"), dataclasses.replace(hand, id="h-b")]
    m = make_evaluator().run(ScriptedPolicy([HAND_OPTIMAL, HAND_ONE_BREAK]), tasks).metrics
    assert m.mean_moved == 1.5
    assert m.mean_agents_affected == 1.5


def test_disruption_none_when_no_answer_valid():
    """Owner decision 5: with no valid answer (a parse error and a validate()-invalid move) both disruption means are None."""
    codec = EditCodec()
    tasks = fresh_tasks()
    hand, tiny0 = by_id(tasks, "hand-01"), by_id(tasks, "tiny-00")
    texts = [PARSE_ERROR_TEXT, find_invalid_move(codec, tiny0)]
    m = make_evaluator(codec).run(ScriptedPolicy(texts), [hand, tiny0]).metrics
    assert m.valid_rate == 0.0
    assert m.mean_improvement == 0.0
    assert m.mean_moved is None
    assert m.mean_agents_affected is None


# ---------------------------------------------------------------- 11. completions
def test_completions_are_exactly_the_policy_texts():
    """EvalResult.completions maps each task id to the exact text the policy returned for it (owner decision 3)."""
    codec = EditCodec()
    tasks, texts = hand_case_tasks_and_texts(codec)
    res = make_evaluator(codec).run(ScriptedPolicy(texts), tasks)
    assert res.completions == {t.id: text for t, text in zip(tasks, texts)}


def test_completions_match_random_policy_output():
    """With a recording wrapper around RandomPolicy, completions equal what generate actually returned, per task id."""
    codec = EditCodec()
    tasks = fresh_tasks()
    spy = SpyPolicy(RandomPolicy(codec, seed=3, max_moves=3))
    res = make_evaluator(codec).run(spy, tasks)
    assert res.completions == {t.id: out[0] for t, out in zip(tasks, spy.returned[0])}
