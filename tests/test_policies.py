"""Tests for step 4, mock policies (spec: docs/plans/step-4-policies.md, "Tests" 1-11).

Written before the implementation. Expected values come only from the cached answer keys and
`hillclimb_score` in tests/fixtures/tiny_tasks.jsonl (both produced by the reoptimizer), from the
reoptimizer's `validate` / `score` / objective, or are trivially known ("END" scores 0.0).
The codec (step 2) and reward (step 3) are already gated and used here as black boxes to grade answers.

CP-SAT takes up to 10 s per fixture, so each solver policy answers all fixtures ONCE per module
(`cpsat_run`, `hillclimb_run`, with n=3) and the tests reuse those answers.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace

import pytest
from intraday_activity_reoptimizer.core.utils import TimeGrid
from intraday_activity_reoptimizer.objective import build_objective
from intraday_activity_reoptimizer.scorer import score
from intraday_activity_reoptimizer.solvers.base import Result
from intraday_activity_reoptimizer.validator import validate

from conftest import load_tiny_records, record_to_task
from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.interfaces import AnswerKey, Edits, ParseError, Task
from rlvr_scheduler.policies.mock import NoopPolicy, RandomPolicy, SolverPolicy
from rlvr_scheduler.rewards.tiered import TieredReward

N_SOLVER = 3          # completions per prompt in the shared solver runs
OBJECTIVE = build_objective("moved", "lexicographic")   # the objective behind score_opt (fixtures README)


# ---------------------------------------------------------------- helpers
def fresh_tasks() -> list[Task]:
    return [record_to_task(r) for r in load_tiny_records()]


def prompts_for(codec: EditCodec, tasks: list[Task]) -> list[str]:
    return [codec.encode(t.question) for t in tasks]


def decode_ok(codec: EditCodec, text: str, question) -> Edits:
    edits = codec.decode(text, question)
    assert not isinstance(edits, ParseError), f"{text!r} -> {edits}"
    return edits


def single_moves(question, base):
    """Every schedule one MOVE away from `base`: each movable activity (movable in the question)
    to each grid slot inside its agent's shift and not before reoptimization_time. Validity unchecked."""
    grid = TimeGrid.from_instance(question)
    movable = {a.id for a in question.activities if question.is_movable(a)}
    for act in base.activities:
        if act.id not in movable:
            continue
        agent = question.agents[act.agent_id]
        dur = act.interval.duration
        lo = max(grid.slot(agent.shift.start), grid.slot(question.reoptimization_time))
        hi = grid.slot(agent.shift.end) - grid.slots(dur)
        for s in range(lo, hi + 1):
            t = grid.time(s)
            if t == act.start:
                continue
            moved = replace(act, start=t, end=t + dur)
            yield act.id, t, replace(base, activities=[moved if a.id == act.id else a for a in base.activities])


def improving_single_moves(question, base) -> list[tuple[str, object]]:
    """Valid single moves from `base` with a strictly smaller lexicographic objective key."""
    base_key = OBJECTIVE.key(OBJECTIVE.evaluate(question, base))
    better = []
    for aid, t, cand in single_moves(question, base):
        if validate(cand):
            continue
        if OBJECTIVE.key(OBJECTIVE.evaluate(question, cand)) < base_key:
            better.append((aid, t))
    return better


@dataclass
class SolverRun:
    tasks: list[Task]
    snapshots: list          # deepcopy of each question taken before generate
    answers: list[list[str]]


def run_solver(solver: str) -> SolverRun:
    codec = EditCodec()
    tasks = fresh_tasks()
    questions = [t.question for t in tasks]
    snapshots = copy.deepcopy(questions)
    answers = SolverPolicy(codec, solver=solver).generate(prompts_for(codec, tasks), n=N_SOLVER,
                                                          questions=questions)
    return SolverRun(tasks, snapshots, answers)


# ---------------------------------------------------------------- fixtures
@pytest.fixture
def codec() -> EditCodec:
    return EditCodec()


@pytest.fixture
def reward(codec) -> TieredReward:
    return TieredReward(codec)


@pytest.fixture(scope="module")
def cpsat_run() -> SolverRun:
    return run_solver("cpsat")


@pytest.fixture(scope="module")
def hillclimb_run() -> SolverRun:
    return run_solver("hillclimb")


def make_policy(kind: str, codec: EditCodec):
    if kind == "noop":
        return NoopPolicy()
    if kind in ("cpsat", "hillclimb"):
        return SolverPolicy(codec, solver=kind)
    return RandomPolicy(codec, seed=0, max_moves=3)


# ---------------------------------------------------------------- 1. shape
@pytest.mark.parametrize("kind", ["noop", "hillclimb", "random"])
@pytest.mark.parametrize("n", [1, 3])
def test_shape_all_fixtures(codec, tiny_tasks, kind, n):
    """generate returns one list per prompt with exactly n strings, by the Policy contract in interfaces.py."""
    policy = make_policy(kind, codec)
    out = policy.generate(prompts_for(codec, tiny_tasks), n=n, questions=[t.question for t in tiny_tasks])
    assert len(out) == len(tiny_tasks)
    for per_prompt in out:
        assert len(per_prompt) == n
        assert all(isinstance(s, str) for s in per_prompt)


@pytest.mark.parametrize("n", [1, 3])
def test_shape_cpsat_hand01(codec, tiny_tasks, n):
    """Same contract for CP-SAT, on hand-01 only (the cheapest instance) to keep the solve count low."""
    task = next(t for t in tiny_tasks if t.id == "hand-01")
    out = SolverPolicy(codec, solver="cpsat").generate([codec.encode(task.question)], n=n,
                                                        questions=[task.question])
    assert len(out) == 1 and len(out[0]) == n and all(isinstance(s, str) for s in out[0])


def test_shape_cpsat_shared_run(cpsat_run):
    """The shared CP-SAT run asked for n=3 on every fixture, so it must hold 3 strings per prompt."""
    assert len(cpsat_run.answers) == len(cpsat_run.tasks)
    assert all(len(a) == N_SOLVER and all(isinstance(s, str) for s in a) for a in cpsat_run.answers)


@pytest.mark.parametrize("run_name", ["cpsat_run", "hillclimb_run"])
def test_solver_repeats_same_text(request, run_name):
    """Owner decision: solvers solve once per question and repeat that text n times, so all n are identical."""
    run = request.getfixturevalue(run_name)
    for answers in run.answers:
        assert len(set(answers)) == 1


# ---------------------------------------------------------------- 2. no-op
def test_noop_answers_end_and_grades_zero(codec, reward, tiny_tasks):
    """A no-op is "END" (move nothing), which DESIGN.md's reward table scores 0.0 with is_noop on every instance."""
    out = NoopPolicy().generate(prompts_for(codec, tiny_tasks), n=2, questions=[t.question for t in tiny_tasks])
    for task, answers in zip(tiny_tasks, out):
        for text in answers:
            assert text.strip() == "END"
            bd = reward(task, text)
            assert bd.total == 0.0
            assert bd.is_noop is True


def test_noop_works_without_questions(codec, tiny_tasks):
    """The no-op ignores questions, so questions=None must still give "END" for each prompt."""
    out = NoopPolicy().generate(prompts_for(codec, tiny_tasks), n=1, questions=None)
    assert [[s.strip() for s in a] for a in out] == [["END"]] * len(tiny_tasks)


# ---------------------------------------------------------------- 3. CP-SAT
def test_cpsat_grades_exactly_one(reward, cpsat_run):
    """CP-SAT re-solves with the lexicographic objective that produced score_opt, so every answer scores 1.0 exactly."""
    for task, answers in zip(cpsat_run.tasks, cpsat_run.answers):
        for text in answers:
            bd = reward(task, text)
            assert bd.total == 1.0, (task.id, text, bd)
            assert bd.score_after == task.answer.score_opt


# ---------------------------------------------------------------- 4. hillclimb
def test_hillclimb_grades_cached_value(reward, hillclimb_run):
    """Hillclimb is deterministic, so its answer scores the cached hillclimb_score and the reward is
    (score_before - hillclimb_score) / (score_before - score_opt) from the fixture record."""
    records = {r["id"]: r for r in load_tiny_records()}
    for task, answers in zip(hillclimb_run.tasks, hillclimb_run.answers):
        hc = records[task.id]["hillclimb_score"]
        a = task.answer
        expected = (a.score_before - hc) / (a.score_before - a.score_opt)
        assert 0.0 <= expected <= 1.0
        for text in answers:
            bd = reward(task, text)
            assert bd.score_after == hc, (task.id, text, bd)
            assert bd.total == pytest.approx(expected, abs=1e-12), (task.id, bd)


def test_hillclimb_below_one_where_readme_says(reward, hillclimb_run):
    """The README table has hillclimb > score_opt only on tiny-02, 03 and 06, so only those score below 1.0."""
    below = {t.id for t, ans in zip(hillclimb_run.tasks, hillclimb_run.answers) if reward(t, ans[0]).total < 1.0}
    assert below == {"tiny-02", "tiny-03", "tiny-06"}


def test_hillclimb_answer_is_local_optimum(codec, hillclimb_run):
    """Owner convergence check: if hillclimb stopped because nothing improves (not its time limit), no valid
    single move of a movable activity lowers the lexicographic objective key, on any machine."""
    for task, answers in zip(hillclimb_run.tasks, hillclimb_run.answers):
        q = task.question
        revised = codec.apply(decode_ok(codec, answers[0], q), q)
        assert validate(revised) == [], task.id
        assert improving_single_moves(q, revised) == [], task.id


def test_convergence_check_can_find_improvements(tiny_tasks):
    """Sanity for the check above: from the published schedule (score_before > score_opt) the same
    enumeration must find an improving move, e.g. hand-01 where any one break off 09:00 cuts 4 to 1."""
    for task in tiny_tasks:
        assert improving_single_moves(task.question, task.question), task.id


# ---------------------------------------------------------------- 5. random always parses
def test_random_always_parses(codec, tiny_tasks):
    """By spec every random completion is 1..max_moves MOVE lines plus END that the codec accepts, no id twice."""
    max_moves = 3
    out = RandomPolicy(codec, seed=0, max_moves=max_moves).generate(
        prompts_for(codec, tiny_tasks), n=8, questions=[t.question for t in tiny_tasks])
    for task, answers in zip(tiny_tasks, out):
        for text in answers:
            lines = [ln for ln in text.strip().splitlines() if ln.strip()]
            assert lines[-1].strip() == "END", text
            assert 1 <= len(lines) - 1 <= max_moves, text
            edits = decode_ok(codec, text, task.question)
            assert 1 <= len(edits.items) <= max_moves
            ids = [e.values["activity"] for e in edits.items]
            assert len(ids) == len(set(ids)), text


def test_random_hits_valid_and_invalid(codec, tiny_tasks):
    """Many single moves are invalid by validate() and many are valid (hillclimb skips the invalid ones),
    so 8 random answers per fixture over all fixtures must include both."""
    out = RandomPolicy(codec, seed=0, max_moves=3).generate(
        prompts_for(codec, tiny_tasks), n=8, questions=[t.question for t in tiny_tasks])
    n_valid = n_invalid = 0
    for task, answers in zip(tiny_tasks, out):
        for text in answers:
            revised = codec.apply(decode_ok(codec, text, task.question), task.question)
            if validate(revised):
                n_invalid += 1
            else:
                n_valid += 1
    assert n_valid >= 1 and n_invalid >= 1, (n_valid, n_invalid)


# ---------------------------------------------------------------- 6. random is seeded
def test_random_same_seed_same_output(codec, tiny_tasks):
    """The policy uses its own random.Random(seed), so the same seed gives identical answers."""
    prompts, questions = prompts_for(codec, tiny_tasks), [t.question for t in tiny_tasks]
    a = RandomPolicy(codec, seed=7, max_moves=3).generate(prompts, n=4, questions=questions)
    b = RandomPolicy(codec, seed=7, max_moves=3).generate(prompts, n=4, questions=questions)
    assert a == b


def test_random_different_seeds_differ(codec, tiny_tasks):
    """Two seeds drawing 8 random move sets on each of 10 fixtures are vanishingly unlikely to agree everywhere."""
    prompts, questions = prompts_for(codec, tiny_tasks), [t.question for t in tiny_tasks]
    a = RandomPolicy(codec, seed=0, max_moves=3).generate(prompts, n=8, questions=questions)
    b = RandomPolicy(codec, seed=1, max_moves=3).generate(prompts, n=8, questions=questions)
    assert a != b


# ---------------------------------------------------------------- 7. bad questions
@pytest.mark.parametrize("kind", ["cpsat", "hillclimb", "random"])
def test_questions_none_raises(codec, tiny_tasks, kind):
    """Spec: policies that need questions never pass None to decode; they raise ValueError instead."""
    with pytest.raises(ValueError):
        make_policy(kind, codec).generate(prompts_for(codec, tiny_tasks), n=1, questions=None)


@pytest.mark.parametrize("kind", ["cpsat", "hillclimb", "random"])
def test_questions_wrong_length_raises(codec, tiny_tasks, kind):
    """Spec: a questions list whose length differs from prompts raises ValueError."""
    questions = [t.question for t in tiny_tasks][:-1]
    with pytest.raises(ValueError):
        make_policy(kind, codec).generate(prompts_for(codec, tiny_tasks), n=1, questions=questions)


@pytest.mark.parametrize("kind", ["cpsat", "hillclimb", "random"])
def test_questions_misaligned_raises(codec, tiny_tasks, kind):
    """Spec: prompts[i] != codec.encode(questions[i]) raises ValueError; rotating the questions by one
    misaligns every pair (all fixtures are distinct instances, so their prompts differ)."""
    prompts = prompts_for(codec, tiny_tasks)
    assert len(set(prompts)) == len(prompts)
    questions = [t.question for t in tiny_tasks]
    rotated = questions[1:] + questions[:1]
    with pytest.raises(ValueError):
        make_policy(kind, codec).generate(prompts, n=1, questions=rotated)


# ---------------------------------------------------------------- 8. questions untouched
@pytest.mark.parametrize("run_name", ["cpsat_run", "hillclimb_run"])
def test_solver_leaves_questions_untouched(request, run_name):
    """interfaces.py: a Question is never mutated, so each equals the deepcopy taken before generate."""
    run = request.getfixturevalue(run_name)
    for task, snap in zip(run.tasks, run.snapshots):
        assert task.question == snap, task.id


@pytest.mark.parametrize("kind", ["noop", "random"])
def test_other_policies_leave_questions_untouched(codec, tiny_tasks, kind):
    """interfaces.py: a Question is never mutated, so each equals the deepcopy taken before generate."""
    questions = [t.question for t in tiny_tasks]
    snapshots = copy.deepcopy(questions)
    make_policy(kind, codec).generate(prompts_for(codec, tiny_tasks), n=3, questions=questions)
    assert questions == snapshots


# ---------------------------------------------------------------- 9. solver failure
@pytest.mark.parametrize("solver", ["cpsat", "hillclimb"])
def test_solver_failure_raises(monkeypatch, codec, tiny_tasks, solver):
    """Owner decision: a solver result that is not OPTIMAL/FEASIBLE raises RuntimeError naming solver and status."""
    task = tiny_tasks[0]

    class FakeOptimizer:
        name = solver

        def optimize(self, inst, objective, time_limit_s=10.0, *args, **kwargs):
            return Result("INFEASIBLE", None, score(inst).total, None, solver=solver)

    monkeypatch.setattr("rlvr_scheduler.policies.mock.get_optimizer", lambda *a, **k: FakeOptimizer())
    policy = SolverPolicy(codec, solver=solver)
    with pytest.raises(RuntimeError) as exc:
        policy.generate([codec.encode(task.question)], n=1, questions=[task.question])
    assert solver in str(exc.value)
    assert "INFEASIBLE" in str(exc.value)


# ---------------------------------------------------------------- 10. names
def test_names(codec):
    """Names become the Metrics.policy column; the spec fixes them to noop / the solver name / random."""
    assert NoopPolicy().name == "noop"
    assert SolverPolicy(codec, "cpsat").name == "cpsat"
    assert SolverPolicy(codec, "hillclimb").name == "hillclimb"
    assert RandomPolicy(codec).name == "random"


@pytest.mark.parametrize("solver", ["greedy", "nope"])
def test_unknown_solver_raises(codec, solver):
    """Spec: only cpsat and hillclimb are allowed (greedy equals no-op in Phase 1), else ValueError in the constructor."""
    with pytest.raises(ValueError):
        SolverPolicy(codec, solver=solver)


# ---------------------------------------------------------------- 11. LLM (later)
@pytest.mark.skip("HFPolicy not built yet")
def test_llm_ignores_questions():
    """Placeholder: HFPolicy must answer from the prompt alone; written when HFPolicy exists."""


# ---------------------------------------------------------------- 12. random with nothing movable
def test_random_returns_end_when_nothing_movable(codec, tiny_tasks):
    """Owner rule: when no activity can move, doing nothing is the only correct answer, so every completion is "END"."""
    task = next(t for t in tiny_tasks if t.id == "hand-01")
    # Both hand-01 breaks start at 09:00, so a reoptimization time of 09:15 (on the 15-min grid) has
    # both already started, which makes every activity non-movable.
    q = replace(task.question, reoptimization_time=task.question.reoptimization_time.replace(hour=9, minute=15))
    assert all(a.start < q.reoptimization_time for a in q.activities)
    assert not any(q.is_movable(a) for a in q.activities)
    out = RandomPolicy(codec, seed=0, max_moves=3).generate([codec.encode(q)], n=3, questions=[q])
    assert out == [["END"] * 3]
    # reference="none" scales by score_before alone, (before - before) / before = 0, so no fake optimum is needed.
    before = score(q).total
    assert before > 0
    key = AnswerKey(score_before=before, score_opt=task.answer.score_opt, solution={})
    bd = TieredReward(codec, reference="none")(Task(id="hand-01-frozen", question=q, answer=key), out[0][0])
    assert bd.total == 0.0
    assert bd.is_noop is True
