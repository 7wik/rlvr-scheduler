"""Tests for step 3, `TieredReward` (spec: docs/plans/step-3-rewards.md, "Tests" 1-12).

Written before the implementation. Every expected value comes from the reoptimizer
(`validate`, `score`), from the cached answer key, or from the hand-worked hand-01 numbers
(tests/fixtures/README.md). The reward itself is never used to compute an expected value.

hand-01 recap: 1 queue, 2 agents, both breaks at 09:00 -> score_before 4; both at 11:00 -> 0.
  "MOVE a0_b1 11:00"                     -> one shortfall of 1 at 09:00 -> score 1
  "MOVE a0_b1 10:00" + "MOVE a1_b1 10:30" -> two shortfalls of 1        -> score 2
"""
from __future__ import annotations

import copy
import dataclasses
from datetime import timedelta

import pytest
from intraday_activity_reoptimizer.scorer import score
from intraday_activity_reoptimizer.validator import validate

from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.interfaces import AnswerKey, ParseError, RewardBreakdown, Task
from rlvr_scheduler.rewards.tiered import TieredReward

# Fixtures where no single MOVE line that the codec accepts makes the schedule invalid.
# hand-01: stated in the plan (one break per agent, no fixed events).
# tiny-07: found by search: only 2 movable breaks (a2_b1, a4_b2) and every accepted move is valid.
# test_no_invalid_move_fixtures_really_have_none checks this claim instead of trusting it.
NO_INVALID_MOVE = frozenset({"hand-01", "tiny-07"})

HAND_PARTIAL_1 = "MOVE a0_b1 11:00\nEND"                     # score_after 1 (hand-worked)
HAND_PARTIAL_2 = "MOVE a0_b1 10:00\nMOVE a1_b1 10:30\nEND"   # score_after 2 (hand-worked)
HAND_OPTIMAL = "MOVE a0_b1 11:00\nMOVE a1_b1 11:00\nEND"     # score_after 0 (hand-worked)


# ---------------------------------------------------------------- helpers
def make_reward(codec=None, reference="optimum", **tiers) -> TieredReward:
    return TieredReward(codec if codec is not None else EditCodec(), reference=reference, **tiers)


def by_id(tasks: list[Task], task_id: str) -> Task:
    return next(t for t in tasks if t.id == task_id)


def with_answer(task: Task, **changes) -> Task:
    """Same question, hand-built answer key."""
    return Task(id=task.id, question=task.question, answer=dataclasses.replace(task.answer, **changes))


def hhmm(dt, question) -> str:
    """Wall-clock time in the instance's timezone (activity starts carry it)."""
    tz = question.activities[0].start.tzinfo
    return dt.astimezone(tz).strftime("%H:%M")


def solution_text(codec: EditCodec, task: Task) -> str:
    """Render the cached CP-SAT solution: replace starts (keep durations), diff, render."""
    q = task.question
    acts = []
    for a in q.activities:
        if a.id in task.answer.solution:
            new = task.answer.solution[a.id]
            acts.append(dataclasses.replace(a, start=new, end=new + (a.end - a.start)))
        else:
            acts.append(a)
    revised = dataclasses.replace(q, activities=acts)
    return codec.render(codec.diff(q, revised))


def candidate_single_moves(codec: EditCodec, question):
    """Every single 'MOVE <id> <HH:MM>' + END that decodes, to a time different from the current start.

    Yields (text, revised_instance). Times walk the agent's shift on the instance grid; the codec
    decides which are accepted (movable, on grid, >= reoptimization_time, inside the shift)."""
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


def find_invalid_move(codec: EditCodec, task: Task):
    """First decodable single move whose applied schedule has violations, or None."""
    for text, revised in candidate_single_moves(codec, task.question):
        violations = validate(revised)
        if violations:
            return text, revised, violations
    return None


def find_worsening_moves(codec: EditCodec, task: Task):
    """All decodable single moves that are valid and raise score above score_before."""
    out = []
    for text, revised in candidate_single_moves(codec, task.question):
        if not validate(revised):
            s = score(revised).total
            if s > task.answer.score_before:
                out.append((text, s))
    return out


def assert_message_names(msg: str, task: Task, text: str) -> None:
    """The error message carries the task id and every non-empty line of the completion text."""
    assert task.id in msg, (task.id, msg)
    for line in text.splitlines():
        if line.strip():
            assert line.strip() in msg, (line, msg)


def parse_error_texts(task: Task) -> list[str]:
    """Texts the codec must reject (unknown id, missing END, garbage, unknown verb)."""
    q = task.question
    mov = next(a for a in q.activities if q.is_movable(a))
    return [
        "MOVE no_such_activity 10:00\nEND",          # unknown_id
        f"MOVE {mov.id} {hhmm(mov.start, q)}",        # missing_end
        "this is not an answer",                     # bad_line / missing_end
        f"SWAP {mov.id} {hhmm(mov.start, q)}\nEND",   # unknown_verb
    ]


# ---------------------------------------------------------------- 1. gate
# Expected: parse error -1.0, invalid -0.5 (confirmed invalid by validate()), "END" 0.0 (before-before = 0),
# cached solution 1.0 (score_after == score_opt, so numerator == denominator).
def test_gate_four_exact_values_on_every_fixture(tiny_tasks):
    """Bad parse is -1.0, a validate()-invalid edit is -0.5, END is (sb-sb)/(sb-so)=0.0 and the cached optimum is (sb-so)/(sb-so)=1.0, exactly, on every fixture."""
    codec = EditCodec()
    reward = make_reward(codec)
    for task in tiny_tasks:
        q = task.question
        for text in parse_error_texts(task)[:2]:     # unknown id, missing END
            assert reward(task, text).total == -1.0, (task.id, text)

        if task.id not in NO_INVALID_MOVE:
            found = find_invalid_move(codec, task)
            assert found is not None, f"{task.id}: search found no invalid single move; the plan says one exists"
            text, _, _ = found
            assert reward(task, text).total == -0.5, (task.id, text)

        assert reward(task, "END").total == 0.0, task.id

        sol = solution_text(codec, task)
        # sanity, from the reoptimizer: the rendered solution really is valid and optimal
        revised = codec.apply(codec.decode(sol, q), q)
        assert validate(revised) == []
        assert score(revised).total == task.answer.score_opt
        assert reward(task, sol).total == 1.0, (task.id, sol)


# The skip list above is a claim; this checks it with validate() so the gate cannot silently weaken.
def test_no_invalid_move_fixtures_really_have_none(tiny_tasks):
    """Fixtures skipped for the invalid case truly have no decodable single move that validate() rejects."""
    codec = EditCodec()
    for task in tiny_tasks:
        if task.id in NO_INVALID_MOVE:
            assert find_invalid_move(codec, task) is None, task.id


# ---------------------------------------------------------------- 2. partial credit (hand-01)
# Hand-worked: one break at 11:00 leaves shortfall 1 at 09:00 -> score 1 -> (4-1)/(4-0) = 0.75.
def test_partial_credit_one_break_moved(tiny_tasks):
    """Moving a0_b1 to 11:00 leaves one shortfall of 1 (score 1), so improvement is (4-1)/(4-0) = 0.75."""
    task = by_id(tiny_tasks, "hand-01")
    bd = make_reward()(task, HAND_PARTIAL_1)
    assert bd.score_after == 1.0
    assert bd.improvement == 0.75          # 3/4 is exact in binary
    assert bd.total == 0.75


# Hand-worked: breaks at 10:00 and 10:30 leave two shortfalls of 1 -> score 2 -> (4-2)/4 = 0.5.
def test_partial_credit_two_breaks_spread(tiny_tasks):
    """Breaks at 10:00 and 10:30 leave two shortfalls of 1 (score 2), so improvement is (4-2)/(4-0) = 0.5."""
    task = by_id(tiny_tasks, "hand-01")
    bd = make_reward()(task, HAND_PARTIAL_2)
    assert bd.score_after == 2.0
    assert bd.improvement == 0.5
    assert bd.total == 0.5


# ---------------------------------------------------------------- 3. clipping below
# Expected: raw = (sb - score(applied)) / (sb - so) from score(); total = max(-0.4, raw).
def test_clipping_below_keeps_raw_improvement(tiny_tasks):
    """For valid score-worsening moves found with validate()/score(), total is max(-0.4, raw) and the breakdown keeps raw = (sb-sa)/(sb-so)."""
    codec = EditCodec()
    reward = make_reward(codec)
    n_checked = 0
    n_below_floor = 0
    for task in tiny_tasks:
        sb, so = task.answer.score_before, task.answer.score_opt
        for text, s_after in find_worsening_moves(codec, task):
            raw = (sb - s_after) / (sb - so)
            bd = reward(task, text)
            assert bd.n_violations == 0
            assert bd.score_after == s_after
            # approx: raw is a quotient (e.g. -0.4375 is exact, but -1/3 is not representable)
            assert bd.improvement == pytest.approx(raw)
            if raw < -0.4:
                n_below_floor += 1
                assert bd.total == -0.4, (task.id, text, raw)
            else:
                assert bd.total == pytest.approx(raw), (task.id, text, raw)
            n_checked += 1
    assert n_checked > 0, "search found no valid score-worsening single move on any fixture"

    if n_below_floor == 0:
        # Fallback (owner addition): best_known = sb - 1 makes the denominator 1, so raw = sb - sa <= -1.0.
        for task in tiny_tasks:
            moves = find_worsening_moves(codec, task)
            if moves:
                break
        text, s_after = moves[0]
        sb = task.answer.score_before
        hand = with_answer(task, best_known=sb - 1)
        bd = make_reward(codec, reference="best_known")(hand, text)
        assert bd.improvement == sb - s_after       # denominator is exactly 1
        assert bd.improvement <= -1.0
        assert bd.total == -0.4


# ---------------------------------------------------------------- 4. grade by score
# Expected 1.0: the extra line leaves the schedule identical to the solution, whose score() is score_opt.
def test_grade_by_score_not_by_solution(tiny_tasks):
    """The cached solution plus a 'move to current start' line for an untouched activity yields the same schedule (score_opt per score()), so 1.0."""
    codec = EditCodec()
    reward = make_reward(codec)
    n = 0
    for task in tiny_tasks:
        q = task.question
        extra = next((a for a in q.activities if q.is_movable(a) and a.id not in task.answer.solution), None)
        if extra is None:
            continue
        lines = [ln for ln in solution_text(codec, task).splitlines() if ln.strip() and ln.strip() != "END"]
        lines.append(f"MOVE {extra.id} {hhmm(extra.start, q)}")
        lines.sort(key=lambda ln: ln.split()[1])       # same order render uses (by activity id)
        text = "\n".join(lines) + "\nEND"
        edits = codec.decode(text, q)
        assert not isinstance(edits, ParseError), (task.id, edits)
        revised = codec.apply(edits, q)
        assert validate(revised) == [] and score(revised).total == task.answer.score_opt
        assert reward(task, text).total == 1.0, (task.id, text)
        n += 1
    assert n > 0, "no fixture has a movable activity outside the cached solution"


# ---------------------------------------------------------------- 5. breakdown fields
# Parse error: nothing after decode is computed, so every later field is None.
def test_breakdown_fields_parse_error(tiny_tasks):
    """A rejected text never reaches apply, so parsed is False, error is a ParseError code, and violations/score/improvement are None."""
    task = by_id(tiny_tasks, "tiny-00")
    bd = make_reward()(task, "MOVE no_such_activity 10:00\nEND")
    assert isinstance(bd, RewardBreakdown)
    assert bd.parsed is False
    assert bd.error == "unknown_id"
    assert bd.n_violations is None
    assert bd.score_after is None
    assert bd.improvement is None
    assert bd.is_noop is False


# Invalid: n_violations and score_after come straight from validate()/score() on the applied edits.
def test_breakdown_fields_invalid(tiny_tasks):
    """For an invalid edit, n_violations == len(validate(applied)), score_after == score(applied).total and improvement is None."""
    codec = EditCodec()
    reward = make_reward(codec)
    n = 0
    for task in tiny_tasks:
        if task.id in NO_INVALID_MOVE:
            continue
        found = find_invalid_move(codec, task)
        assert found is not None, f"{task.id}: no invalid single move found"
        text, revised, violations = found
        bd = reward(task, text)
        assert bd.parsed is True
        assert bd.error is None
        assert bd.n_violations == len(violations)
        assert bd.score_after == score(revised).total
        assert bd.improvement is None
        assert bd.total == -0.5
        n += 1
    assert n > 0


# Valid: hand-01 partial answer, score 1 by hand -> improvement 0.75, zero violations.
def test_breakdown_fields_valid(tiny_tasks):
    """The hand-01 partial answer is valid with score 1, so n_violations == 0, score_after == 1.0 and raw improvement == 0.75."""
    task = by_id(tiny_tasks, "hand-01")
    bd = make_reward()(task, HAND_PARTIAL_1)
    assert bd.parsed is True
    assert bd.error is None
    assert bd.n_violations == 0
    assert bd.score_after == 1.0
    assert bd.improvement == 0.75
    assert bd.is_noop is False


# ---------------------------------------------------------------- 6. is_noop
# No start changes in either text, so score_after == score_before and improvement is 0.
def test_is_noop_for_end_and_move_to_current_start(tiny_tasks):
    """'END' and 'move to the current start' change no start, so is_noop is True and total is (sb-sb)/(sb-so) = 0.0."""
    reward = make_reward()
    for task in tiny_tasks:
        q = task.question
        bd = reward(task, "END")
        assert bd.is_noop is True and bd.total == 0.0, task.id
        assert bd.score_after == task.answer.score_before

        a = next(a for a in q.activities if q.is_movable(a))
        bd = reward(task, f"MOVE {a.id} {hhmm(a.start, q)}\nEND")
        assert bd.parsed is True, (task.id, bd.error)
        assert bd.is_noop is True and bd.total == 0.0, task.id


# The cached solution moves at least one activity, so a start changes.
def test_is_noop_false_for_real_move(tiny_tasks):
    """The cached solution changes at least one start, so is_noop is False."""
    codec = EditCodec()
    reward = make_reward(codec)
    for task in tiny_tasks:
        assert reward(task, solution_text(codec, task)).is_noop is False, task.id
    assert reward(by_id(tiny_tasks, "hand-01"), HAND_PARTIAL_1).is_noop is False


# ---------------------------------------------------------------- 7. references (hand-01)
# none: (before - after) / before = (4 - 1) / 4; score_opt=2 is ignored (optimum would give (4-1)/(4-2) = 1.5).
def test_reference_none(tiny_tasks):
    """With reference 'none' and a key claiming score_opt=2, the partial answer (score 1) gives (4-1)/4 = 0.75, not the optimum formula's (4-1)/(4-2) = 1.5, so score_opt is ignored."""
    task = with_answer(by_id(tiny_tasks, "hand-01"), score_opt=2.0)
    assert task.answer.score_before == 4.0
    bd = make_reward(reference="none")(task, HAND_PARTIAL_1)
    assert bd.improvement == 0.75
    assert bd.total == 0.75


# best_known=2: (4-1)/(4-2) = 1.5 raw; total clipped to the 1.0 ceiling.
def test_reference_best_known_can_exceed_one(tiny_tasks):
    """With best_known=2, the partial hand-01 answer has raw (4-1)/(4-2) = 1.5 while total is clipped to 1.0."""
    task = with_answer(by_id(tiny_tasks, "hand-01"), best_known=2.0)
    bd = make_reward(reference="best_known")(task, HAND_PARTIAL_1)
    assert bd.improvement == 1.5
    assert bd.total == 1.0


# bound=2: same arithmetic as best_known.
def test_reference_bound(tiny_tasks):
    """With bound=2, the partial hand-01 answer has raw (4-1)/(4-2) = 1.5 and total 1.0, same as best_known."""
    task = with_answer(by_id(tiny_tasks, "hand-01"), bound=2.0)
    bd = make_reward(reference="bound")(task, HAND_PARTIAL_1)
    assert bd.improvement == 1.5
    assert bd.total == 1.0


# Fixture answer keys leave best_known and bound as None, so the reference value is missing.
@pytest.mark.parametrize("reference", ["best_known", "bound"])
def test_reference_missing_value_raises(tiny_tasks, reference):
    """The fixture answer keys have best_known/bound = None, so grading against them raises ValueError."""
    task = by_id(tiny_tasks, "hand-01")
    assert getattr(task.answer, reference) is None
    with pytest.raises(ValueError):
        make_reward(reference=reference)(task, HAND_PARTIAL_1)


def test_reference_unknown_name_raises():
    """'median' is not in REFERENCES, so the constructor raises ValueError."""
    with pytest.raises(ValueError):
        make_reward(reference="median")


# ---------------------------------------------------------------- 8. decode before apply
def test_parse_error_never_reaches_apply(tiny_tasks, monkeypatch):
    """With codec.apply patched to raise, every rejected text still returns -1.0, so apply is only reached after a successful decode."""
    codec = EditCodec()
    reward = make_reward(codec)

    def boom(*args, **kwargs):
        raise AssertionError("apply called on a text that failed to decode")

    monkeypatch.setattr(codec, "apply", boom)
    for task in tiny_tasks:
        for text in parse_error_texts(task):
            assert isinstance(EditCodec().decode(text, task.question), ParseError), text
            bd = reward(task, text)
            assert bd.total == -1.0 and bd.parsed is False, (task.id, text)


# ---------------------------------------------------------------- 9. purity
def test_reward_is_pure(tiny_tasks):
    """The question equals its deepcopy after many calls of every tier, and the same (task, text) gives equal breakdowns."""
    codec = EditCodec()
    reward = make_reward(codec)
    for task in tiny_tasks:
        before = copy.deepcopy(task.question)
        answer_before = copy.deepcopy(task.answer)
        texts = ["END", solution_text(codec, task), *parse_error_texts(task)]
        if task.id not in NO_INVALID_MOVE:
            texts.append(find_invalid_move(codec, task)[0])
        first = [reward(task, t) for t in texts]
        second = [reward(task, t) for t in texts]
        assert first == second, task.id
        assert task.question == before, task.id
        assert task.answer == answer_before, task.id


# ---------------------------------------------------------------- 10. tier order
def test_tier_order_on_returned_values(tiny_tasks):
    """On real returned values, the lowest valid total (-0.4 floor) beats invalid (-0.5), which beats a parse error (-1.0)."""
    codec = EditCodec()
    reward = make_reward(codec)
    worst_valid = []
    invalid = []
    parse_err = []
    for task in tiny_tasks:
        parse_err.append(reward(task, parse_error_texts(task)[0]).total)
        if task.id not in NO_INVALID_MOVE:
            invalid.append(reward(task, find_invalid_move(codec, task)[0]).total)
        valid = [reward(task, "END").total, reward(task, solution_text(codec, task)).total]
        valid += [reward(task, t).total for t, _ in find_worsening_moves(codec, task)]
        worst_valid.append(min(valid))
    assert invalid and parse_err and worst_valid
    assert min(worst_valid) >= -0.4
    assert min(worst_valid) == -0.4         # test 3 search shows some raw < -0.4 exists
    assert max(invalid) == min(invalid) == -0.5
    assert max(parse_err) == min(parse_err) == -1.0
    assert min(worst_valid) > max(invalid) > max(parse_err)


# ---------------------------------------------------------------- 11. beating the optimum
# Hand-worked: both breaks at 11:00 score 0 < the claimed score_opt 2, impossible if score_opt were optimal.
def test_beating_optimum_raises_under_optimum(tiny_tasks):
    """A valid answer scoring 0 below a claimed score_opt=2 means the key or validator is wrong, so 'optimum' raises ValueError naming the task id and the completion text (owner decision 1)."""
    hand = by_id(tiny_tasks, "hand-01")
    task = Task(id=hand.id, question=hand.question,
                answer=AnswerKey(score_before=4.0, score_opt=2.0, solution=dict(hand.answer.solution)))
    with pytest.raises(ValueError) as e:
        make_reward(reference="optimum")(task, HAND_OPTIMAL)
    assert_message_names(str(e.value), task, HAND_OPTIMAL)


# ---------------------------------------------------------------- 11b. reference not better than score_before
# Owner decision: a reference >= score_before means a broken answer key (denominator <= 0), so training must stop.
@pytest.mark.parametrize("reference", ["best_known", "bound"])
@pytest.mark.parametrize("offset", [0.0, 1.0])
def test_reference_not_below_score_before_raises(tiny_tasks, reference, offset):
    """A reference equal to (4) or above (5) score_before would divide by zero or flip the sign, so the call raises ValueError naming the task id and the completion text."""
    hand = by_id(tiny_tasks, "hand-01")
    sb = hand.answer.score_before
    assert sb == 4.0
    task = with_answer(hand, **{reference: sb + offset})
    with pytest.raises(ValueError) as e:
        make_reward(reference=reference)(task, HAND_PARTIAL_1)
    assert_message_names(str(e.value), task, HAND_PARTIAL_1)


# score_opt == score_before == 4: denominator 0, and score 1 < 4 also breaks the "below optimum" rule; either error is fine.
def test_optimum_equal_to_score_before_raises(tiny_tasks):
    """A key with score_opt = score_before = 4 has a zero denominator (and the score-1 answer beats it), so 'optimum' raises ValueError naming the task id and the completion text."""
    hand = by_id(tiny_tasks, "hand-01")
    task = with_answer(hand, score_opt=hand.answer.score_before)
    assert task.answer.score_opt == task.answer.score_before == 4.0
    with pytest.raises(ValueError) as e:
        make_reward(reference="optimum")(task, HAND_PARTIAL_1)
    assert_message_names(str(e.value), task, HAND_PARTIAL_1)


# Hand-worked: (4 - 0) / (4 - 2) = 2.0; best_known is allowed to be beaten.
def test_beating_best_known_does_not_raise(tiny_tasks):
    """Under best_known=2 the same score-0 answer is allowed: raw (4-0)/(4-2) = 2.0 and total is clipped to 1.0."""
    hand = by_id(tiny_tasks, "hand-01")
    task = Task(id=hand.id, question=hand.question,
                answer=AnswerKey(score_before=4.0, score_opt=2.0, solution=dict(hand.answer.solution),
                                 best_known=2.0))
    bd = make_reward(reference="best_known")(task, HAND_OPTIMAL)
    assert bd.score_after == 0.0
    assert bd.improvement == 2.0
    assert bd.total == 1.0


# ---------------------------------------------------------------- 12. tier values are arguments
def test_default_tier_values(tiny_tasks):
    """Without tier arguments the reward uses the DESIGN values: -1.0 parse error, -0.5 invalid, -0.4 floor, 1.0 ceiling."""
    codec = EditCodec()
    reward = TieredReward(codec)                         # all defaults, including reference="optimum"
    task = by_id(tiny_tasks, "tiny-03")
    assert reward(task, "MOVE no_such_activity 10:00\nEND").total == -1.0
    assert reward(task, find_invalid_move(codec, task)[0]).total == -0.5
    assert reward(task, solution_text(codec, task)).total == 1.0
    worst = max(find_worsening_moves(codec, task), key=lambda m: m[1])   # tiny-03 has raw < -0.4
    assert reward(task, worst[0]).total == -0.4
    hand = by_id(tiny_tasks, "hand-01")
    assert TieredReward(codec)(hand, HAND_PARTIAL_1).total == 0.75


def test_custom_invalid_value(tiny_tasks):
    """With invalid=-0.45, a validate()-invalid answer returns exactly the configured -0.45."""
    codec = EditCodec()
    reward = make_reward(codec, invalid=-0.45)
    task = by_id(tiny_tasks, "tiny-03")
    assert reward(task, find_invalid_move(codec, task)[0]).total == -0.45


@pytest.mark.parametrize("tiers", [
    {"invalid": -1.5},            # invalid below parse_error
    {"valid_floor": -0.6},        # valid floor below invalid
    {"valid_floor": 0.0},         # floor must be < 0
    {"valid_ceiling": 0.0},       # ceiling must be > 0
    {"parse_error": -0.5},        # parse_error equal to invalid (must be strictly below)
])
def test_misordered_tiers_raise(tiers):
    """The constructor requires parse_error < invalid < valid_floor < 0 < valid_ceiling, so each of these raises ValueError."""
    with pytest.raises(ValueError):
        make_reward(**tiers)
