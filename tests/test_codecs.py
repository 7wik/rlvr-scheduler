"""Tests for the generic EditCodec with the intraday schema (step 2).

Written from docs/plans/step-2-codecs.md and DESIGN.md only, before the implementation exists.
Every expected value comes from the reoptimizer (validate, score, cpsat, hillclimb), from the cached
fixtures (themselves produced by the reoptimizer), or from a tiny hand case explained in the comment
above the test.
"""
from __future__ import annotations

import copy
import random
import re
from dataclasses import replace
from datetime import datetime, timedelta

import pytest
from intraday_activity_reoptimizer.core import constants
from intraday_activity_reoptimizer.core.model import load_instance
from intraday_activity_reoptimizer.objective import build_objective
from intraday_activity_reoptimizer.scorer import score
from intraday_activity_reoptimizer.solvers import get_optimizer
from intraday_activity_reoptimizer.validator import validate

from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.interfaces import PARSE_ERROR_CODES, Edit, Edits, ParseError, Task

OBJECTIVE = build_objective("moved", "lexicographic")   # same objective the fixtures were cached with


# ---------------------------------------------------------------- helpers
@pytest.fixture
def codec() -> EditCodec:
    return EditCodec("intraday")


def by_id(tasks: list[Task], task_id: str) -> Task:
    return next(t for t in tasks if t.id == task_id)


def at(q, hhmm: str) -> datetime:
    """Clock time on the reoptimization date, in the question's timezone."""
    h, m = map(int, hhmm.split(":"))
    return q.reoptimization_time.replace(hour=h, minute=m, second=0, microsecond=0)


def move(q, act_id: str, hhmm: str) -> Edit:
    return Edit("MOVE", {"activity": act_id, "start": at(q, hhmm)})


def replay(q, solution: dict[str, datetime]):
    """Apply a cached solution to the question, independently of the codec (hillclimb's way)."""
    acts = []
    for a in q.activities:
        if a.id in solution:
            s = solution[a.id]
            a = replace(a, start=s, end=s + (a.end - a.start))
        acts.append(a)
    return replace(q, activities=acts)


def assert_error(result, code: str, line: int | None):
    assert isinstance(result, ParseError), f"expected ParseError({code}, line={line}), got {result!r}"
    assert result.code in PARSE_ERROR_CODES
    assert (result.code, result.line) == (code, line), result


def hand01_with_fixed_event(records: list[dict]):
    """hand-01 plus one fixed meeting for a0 at 12:00-12:30 (not used by any break)."""
    raw = copy.deepcopy(next(r for r in records if r["id"] == "hand-01")["instance"])
    raw["agents"][0]["fixed_events"].append({
        "id": "a0_mtg", "activity_type": "meeting",
        "start": "2026-06-02T12:00:00-07:00", "end": "2026-06-02T12:30:00-07:00",
    })
    return load_instance(raw)


# ---------------------------------------------------------------- 1. gate: round trip
# Expected: validate == [] and score == score_opt, because the cached solution is CP-SAT's proven optimum.
def test_gate_round_trip_cached_solution(codec, tiny_tasks):
    assert len(tiny_tasks) == 10
    for t in tiny_tasks:
        q = t.question
        revised = replay(q, t.answer.solution)
        text = codec.render(codec.diff(q, revised))
        d = codec.decode(text, q)
        assert not isinstance(d, ParseError), (t.id, d)
        out = codec.apply(d, q)
        assert validate(out) == [], t.id
        assert score(out).total == t.answer.score_opt, t.id


# Expected: diff emits exactly the cached solution's moves, since the solution lists only moved activities.
def test_diff_of_cached_solution_matches_solution(codec, tiny_tasks):
    for t in tiny_tasks:
        q = t.question
        edits = codec.diff(q, replay(q, t.answer.solution))
        got = {e.values["activity"]: e.values["start"] for e in edits.items}
        assert all(e.verb == "MOVE" for e in edits.items), t.id
        assert got == t.answer.solution, t.id


# Expected: a fresh CP-SAT solve with the cached objective reaches score_opt (cached as OPTIMAL).
@pytest.mark.parametrize("task_id", ["tiny-01", "tiny-06", "hand-01"])
def test_gate_round_trip_fresh_cpsat(codec, tiny_tasks, task_id):
    t = by_id(tiny_tasks, task_id)
    q = t.question
    res = get_optimizer("cpsat").optimize(q, OBJECTIVE, 10.0)
    assert res.status == "OPTIMAL"
    d = codec.decode(codec.render(codec.diff(q, res.revised)), q)
    assert not isinstance(d, ParseError), d
    out = codec.apply(d, q)
    assert validate(out) == []
    assert score(out).total == t.answer.score_opt


# ---------------------------------------------------------------- 2. hillclimb round trip
# Expected: the fixture's cached hillclimb_score, which the same hillclimb run produced.
def test_hillclimb_round_trip(codec, tiny_tasks, tiny_records):
    cached = {r["id"]: r["hillclimb_score"] for r in tiny_records}
    for t in tiny_tasks:
        q = t.question
        res = get_optimizer("hillclimb").optimize(q, OBJECTIVE, 60.0)
        d = codec.decode(codec.render(codec.diff(q, res.revised)), q)
        assert not isinstance(d, ParseError), (t.id, d)
        out = codec.apply(d, q)
        assert validate(out) == [], t.id
        assert score(out).total == cached[t.id], t.id


# ---------------------------------------------------------------- 3. negatives (code + line)
# hand-01: a0 08:00-14:00, reopt 08:30, 15-min grid, a0_b1/a1_b1 movable 15-min breaks.

# Expected unknown_id line 1: no activity "zz_b9" exists in hand-01.
def test_unknown_id(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    assert_error(codec.decode("MOVE zz_b9 10:45\nEND", q), "unknown_id", 1)


# Expected not_movable line 1: tiny-00's a2_b1 started before reopt 15:00, so is_movable is False.
def test_not_movable_already_started(codec, tiny_tasks):
    q = by_id(tiny_tasks, "tiny-00").question
    a = next(a for a in q.activities if a.id == "a2_b1")
    assert not q.is_movable(a)
    assert_error(codec.decode("MOVE a2_b1 16:00\nEND", q), "not_movable", 1)


# Expected not_movable line 1: a fixed event is never movable (Instance.is_movable requires not fixed).
def test_not_movable_fixed_event(codec, tiny_records):
    q = hand01_with_fixed_event(tiny_records)
    a = next(a for a in q.activities if a.id == "a0_mtg")
    assert a.fixed and not q.is_movable(a)
    assert_error(codec.decode("MOVE a0_mtg 12:30\nEND", q), "not_movable", 1)


# Expected off_grid line 1: 10:07 is not a multiple of hand-01's 15-min placement grid.
def test_off_grid(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    assert_error(codec.decode("MOVE a0_b1 10:07\nEND", q), "off_grid", 1)


# Expected duplicate line 2: a0_b1 is moved twice; the error points at the second line.
def test_duplicate(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    assert_error(codec.decode("MOVE a0_b1 10:00\nMOVE a0_b1 11:00\nEND", q), "duplicate", 2)


# Expected missing_end with line None: the text has no END line.
def test_missing_end(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    assert_error(codec.decode("MOVE a0_b1 10:45", q), "missing_end", None)
    assert_error(codec.decode("", q), "missing_end", None)


# Expected bad_line line 1: wrong token count (2 and 4 tokens, MOVE needs 3).
@pytest.mark.parametrize("line", ["MOVE a0_b1", "MOVE a0_b1 10:45 extra"])
def test_bad_line_token_count(codec, tiny_tasks, line):
    q = by_id(tiny_tasks, "hand-01").question
    assert_error(codec.decode(f"{line}\nEND", q), "bad_line", 1)


# Expected bad_line line 1: the time is not HH:MM with two digits each, hours 00-23, minutes 00-59.
@pytest.mark.parametrize("hhmm", ["9:00", "10:7", "25:00", "10:60", "1045", "ab:cd"])
def test_bad_line_malformed_time(codec, tiny_tasks, hhmm):
    q = by_id(tiny_tasks, "hand-01").question
    assert_error(codec.decode(f"MOVE a0_b1 {hhmm}\nEND", q), "bad_line", 1)


# Expected unknown_verb line 1: the verb must be exactly "MOVE" (case matters; SHIFT is not a verb).
@pytest.mark.parametrize("verb", ["move", "SHIFT", "Move"])
def test_unknown_verb(codec, tiny_tasks, verb):
    q = by_id(tiny_tasks, "hand-01").question
    assert_error(codec.decode(f"{verb} a0_b1 10:45\nEND", q), "unknown_verb", 1)


# Expected out_of_range line 1: 14:00 + 15 min ends at 14:15, past a0's 14:00 shift end.
def test_out_of_range_after_shift_end(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    assert_error(codec.decode("MOVE a0_b1 14:00\nEND", q), "out_of_range", 1)


# Expected out_of_range line 1: 08:15 is before hand-01's reoptimization time 08:30.
def test_out_of_range_before_reopt(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    assert_error(codec.decode("MOVE a0_b1 08:15\nEND", q), "out_of_range", 1)


# Expected out_of_range line 1: tiny-03's a3 shift starts 11:00, so a 10:00 start (after reopt 09:30) is outside it.
def test_out_of_range_before_shift_start(codec, tiny_tasks):
    q = by_id(tiny_tasks, "tiny-03").question
    assert q.agents["a3"].shift.start == at(q, "11:00") and q.reoptimization_time == at(q, "09:30")
    assert_error(codec.decode("MOVE a3_b1 10:00\nEND", q), "out_of_range", 1)


# Expected Edits: 13:45 ends exactly at 14:00 (half-open, inside the shift) and 08:30 equals reopt (allowed).
@pytest.mark.parametrize("hhmm", ["13:45", "08:30"])
def test_range_boundaries_accepted(codec, tiny_tasks, hhmm):
    q = by_id(tiny_tasks, "hand-01").question
    assert codec.decode(f"MOVE a0_b1 {hhmm}\nEND", q) == Edits((move(q, "a0_b1", hhmm),))


# Expected codes follow the plan's check order: count, verb, id known, id movable, time format, grid, range, duplicate.
@pytest.mark.parametrize("task_id,text,code", [
    ("hand-01", "MOVE zz_b9\nEND", "bad_line"),              # count before id
    ("hand-01", "move zz_b9 10:07\nEND", "unknown_verb"),     # verb before id and grid
    ("hand-01", "MOVE zz_b9 9:00\nEND", "unknown_id"),        # id before time format
    ("tiny-00", "MOVE a2_b1 10:07\nEND", "not_movable"),      # movable before grid
    ("tiny-00", "MOVE a2_b1 25:00\nEND", "not_movable"),      # movable before time format
    ("hand-01", "MOVE a0_b1 08:07\nEND", "off_grid"),         # grid before range (08:07 is also before reopt)
    ("hand-01", "MOVE a0_b1 14:07\nEND", "off_grid"),         # grid before range (also past shift end)
])
def test_check_order_single_line(codec, tiny_tasks, task_id, text, code):
    q = by_id(tiny_tasks, task_id).question
    assert_error(codec.decode(text, q), code, 1)


# Expected out_of_range line 2: range is checked before duplicate, so a repeated id with a bad range is out_of_range.
def test_check_order_range_before_duplicate(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    assert_error(codec.decode("MOVE a0_b1 11:00\nMOVE a0_b1 14:00\nEND", q), "out_of_range", 2)


# ---------------------------------------------------------------- 4. no-op
# Expected Edits(()): "END" alone lists no moves, and applying nothing gives an equal but new Instance.
def test_noop_end_only(codec, tiny_tasks):
    for t in tiny_tasks:
        q = t.question
        d = codec.decode("END", q)
        assert d == Edits(()), t.id
        out = codec.apply(d, q)
        assert out == q and out is not q, t.id


# Expected: moving a0_b1 to its current 09:00 start parses, and the applied Instance equals the question.
def test_move_to_current_start_parses(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    d = codec.decode("MOVE a0_b1 09:00\nEND", q)
    assert not isinstance(d, ParseError), d
    out = codec.apply(d, q)
    assert out == q
    assert score(out).total == score(q).total == 4.0   # README: hand-01 score_before is 4


# Expected: hand-01 with both breaks at 11:00 scores 0 (README hand case) and only those starts change.
def test_apply_hand01_solution(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    out = codec.apply(Edits((move(q, "a0_b1", "11:00"), move(q, "a1_b1", "11:00"))), q)
    acts = {a.id: a for a in out.activities}
    assert acts["a0_b1"].start == at(q, "11:00") and acts["a0_b1"].end == at(q, "11:15")
    assert acts["a1_b1"].start == at(q, "11:00") and acts["a1_b1"].end == at(q, "11:15")
    assert validate(out) == [] and score(out).total == 0.0


# Expected ValueError: the plan says apply raises on an id not in the question (decode should have caught it).
def test_apply_unknown_id_raises(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    with pytest.raises(ValueError):
        codec.apply(Edits((move(q, "zz_b9", "11:00"),)), q)


# ---------------------------------------------------------------- 5. apply never mutates
# Expected: the question equals its deepcopy snapshot after several applies (owner's requirement).
def test_apply_does_not_mutate_question(codec, tiny_tasks):
    for t in tiny_tasks:
        q = t.question
        snapshot = copy.deepcopy(q)
        acts_before = list(q.activities)
        sol = Edits(tuple(Edit("MOVE", {"activity": k, "start": v}) for k, v in sorted(t.answer.solution.items())))
        codec.apply(sol, q)
        codec.apply(Edits(()), q)
        movable = [a for a in q.activities if q.is_movable(a)]
        codec.apply(Edits((Edit("MOVE", {"activity": movable[0].id,
                                         "start": movable[0].start + timedelta(minutes=15)}),)), q)
        assert q == snapshot, t.id
        assert q.activities == acts_before, t.id


# ---------------------------------------------------------------- 6. render is order-independent
# Expected text worked out from the plan: one "MOVE <id> <HH:MM>" line per edit sorted by id, then END.
def test_render_hand01_exact_and_order_independent(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    a, b = move(q, "a0_b1", "11:00"), move(q, "a1_b1", "11:00")
    expected = "MOVE a0_b1 11:00\nMOVE a1_b1 11:00\nEND"
    assert codec.render(Edits((a, b))) == expected
    assert codec.render(Edits((b, a))) == expected


# Expected: identical text for every shuffle, because render sorts lines by activity id.
def test_render_shuffled_identical(codec, tiny_tasks):
    rng = random.Random(0)
    for t in tiny_tasks:
        items = [Edit("MOVE", {"activity": k, "start": v}) for k, v in t.answer.solution.items()]
        base = codec.render(Edits(tuple(items)))
        for _ in range(5):
            rng.shuffle(items)
            assert codec.render(Edits(tuple(items))) == base, t.id


# Expected "END": the plan says empty edits render as just END.
def test_render_empty(codec):
    assert codec.render(Edits(())) == "END"


# ---------------------------------------------------------------- 7. decode(render(e)) == e
# Expected e itself: render then decode loses nothing for edits that decode cleanly (edits kept in id order).
def test_decode_render_round_trip(codec, tiny_tasks):
    for t in tiny_tasks:
        q = t.question
        e = Edits(tuple(Edit("MOVE", {"activity": k, "start": v}) for k, v in sorted(t.answer.solution.items())))
        assert codec.decode(codec.render(e), q) == e, t.id
    q = by_id(tiny_tasks, "hand-01").question
    assert codec.decode(codec.render(Edits(())), q) == Edits(())


# ---------------------------------------------------------------- 8. parsing details
# Expected the clean parse: whitespace (incl. \r) is stripped, blank lines skipped, text after END ignored.
def test_whitespace_blank_lines_and_after_end(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    expected = Edits((move(q, "a0_b1", "11:00"), move(q, "a1_b1", "11:00")))
    text = "\n  MOVE a0_b1 11:00  \r\n\n\tMOVE   a1_b1\t11:00\r\n   END   \nMOVE zz_b9 99:99\ngarbage"
    assert codec.decode(text, q) == expected


# Expected Edits(()): everything after the first END, even a bad line, is ignored.
def test_text_after_end_ignored(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    assert codec.decode("END\nMOVE zz_b9 10:45\nEND", q) == Edits(())


# Expected the line-1 error: the first bad line wins even when later lines are also bad.
def test_first_error_wins(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    assert_error(codec.decode("MOVE a0_b1 10:07\nMOVE zz_b9 10:45\nEND", q), "off_grid", 1)
    assert_error(codec.decode("MOVE a0_b1 11:00\nMOVE zz_b9 10:45\nMOVE a1_b1 10:07\nEND", q), "unknown_id", 2)


# Expected line 3: line numbers are 1-based and count every line, including blank ones (owner rule).
def test_line_numbers_count_blank_lines(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    assert_error(codec.decode("\nMOVE a0_b1 11:00\nMOVE a1_b1 10:07\nEND", q), "off_grid", 3)
    assert_error(codec.decode("MOVE zz_b9 10:45\nEND", q), "unknown_id", 1)


# Expected a ParseError value, not an exception: the Codec contract says decode returns it.
def test_decode_returns_not_raises(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    for text in ["", "nonsense", "MOVE", "MOVE a0_b1 10:07", "END END"]:
        r = codec.decode(text, q)
        assert isinstance(r, (Edits, ParseError))


# ---------------------------------------------------------------- 9. diff raises ValueError
# Expected ValueError: tiny-00's a2_b1 already started, so MOVE cannot express changing it.
def test_diff_raises_on_started_activity(codec, tiny_tasks):
    q = by_id(tiny_tasks, "tiny-00").question
    a = next(a for a in q.activities if a.id == "a2_b1")
    assert not q.is_movable(a)
    revised = replay(q, {"a2_b1": a.start + timedelta(minutes=15)})
    with pytest.raises(ValueError):
        codec.diff(q, revised)


# Expected ValueError: a fixed event is never movable, so moving it can't be written as a MOVE line.
def test_diff_raises_on_fixed_event(codec, tiny_records):
    q = hand01_with_fixed_event(tiny_records)
    revised = replay(q, {"a0_mtg": at(q, "12:30")})
    with pytest.raises(ValueError):
        codec.diff(q, revised)


# Expected ValueError: MOVE keeps durations, so a changed duration can't be expressed (plan's diff rule).
def test_diff_raises_on_duration_change(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    acts = [replace(a, end=a.end + timedelta(minutes=15)) if a.id == "a0_b1" else a for a in q.activities]
    with pytest.raises(ValueError):
        codec.diff(q, replace(q, activities=acts))


# Expected ValueError: MOVE can't add or remove an activity (plan's diff rule).
def test_diff_raises_on_removed_activity(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    with pytest.raises(ValueError):
        codec.diff(q, replace(q, activities=[a for a in q.activities if a.id != "a0_b1"]))


# Expected Edits(()): the question diffed against itself changes nothing.
def test_diff_identity_is_empty(codec, tiny_tasks):
    for t in tiny_tasks:
        assert codec.diff(t.question, t.question) == Edits(()), t.id


# ---------------------------------------------------------------- 10. the prompt
STAFF_TOKEN = re.compile(r"(\d{2}:\d{2}) (\d+)/(\d+)(\*?)")


def queue_tokens(prompt: str, queue_id: str) -> dict[str, tuple[int, int, bool]]:
    """HH:MM -> (required, productive, starred) from the line(s) that start with the queue id.
    Minimal layout assumption: each queue's curve sits on a line beginning with its id."""
    out: dict[str, tuple[int, int, bool]] = {}
    for line in prompt.splitlines():
        s = line.strip()
        if not (s == queue_id or s.startswith(queue_id + " ") or s.startswith(queue_id + ":")):
            continue
        for hhmm, req, prod, star in STAFF_TOKEN.findall(s):
            assert hhmm not in out, f"{queue_id} {hhmm} shown twice"
            out[hhmm] = (int(req), int(prod), star == "*")
    return out


# Expected identical text: encode must be deterministic, also for an equal but separately loaded question.
def test_prompt_deterministic(codec, tiny_tasks, tiny_records):
    fresh = {r["id"]: load_instance(r["instance"]) for r in tiny_records}
    for t in tiny_tasks:
        p = codec.encode(t.question)
        assert isinstance(p, str) and p
        assert p == codec.encode(t.question) == EditCodec().encode(fresh[t.id]), t.id


# Expected: every id with Instance.is_movable True is offered; no already-started id is offered as movable.
def test_prompt_movable_ids(codec, tiny_tasks):
    for t in tiny_tasks:
        q = t.question
        p = codec.encode(q)
        movable = {a.id for a in q.activities if q.is_movable(a)}
        not_movable = {a.id for a in q.activities if not q.is_movable(a)}
        offered: set[str] = set()
        for line in p.splitlines():
            if "movable:" in line:
                offered |= set(re.findall(r"[A-Za-z0-9_]+", line.rsplit("movable:", 1)[1]))
        for aid in movable:
            assert aid in p, (t.id, aid)
        assert movable <= offered, (t.id, movable - offered)
        assert not (not_movable & offered), (t.id, not_movable & offered)


# Expected: the starred intervals are exactly score(q).shorts at/after reopt, with the scorer's req/prod values.
def test_prompt_stars_match_scorer_shorts(codec, tiny_tasks):
    for t in tiny_tasks:
        q = t.question
        p = codec.encode(q)
        shorts = {(s.queue_id, s.ts.strftime("%H:%M")): (s.required, s.productive)
                  for s in score(q).shorts if s.ts >= q.reoptimization_time}
        curve = {(qid, ts.strftime("%H:%M")): req
                 for ts, qid, req in q.staffing_requirements if ts >= q.reoptimization_time}
        shown = {(qid, hhmm): v for qid in q.queues for hhmm, v in queue_tokens(p, qid).items()}
        # full curve from the reoptimization time onward (owner decision 3), with the input's required counts
        assert set(shown) == set(curve), t.id
        for key, (req, prod, star) in shown.items():
            assert req == curve[key], (t.id, key)
            if key in shorts:
                assert star and (req, prod) == shorts[key], (t.id, key)
            else:
                assert not star and prod >= req, (t.id, key)


# Expected "09:00 2/0*": hand worked: 2 required at 09:00 and both agents are on break, so 0 productive.
def test_prompt_hand01_short_interval(codec, tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    p = codec.encode(q)
    assert "09:00 2/0*" in p
    assert queue_tokens(p, "support")["09:00"] == (2, 0, True)


# Expected <= 4000 chars: the plan's budget (about 1k tokens) for every fixture.
def test_prompt_length_budget(codec, tiny_tasks):
    for t in tiny_tasks:
        assert len(codec.encode(t.question)) <= 4000, t.id


COST_SENTENCE = "Cost = sum over intervals of weight × shortage²; lower is better."


def test_prompt_states_cost_formula(codec, tiny_tasks):
    """The rule sentence is the owner's exact wording, and on hand-01 (score 4, frozen 0, weight 1) the
    scorer's total equals weight x (req - prod)^2 summed over the prompt's starred cells, so the stated
    formula is the one score() computes."""
    for t in tiny_tasks:
        lines = codec.encode(t.question).splitlines()
        stripped = [ln.strip() for ln in lines]
        assert "Rules:" in stripped, t.id
        rules_at = stripped.index("Rules:")
        queues_at = next(i for i, s in enumerate(stripped) if i > rules_at and s.startswith("Queues"))
        hits = [i for i, s in enumerate(stripped) if COST_SENTENCE in s]
        assert hits, t.id
        assert any(rules_at < i < queues_at and stripped[i].startswith("- ") for i in hits), t.id

    # Hand-01: published breaks are both after reopt, so the scorer's frozen part is 0 and the prompt
    # (which only shows cells from reopt on) holds every penalised interval.
    q = by_id(tiny_tasks, "hand-01").question
    p = codec.encode(q)
    report = score(q)
    assert report.frozen == 0
    total = 0.0
    for qid in q.queues:
        weights = {float(m) for ln in p.splitlines()
                   for m in re.findall(rf"^{re.escape(qid)} w=([0-9.]+)", ln.strip())}
        assert len(weights) == 1, (qid, weights)
        w = weights.pop()
        assert w == q.queues[qid].understaffing_weight, qid
        total += sum(w * (req - prod) ** 2
                     for req, prod, star in queue_tokens(p, qid).values() if star)
    assert total == report.total == 4


# Expected substrings built from the reoptimizer's constants, so the prompt states what validate() enforces.
def test_prompt_rule_values_from_constants(codec, tiny_tasks):
    def hours(td: timedelta) -> int:
        assert td.total_seconds() % 3600 == 0
        return int(td.total_seconds() // 3600)

    def minutes(td: timedelta) -> int:
        return int(td.total_seconds() // 60)

    # Each value is anchored to its own rule sentence (the plan's prompt example), so a wrong value or a
    # missing rule line fails; bare "15 min" would also match the header. (Tightened after review.)
    expected = [
        f"Breaks are {constants.BREAK_MINUTES} min, lunches {constants.LUNCH_MINUTES} min",
        f"Lunch starts {hours(constants.LUNCH_EARLIEST)}h-{hours(constants.LUNCH_LATEST)}h after shift start",
        f"At least {minutes(constants.MIN_GAP)} min between",
    ]
    for t in tiny_tasks:
        p = codec.encode(t.question)
        for s in expected:
            assert s in p, (t.id, s)


# Expected the question's reopt clock time and staffing interval in the header line itself (DESIGN.md prompt
# items), and the answer-format line; anchored so the first staffing cell or a rule line can't satisfy it.
def test_prompt_header_values(codec, tiny_tasks):
    for t in tiny_tasks:
        q = t.question
        p = codec.encode(q)
        header = p.splitlines()[0]
        assert header.startswith(f"Reoptimization at {q.reoptimization_time.strftime('%H:%M')}."), t.id
        assert f"Staffing interval: {q.interval_minutes} min." in header, t.id
        assert '"MOVE <id> <HH:MM>", then END' in p, t.id


# ---------------------------------------------------------------- 11. Phase 1 assumptions (owner addition)
# Hand-built variants of hand-01 (shifts 08:00-14:00 -07:00, reopt 08:30, 15-min grid from 08:00).
def hand01_variant(records: list[dict], change) -> object:
    raw = copy.deepcopy(next(r for r in records if r["id"] == "hand-01")["instance"])
    change(raw)
    return load_instance(raw)


def _two_offsets(raw):
    # The same instants as a1's 08:00-14:00 -07:00 shift, written in UTC: a second offset in one instance.
    raw["agents"][1]["shift"] = {"start": "2026-06-02T15:00:00+00:00", "end": "2026-06-02T21:00:00+00:00"}


def _reopt_off_grid(raw):
    # 08:37 is 37 min after the 08:00 grid origin, not a multiple of 15.
    raw["metadata"]["reoptimization_time"] = "2026-06-02T08:37:00-07:00"


def _shift_edge_off_grid(raw):
    # a1's shift now ends 13:50, 350 min after the 08:00 origin, not a multiple of 15.
    raw["agents"][1]["shift"]["end"] = "2026-06-02T13:50:00-07:00"


ASSUMPTION_CASES = [
    pytest.param(_two_offsets, id="two-offsets"),
    pytest.param(_reopt_off_grid, id="reopt-off-grid"),
    pytest.param(_shift_edge_off_grid, id="shift-edge-off-grid"),
]


# Expected ValueError "Phase 1 assumption violated": the codec reads HH:MM in one offset and on one grid,
# so an instance that breaks either assumption must fail loudly instead of being parsed wrongly.
@pytest.mark.parametrize("change", ASSUMPTION_CASES)
def test_encode_rejects_broken_assumption(codec, tiny_records, change):
    q = hand01_variant(tiny_records, change)
    with pytest.raises(ValueError, match="Phase 1 assumption violated"):
        codec.encode(q)


# Expected ValueError even for a perfect answer text: the problem is the instance, not the model's text.
@pytest.mark.parametrize("change", ASSUMPTION_CASES)
def test_decode_rejects_broken_assumption(codec, tiny_records, change):
    q = hand01_variant(tiny_records, change)
    with pytest.raises(ValueError, match="Phase 1 assumption violated"):
        codec.decode("END", q)


# Expected no error: all 10 fixtures have one offset (-07:00) and on-grid reopt and shift edges.
def test_fixtures_satisfy_assumptions(codec, tiny_tasks):
    for t in tiny_tasks:
        codec.encode(t.question)
        assert codec.decode("END", t.question) == Edits(()), t.id


# ---------------------------------------------------------------- constructor
# Expected the same behaviour: the plan says EditCodec() defaults to task "intraday".
def test_default_task_is_intraday(tiny_tasks):
    q = by_id(tiny_tasks, "hand-01").question
    assert EditCodec().render(Edits(())) == "END"
    assert EditCodec().decode("MOVE a0_b1 11:00\nEND", q) == Edits((move(q, "a0_b1", "11:00"),))
