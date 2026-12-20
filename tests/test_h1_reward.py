"""Tests for scripts/h1_reward.py (experiment experiments/12-h1-reward/, H1 reward split).

Written before the implementation. Expected values come from hand-worked cases, the reoptimizer
(`validate`, `score`) and the real `TieredReward`; never from h1_reward itself.

hand-01 recap (tests/fixtures/README.md): 1 queue, 2 agents on 08:00-14:00, one 15-min break each,
both published at 09:00, reoptimization at 08:30, demand 2 everywhere except 0 at 11:00.
score_before 4, score_opt 0. One break at 11:00 -> score 1; one break anywhere else -> score 2.
"""
from __future__ import annotations

import dataclasses
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from intraday_activity_reoptimizer.scorer import score
from intraday_activity_reoptimizer.validator import validate

from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.interfaces import ParseError
from rlvr_scheduler.rewards.tiered import TieredReward

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import h1_reward  # noqa: E402

PARTIAL = "MOVE a0_b1 11:00\nEND"
OPTIMAL = "MOVE a0_b1 11:00\nMOVE a1_b1 11:00\nEND"


# ---------------------------------------------------------------- helpers
def by_id(tasks, task_id):
    return next(t for t in tasks if t.id == task_id)


def bd(parsed=True, n_violations=0, improvement=None, total=None):
    """A hand-made breakdown dict shaped like a tasks.jsonl row's 'breakdown'."""
    return {"total": total, "parsed": parsed, "error": None if parsed else "bad_line",
            "n_violations": n_violations if parsed else None, "score_after": None,
            "improvement": improvement, "is_noop": False}


def row(task_id, breakdown):
    return {"row": "x", "task_id": task_id, "completion": "", "breakdown": breakdown}


UNPARSED = bd(parsed=False, total=-1.0)
INVALID = bd(n_violations=2, total=-0.5)


def first_invalid_single_move(codec, task):
    """First single MOVE that decodes but fails validate() (same search as tests/test_rewards.py)."""
    q = task.question
    tz = q.activities[0].start.tzinfo
    for a in q.activities:
        if not q.is_movable(a):
            continue
        shift = q.agents[a.agent_id].shift
        t = shift.start
        while t < shift.end:
            text = f"MOVE {a.id} {t.astimezone(tz).strftime('%H:%M')}\nEND"
            edits = codec.decode(text, q)
            if not isinstance(edits, ParseError) and validate(codec.apply(edits, q)):
                return text
            t += timedelta(minutes=q.interval_minutes)
    return None


# ---------------------------------------------------------------- 1. split
@pytest.mark.parametrize("breakdown, expected", [
    (UNPARSED, (-1.0, 0.0)),
    (INVALID, (-0.5, 0.0)),
    (bd(improvement=0.5, total=0.5), (0.0, 0.5)),
    (bd(improvement=1.0, total=1.0), (0.0, 1.0)),
    (bd(improvement=-2.0, total=-0.4), (0.0, -0.4)),
    (bd(improvement=0.0, total=0.0), (0.0, 0.0)),
], ids=["unparsed", "invalid", "valid-0.5", "valid-1.0", "valid-clipped-low", "valid-noop"])
def test_split_hand_cases(breakdown, expected):
    """By the README's definition: v is -1/-0.5/0 by tier and q is the improvement clipped to [-0.4, 1.0] only when valid."""
    assert h1_reward.split(breakdown) == expected


def test_split_improvement_above_one_is_clipped():
    """A valid improvement of 1.5 (possible under best_known) clips to q = 1.0, the reward ceiling."""
    assert h1_reward.split(bd(improvement=1.5, total=1.0)) == (0.0, 1.0)


def test_split_sums_to_real_tiered_reward_total(tiny_tasks):
    """On breakdowns from the real TieredReward (every tier: unparsed, invalid, END, partial, optimal), v + q equals total exactly."""
    codec = EditCodec()
    reward = TieredReward(codec, reference="optimum")
    hand = by_id(tiny_tasks, "hand-01")
    tiny03 = by_id(tiny_tasks, "tiny-03")      # not in test_rewards.NO_INVALID_MOVE, so an invalid move exists
    invalid_text = first_invalid_single_move(codec, tiny03)
    assert invalid_text is not None
    cases = [(hand, "this is not an answer"), (tiny03, invalid_text),
             (hand, "END"), (hand, PARTIAL), (hand, OPTIMAL)]
    expected_totals = [-1.0, -0.5, 0.0, 0.75, 1.0]
    for (task, text), want in zip(cases, expected_totals):
        b = dataclasses.asdict(reward(task, text))
        assert b["total"] == want, (task.id, text)
        v, q = h1_reward.split(b)
        assert v + q == b["total"], (task.id, text, v, q)


# ---------------------------------------------------------------- 2. reward_gap
def test_reward_gap_hand_case():
    """Per task (a - b): t1 v +0.5 q +0.5, t2 v +1.0 q 0, so dv = 0.75, dq = 0.25, delta = 1.0."""
    a = [row("t1", bd(improvement=0.5, total=0.5)), row("t2", bd(improvement=0.0, total=0.0))]
    b = [row("t1", INVALID), row("t2", UNPARSED)]
    gap = h1_reward.reward_gap(a, b)
    assert gap["dv"] == pytest.approx(0.75, abs=1e-12)
    assert gap["dq"] == pytest.approx(0.25, abs=1e-12)
    assert gap["delta"] == pytest.approx(1.0, abs=1e-12)
    assert gap["delta"] == pytest.approx(gap["dv"] + gap["dq"], abs=1e-12)


def test_reward_gap_pairs_by_task_id_not_order():
    """Reversing rows_b changes nothing, because pairing is by task_id (same hand case: 0.75 / 0.25 / 1.0)."""
    a = [row("t1", bd(improvement=0.5, total=0.5)), row("t2", bd(improvement=0.0, total=0.0))]
    b = [row("t2", UNPARSED), row("t1", INVALID)]
    gap = h1_reward.reward_gap(a, b)
    assert gap["dv"] == pytest.approx(0.75, abs=1e-12)
    assert gap["dq"] == pytest.approx(0.25, abs=1e-12)
    assert gap["delta"] == pytest.approx(1.0, abs=1e-12)


def test_reward_gap_mismatched_task_ids_raise():
    """t2 has no partner in rows_b, so the pairing is undefined and the spec says ValueError."""
    a = [row("t1", INVALID), row("t2", INVALID)]
    b = [row("t1", INVALID), row("t3", INVALID)]
    with pytest.raises(ValueError):
        h1_reward.reward_gap(a, b)


# ---------------------------------------------------------------- 3. verdict
@pytest.mark.parametrize("delta, dv, dq, expected", [
    (1.0, 0.75, 0.25, "supported"),
    (1.0, 0.25, 0.75, "not supported"),
    (0.5, 0.25, 0.25, "not supported"),
    (0.0, 0.5, -0.5, "inconclusive"),
    (-0.2, 0.1, -0.3, "inconclusive"),
], ids=["dv>dq", "dv<dq", "dv==dq", "delta==0", "delta<0"])
def test_verdict(delta, dv, dq, expected):
    """The README rule: supported iff delta > 0 and dv > dq; not supported iff delta > 0 and dv <= dq; else inconclusive."""
    assert h1_reward.verdict(delta, dv, dq) == expected


# ---------------------------------------------------------------- 4. single_move_texts
def test_single_move_texts_hand01(tiny_tasks):
    """Starts 08:30..13:45 on a 15-min grid fit a 15-min break in the 08:00-14:00 shift after 08:30: 22 per break,
    minus each break's current 09:00 start (a move that changes nothing is END, not a move): 21 per break, 42 total."""
    task = by_id(tiny_tasks, "hand-01")
    q = task.question
    codec = EditCodec()
    texts = h1_reward.single_move_texts(task)
    movable = {a.id for a in q.activities if q.is_movable(a)}
    assert movable == {"a0_b1", "a1_b1"}
    assert len(texts) == len(set(texts))
    for text in texts:
        assert not isinstance(codec.decode(text, q), ParseError), text
        assert text.split()[1] in movable, text
    assert "MOVE a0_b1 11:00\nEND" in texts
    assert "MOVE a1_b1 11:00\nEND" in texts
    assert "MOVE a0_b1 08:15\nEND" not in texts     # before the 08:30 reoptimization time
    assert "MOVE a0_b1 14:00\nEND" not in texts     # break would end after the shift
    assert "MOVE a0_b1 09:00\nEND" not in texts     # its current start: changes nothing
    assert "MOVE a1_b1 09:00\nEND" not in texts
    assert len(texts) == 42


# ---------------------------------------------------------------- 5. best_single_move
def test_best_single_move_hand01(tiny_tasks):
    """The best single move puts one break at 11:00: score 1 (checked with score()), so reward (4-1)/(4-0) = 0.75."""
    task = by_id(tiny_tasks, "hand-01")
    codec = EditCodec()
    q = task.question
    # the hand number, checked with the reoptimizer directly
    revised = codec.apply(codec.decode(PARTIAL, q), q)
    assert validate(revised) == []
    assert score(revised).total == 1.0
    assert task.answer.score_before == 4.0 and task.answer.score_opt == 0.0

    out = h1_reward.best_single_move(task, TieredReward(codec, reference="optimum"))
    assert out["best_reward"] == 0.75
    assert out["best_text"] in {"MOVE a0_b1 11:00\nEND", "MOVE a1_b1 11:00\nEND"}
    assert out["n_legal"] == 42


def test_best_single_move_hand01_counts(tiny_tasks):
    """Every legal hand-01 move is valid (test_rewards NO_INVALID_MOVE) and improves (score 1 or 2 < 4), since moves to the current start are excluded."""
    task = by_id(tiny_tasks, "hand-01")
    out = h1_reward.best_single_move(task, TieredReward(EditCodec(), reference="optimum"))
    assert out["n_improving"] == out["n_valid"] == out["n_legal"] == 42

