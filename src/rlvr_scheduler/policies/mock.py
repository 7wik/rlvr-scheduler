"""Policies without a language model.

They let the codec -> reward -> evaluator path run on a CPU in seconds, and they give the
baseline rows of the results table (no-op, hillclimb, CP-SAT). RandomPolicy is the only one
that produces invalid answers, so it exercises the -0.5 tier before a real model exists.

Policies see questions only, never answer keys: even SolverPolicy solves each instance itself.
"""
from __future__ import annotations

import random

from intraday_activity_reoptimizer.core.utils import TimeGrid
from intraday_activity_reoptimizer.objective import build_objective

# Imported at module level on purpose: tests patch `rlvr_scheduler.policies.mock.get_optimizer`.
from intraday_activity_reoptimizer.solvers import get_optimizer

from rlvr_scheduler.interfaces import Codec, Edit, Edits, Policy, Question

SOLVERS = ("cpsat", "hillclimb")   # greedy is left out: in Phase 1 it equals no-op


def _check_questions(codec: Codec, prompts: list[str], questions: list[Question] | None) -> list[Question]:
    """Fail early if the questions don't line up with the prompts.

    A misaligned batch (answering question 3 under prompt 4) would otherwise look like a bad model.
    """
    if questions is None:
        raise ValueError("this policy needs `questions` (got None)")
    if len(questions) != len(prompts):
        raise ValueError(f"{len(prompts)} prompts but {len(questions)} questions")
    for i, (prompt, q) in enumerate(zip(prompts, questions)):
        if prompt != codec.encode(q):
            raise ValueError(f"prompt {i} does not match codec.encode(questions[{i}])")
    return questions


class NoopPolicy(Policy):
    """Always answers "END" (move nothing). Its reward is 0.0 by definition: the floor any policy must beat."""

    name = "noop"

    def generate(self, prompts: list[str], n: int = 1,
                 questions: list[Question] | None = None) -> list[list[str]]:
        return [["END"] * n for _ in prompts]


class SolverPolicy(Policy):
    """Answers with a real solver's schedule, written as edit text through the codec.

    The answer goes through the same path as a model's (render -> decode -> apply), so if the codec
    or reward were wrong, the CP-SAT row (which must be exactly 1.0) would show it.
    """

    def __init__(self, codec: Codec, solver: str = "cpsat", time_s: float = 10.0):
        if solver not in SOLVERS:
            raise ValueError(f"unknown solver {solver!r}; choices: {list(SOLVERS)}")
        self.codec = codec
        self.name = solver
        self.time_s = time_s
        # Same objective that produced score_opt: coverage first, then fewest moves.
        self.objective = build_objective("moved", "lexicographic")

    def generate(self, prompts: list[str], n: int = 1,
                 questions: list[Question] | None = None) -> list[list[str]]:
        questions = _check_questions(self.codec, prompts, questions)
        # Solve once per question and repeat the text n times: re-solving costs time and gives the same score.
        return [[self._solve(q)] * n for q in questions]

    def _solve(self, q: Question) -> str:
        result = get_optimizer(self.name).optimize(q, self.objective, self.time_s)
        if result.status not in ("OPTIMAL", "FEASIBLE"):
            # Crash loudly: a broken baseline row should stop the run, not quietly become "END".
            raise RuntimeError(f"solver {self.name!r} returned status {result.status}")
        return self.codec.render(self.codec.diff(q, result.revised))


class RandomPolicy(Policy):
    """Answers 1..max_moves random MOVE lines that always parse; valid or not is up to chance.

    Each move picks a movable activity and an on-grid start inside its agent's shift and not in the
    past, so the codec accepts it. Overlaps and coverage are not checked, so many answers are invalid.
    """

    name = "random"

    def __init__(self, codec: Codec, seed: int = 0, max_moves: int = 3):
        self.codec = codec
        self.max_moves = max_moves
        self.rng = random.Random(seed)   # own generator: same seed -> same answers, global state untouched

    def generate(self, prompts: list[str], n: int = 1,
                 questions: list[Question] | None = None) -> list[list[str]]:
        questions = _check_questions(self.codec, prompts, questions)
        return [[self._one_answer(q) for _ in range(n)] for q in questions]

    def _one_answer(self, q: Question) -> str:
        grid = TimeGrid.from_instance(q)
        # Every movable activity with at least one valid start: on the grid, not in the past, and
        # ending inside its agent's shift. Sorted ids so the draw order never depends on list order,
        # which keeps the output reproducible for a given seed.
        choices = []
        for act in sorted((a for a in q.activities if q.is_movable(a)), key=lambda a: a.id):
            shift = q.agents[act.agent_id].shift
            lo = max(grid.slot(shift.start), grid.slot(q.reoptimization_time))
            hi = grid.slot(shift.end) - grid.slots(act.interval.duration)
            if lo <= hi:                                   # skip activities with no valid time
                choices.append((act, lo, hi))
        # Nothing can move, so doing nothing is the only correct answer.
        if not choices:
            return self.codec.render(Edits())
        k = self.rng.randint(1, min(self.max_moves, len(choices)))
        items = []
        for act, lo, hi in self.rng.sample(choices, k):    # distinct activities, so no id appears twice
            start = grid.time(self.rng.randint(lo, hi))
            items.append(Edit("MOVE", {"activity": act.id, "start": start}))
        return self.codec.render(Edits(tuple(items)))
