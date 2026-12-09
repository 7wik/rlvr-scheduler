"""Phase 1 contracts. Every component is built against these. Change only with owner approval.

A Task is a question (the published Instance) plus an answer key (cached scores and the CP-SAT solution).
Policies only ever receive questions. Reward, SFT data and Evaluator also get the answer key.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from intraday_activity_reoptimizer.core.model import Instance

Question = Instance                  # what a policy may see. Never mutate it: use dataclasses.replace


# ---------------------------------------------------------------- data
@dataclass(frozen=True)
class AnswerKey:
    """Cached once by the source. Training never calls the solver.

    The source guarantees score_opt < score_before (the reward divides by the difference).
    `solution` is ONE optimal answer, not the only one: other schedules can reach score_opt too,
    so never grade a completion by comparing it to `solution`. Grade by score.
    """
    score_before: float              # score(question).total
    score_opt: float                 # CP-SAT lexicographic score_after (proven OPTIMAL); < score_before
    solution: dict[str, datetime]    # CP-SAT's answer: new start of each activity it moved
    best_known: float | None = None  # for reference = best_known (Phase 2)
    bound: float | None = None       # for reference = bound (Phase 2)


@dataclass(frozen=True)
class Task:
    id: str                          # stable name, e.g. "tiny-03"
    question: Question
    answer: AnswerKey


REFERENCES = frozenset({"optimum", "best_known", "bound", "none"})   # reward.reference / eval.reference


@dataclass(frozen=True)
class Edit:
    """One parsed line. 'MOVE a3_b1 10:45' -> Edit("MOVE", {"activity": "a3_b1", "start": <datetime>})."""
    verb: str
    values: dict[str, Any]           # field name from the task schema yaml -> typed value


@dataclass(frozen=True)
class Edits:
    """A whole parsed completion. No items == no-op."""
    items: tuple[Edit, ...] = ()


PARSE_ERROR_CODES = frozenset({
    "bad_line", "unknown_verb", "unknown_id", "not_movable",
    "off_grid", "out_of_range", "duplicate", "missing_end",
})


@dataclass(frozen=True)
class ParseError:
    """Returned (not raised) by Codec.decode when the text is rejected."""
    code: str                        # one of PARSE_ERROR_CODES
    line: int | None                 # 1-based; None for whole-text errors (missing_end)
    message: str


@dataclass(frozen=True)
class RewardBreakdown:
    """Everything the reward looked at, for logging. `total` is what the trainer uses."""
    total: float                     # tiered and clipped
    parsed: bool
    error: str | None = None         # ParseError.code when parsed is False
    n_violations: int | None = None  # len(validate(revised)); None if not parsed
    score_after: float | None = None  # score(revised).total; None if not parsed
    improvement: float | None = None  # raw, unclipped, vs the chosen reference; None unless valid
    is_noop: bool = False            # parsed, and no activity's start changed


@dataclass(frozen=True)
class Metrics:
    """One row of the results table, over n tasks (one completion per task).

    parse_rate       share of completions that decode without a ParseError
    valid_rate       share that parse AND have no violations
    mean_improvement RAW improvement (unclipped, vs the evaluator's reference) averaged over ALL n tasks;
                     parse failures and invalid answers count as 0
    pct_optimal      share of ALL n tasks whose answer is valid and has improvement >= 1.0
    noop_rate        share of completions that parse and change no start
    mean_moved       mean of the reoptimizer's MovedCount over VALID answers only (None if none are valid)
    mean_agents_affected  mean of the reoptimizer's AgentsAffected over VALID answers only (None if none)
                     Both come from intraday_activity_reoptimizer.objective.disruption, evaluated on
                     (question, codec.apply(decoded completion)): reported only, never part of the reward.
    """
    policy: str
    n: int
    parse_rate: float
    valid_rate: float
    mean_improvement: float
    pct_optimal: float
    noop_rate: float
    mean_moved: float | None
    mean_agents_affected: float | None


@dataclass(frozen=True)
class EvalResult:
    """Evaluator output: the table row plus every task's breakdown, so gates can check each instance."""
    metrics: Metrics
    breakdowns: dict[str, RewardBreakdown]   # task id -> breakdown of that task's completion
    completions: dict[str, str]              # task id -> the completion text (to read next to its breakdown)


# ---------------------------------------------------------------- contracts
class InstanceSource(ABC):
    """Must never return a Task with score_opt >= score_before."""

    @abstractmethod
    def load(self, split: str) -> list[Task]: ...


class Codec(ABC):
    """Works on questions only, so it can never peek at the answer key."""

    @abstractmethod
    def encode(self, question: Question) -> str: ...                       # prompt text

    @abstractmethod
    def decode(self, text: str, question: Question) -> Edits | ParseError: ...

    @abstractmethod
    def apply(self, edits: Edits, question: Question) -> Instance: ...     # NEW Instance; question untouched

    @abstractmethod
    def render(self, edits: Edits) -> str:
        """Edit lines then "END". Lines are always sorted by their field values in schema order
        (for MOVE: by activity id), so the same edits always give the same text (reproducible SFT targets)."""

    @abstractmethod
    def diff(self, question: Question, revised: Instance) -> Edits: ...    # solver answer -> edits


class Reward(ABC):
    """Built with its codec and reference, e.g. TieredReward(codec, reference="optimum")."""

    @abstractmethod
    def __call__(self, task: Task, text: str) -> RewardBreakdown: ...


class Policy(ABC):
    name: str

    @abstractmethod
    def generate(self, prompts: list[str], n: int = 1,
                 questions: list[Question] | None = None) -> list[list[str]]: ...  # n per prompt


class Trainer(ABC):
    """Built with its codec (SFT targets are codec.render(codec.diff(question, revised)))."""

    @abstractmethod
    def train(self, policy: Policy, source: InstanceSource, reward: Reward,
              cfg: dict[str, Any]) -> Policy: ...                          # returns the trained policy


class Evaluator(ABC):
    """Built with codec, reward and its OWN reference (default "optimum"), separate from the
    reward's, so Phase 2 can train against `optimum` and report against `best_known`."""

    @abstractmethod
    def run(self, policy: Policy, tasks: list[Task]) -> EvalResult: ...
