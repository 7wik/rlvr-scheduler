"""TieredReward: turns one completion into one number (plus the breakdown behind it).

Tiers, from DESIGN.md "Reward design", each always beating the one below it:

    doesn't parse                  -> parse_error   (-1.0)
    parses, validate() complains   -> invalid       (-0.5)
    valid                          -> clip(improvement, valid_floor, valid_ceiling)   (-0.4 .. 1.0)

improvement = (score_before - score_after) / (score_before - score_ref), so a valid no-op is 0.0
and reaching the reference score is 1.0. Lower scores are better (score counts coverage shortfall).
"""
from __future__ import annotations

from intraday_activity_reoptimizer.core.model import Instance
from intraday_activity_reoptimizer.scorer import score
from intraday_activity_reoptimizer.validator import validate

from rlvr_scheduler.interfaces import REFERENCES, Codec, ParseError, Reward, RewardBreakdown, Task


class TieredReward(Reward):
    """The one reward used by all three training runs (SFT only, RL only, SFT + RL)."""

    def __init__(
        self,
        codec: Codec,
        reference: str = "optimum",
        parse_error: float = -1.0,
        invalid: float = -0.5,
        valid_floor: float = -0.4,
        valid_ceiling: float = 1.0,
    ) -> None:
        if reference not in REFERENCES:
            raise ValueError(f"unknown reference {reference!r}; expected one of {sorted(REFERENCES)}")
        # The whole point of tiers is that each beats the one below. If the numbers are out of order,
        # the model could e.g. prefer garbage to an honest invalid try, so refuse to build at all.
        if not (parse_error < invalid < valid_floor < 0 < valid_ceiling):
            raise ValueError(
                "tier values must satisfy parse_error < invalid < valid_floor < 0 < valid_ceiling, got "
                f"{parse_error}, {invalid}, {valid_floor}, {valid_ceiling}"
            )
        self.codec = codec
        self.reference = reference
        self.parse_error = parse_error
        self.invalid = invalid
        self.valid_floor = valid_floor
        self.valid_ceiling = valid_ceiling

    def __call__(self, task: Task, text: str) -> RewardBreakdown:
        question = task.question

        # 1. Decode first. apply() trusts its edits, so it must never see text that failed to parse.
        edits = self.codec.decode(text, question)
        if isinstance(edits, ParseError):
            return RewardBreakdown(total=self.parse_error, parsed=False, error=edits.code)

        # 2. Apply (returns a new Instance, the question is untouched) and check it with the reoptimizer.
        revised = self.codec.apply(edits, question)
        violations = validate(revised)
        score_after = score(revised).total
        is_noop = _no_start_changed(question, revised)

        # 3. Invalid: one flat penalty. We still log score_after and the count, to see *how* wrong it was.
        if violations:
            return RewardBreakdown(
                total=self.invalid,
                parsed=True,
                n_violations=len(violations),
                score_after=score_after,
                is_noop=is_noop,
            )

        # 4. Valid: partial credit. Keep the raw improvement for reports; only the reward is clipped.
        improvement = self._improvement(task, text, score_after)
        total = min(self.valid_ceiling, max(self.valid_floor, improvement))
        return RewardBreakdown(
            total=total,
            parsed=True,
            n_violations=0,
            score_after=score_after,
            improvement=improvement,
            is_noop=is_noop,
        )

    def _improvement(self, task: Task, text: str, score_after: float) -> float:
        """How much of the possible gain this answer got, measured against the chosen reference.
        `text` is only used in error messages, so a crash points at the exact task and completion."""
        answer = task.answer
        before = answer.score_before

        if self.reference == "none":
            # No solver at all: compare to the published schedule only. The source guarantees before > 0.
            return (before - score_after) / before

        ref = answer.score_opt if self.reference == "optimum" else getattr(answer, self.reference)
        if ref is None:
            raise ValueError(f"task {task.id}: answer key has no value for reference {self.reference!r}")
        # The reference must be strictly better (lower) than the published schedule. If it isn't, the
        # answer key is broken: equal would divide by zero, greater would flip the sign and punish real
        # improvements. Stop training rather than learn from wrong numbers.
        if ref >= before:
            raise ValueError(
                f"task {task.id}: reference {self.reference!r} = {ref} is not below score_before = {before}; "
                f"the answer key is broken. Completion: {text!r}"
            )
        # score_opt is a *proven* optimum. Beating it means the cache or the validator is wrong.
        # (best_known and bound may be beaten: improvement can go above 1.0.)
        if self.reference == "optimum" and score_after < ref:
            raise ValueError(
                f"task {task.id}: valid answer scores {score_after}, below the cached optimum {ref}; "
                f"the cached optimum is wrong or the validator has a gap. Completion: {text!r}"
            )
        return (before - score_after) / (before - ref)


def _no_start_changed(question: Instance, revised: Instance) -> bool:
    """True when every activity starts where it did. Also catches 'moved to the time it already had'."""
    old_starts = {a.id: a.start for a in question.activities}
    return all(old_starts[a.id] == a.start for a in revised.activities)
