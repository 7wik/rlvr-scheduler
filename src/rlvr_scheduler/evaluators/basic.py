"""BasicEvaluator: runs a policy on a list of tasks and turns the answers into one row of the results table.

How one run works:
    1. Ask the policy once for one answer per task (it only ever sees questions, never answer keys).
    2. Grade each answer with the same reward the trainer uses (the per-task breakdowns).
    3. Recompute the improvement against the evaluator's OWN reference, and count how many activities
       and agents each valid answer disturbs, using the reoptimizer's own disruption metrics.
    4. Average everything into a Metrics row.
"""
from __future__ import annotations

from intraday_activity_reoptimizer.objective.disruption import AgentsAffected, MovedCount

from rlvr_scheduler.interfaces import (
    Codec,
    EvalResult,
    Evaluator,
    Metrics,
    Policy,
    Reward,
    RewardBreakdown,
    Task,
)


class BasicEvaluator(Evaluator):
    """Evaluates one completion per task. Built with the codec, the reward and its own reference."""

    def __init__(self, codec: Codec, reward: Reward, reference: str = "optimum") -> None:
        # Phase 1 only reports against the proven CP-SAT optimum. Reporting against best_known or a
        # bound needs extra decisions (e.g. improvement may exceed 1.0), which belong to Phase 2.
        if reference != "optimum":
            raise ValueError(
                f"evaluation reference {reference!r} is not supported in Phase 1 (only 'optimum'); "
                "other evaluation references are decided in Phase 2"
            )
        self.codec = codec
        self.reward = reward
        self.reference = reference

    def run(self, policy: Policy, tasks: list[Task]) -> EvalResult:
        """Ask `policy` for one answer per task, grade every answer, and summarize them as Metrics."""
        _check_tasks(tasks)
        texts = self._generate(policy, tasks)

        breakdowns: dict[str, RewardBreakdown] = {}
        completions: dict[str, str] = {}
        improvements: list[float] = []    # one per task; failures count as 0
        n_optimal = 0
        moved: list[float] = []           # one per VALID answer
        agents: list[float] = []          # one per VALID answer

        for task, text in zip(tasks, texts):
            breakdown = self.reward(task, text)
            breakdowns[task.id] = breakdown
            completions[task.id] = text

            if not _is_valid(breakdown):
                improvements.append(0.0)
                continue

            improvement = self._improvement(task, breakdown)
            improvements.append(improvement)
            if improvement >= 1.0:
                n_optimal += 1

            # Rebuild the revised schedule so the reoptimizer can count what changed.
            question = task.question
            revised = self.codec.apply(self.codec.decode(text, question), question)
            moved.append(MovedCount().evaluate(question, revised))
            agents.append(AgentsAffected().evaluate(question, revised))

        n = len(tasks)
        metrics = Metrics(
            policy=policy.name,
            n=n,
            parse_rate=sum(b.parsed for b in breakdowns.values()) / n,
            valid_rate=sum(_is_valid(b) for b in breakdowns.values()) / n,
            mean_improvement=sum(improvements) / n,       # raw, not clipped
            pct_optimal=n_optimal / n,
            noop_rate=sum(b.is_noop for b in breakdowns.values()) / n,
            mean_moved=_mean_or_none(moved),
            mean_agents_affected=_mean_or_none(agents),
        )
        return EvalResult(metrics=metrics, breakdowns=breakdowns, completions=completions)

    def _generate(self, policy: Policy, tasks: list[Task]) -> list[str]:
        """One generate call for all tasks. Returns one text per task, or raises if the policy is broken."""
        prompts = [self.codec.encode(t.question) for t in tasks]
        questions = [t.question for t in tasks]
        out = policy.generate(prompts, n=1, questions=questions)

        # A wrong shape means the policy itself is broken, not that it gave a bad answer.
        well_formed = (
            isinstance(out, list)
            and len(out) == len(tasks)
            and all(isinstance(x, list) and len(x) == 1 and isinstance(x[0], str) for x in out)
        )
        if not well_formed:
            raise RuntimeError(
                f"policy {policy.name!r} must return one list holding exactly one str per task "
                f"({len(tasks)} tasks), got {out!r}"
            )
        return [x[0] for x in out]

    def _improvement(self, task: Task, breakdown: RewardBreakdown) -> float:
        """Share of the possible gain this valid answer got, against the evaluator's reference (optimum).

        Recomputed from score_after instead of copying breakdown.improvement, because the breakdown's
        improvement is measured against the REWARD's reference, which may differ from ours.
        """
        before = task.answer.score_before
        opt = task.answer.score_opt
        after = breakdown.score_after
        # score_opt is a proven optimum, so no valid answer can beat it. If one does, the cache or
        # the validator is wrong, and every number in the table would be suspect.
        if after < opt:
            raise ValueError(
                f"task {task.id}: valid answer scores {after}, below the cached optimum {opt}; "
                "the cached optimum is wrong or the validator has a gap"
            )
        return (before - after) / (before - opt)


def _check_tasks(tasks: list[Task]) -> None:
    """Results are keyed by task id, so the list must be non-empty and its ids unique."""
    if not tasks:
        raise ValueError("tasks is empty: there is nothing to evaluate")
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids):
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"task ids must be unique, duplicated: {duplicates}")


def _is_valid(breakdown: RewardBreakdown) -> bool:
    """Valid = the text parsed and the reoptimizer's validator found no violations."""
    return breakdown.parsed and breakdown.n_violations == 0


def _mean_or_none(values: list[float]) -> float | None:
    """Plain mean, or None when there is nothing to average (no valid answers)."""
    return sum(values) / len(values) if values else None
