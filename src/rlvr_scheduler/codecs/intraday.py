"""The intraday adapter: everything EditCodec needs to know about break/lunch schedules.

The generic parser in edit_codec.py knows nothing about agents, shifts or activities. It asks this
adapter for the task-specific answers: which ids exist, which may move, what the time grid is, whether
a move stays inside the shift, how to apply edits, how to diff a solver's answer, and the prompt text.
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

from intraday_activity_reoptimizer.core.model import Activity, Agent, Instance
from intraday_activity_reoptimizer.core.utils import TimeGrid
# `_productive` is private, but the owner approved importing it: the prompt's productive counts must
# use exactly the scorer's counting rule, so they can never disagree with the reward. A test pins it
# (the starred intervals in the prompt must equal score(q).shorts).
from intraday_activity_reoptimizer.scorer import _productive

from rlvr_scheduler.interfaces import Edit, Edits, Question

# Field names from tasks/intraday.yaml. Kept here because apply/diff must read and write them.
VERB, ID_FIELD, TIME_FIELD = "MOVE", "activity", "start"


# ---------------------------------------------------------------- small helpers
def hhmm(t: datetime) -> str:
    """Clock time as HH:MM."""
    return t.strftime("%H:%M")


def minutes(td: timedelta) -> int:
    """A duration in whole minutes."""
    return int(td.total_seconds() // 60)


def hours(td: timedelta) -> str:
    """A duration in hours, written without a trailing .0 (3h, not 3.0h)."""
    return f"{td.total_seconds() / 3600:g}h"


# ---------------------------------------------------------------- the adapter
class IntradayAdapter:
    """Task-specific hooks for the intraday MOVE schema."""

    # ---- Phase 1 assumptions (checked before encode and decode) ----
    def check(self, q: Question) -> None:
        """Raise ValueError if the instance breaks an assumption the codec relies on.

        1. One timezone offset: HH:MM is read in the reoptimization time's offset and printed in each
           datetime's own offset, so mixed offsets would make prompt, parser and SFT targets disagree.
        2. reoptimization_time and every shift edge on the placement grid: the solvers round these down
           to the grid, but the range check compares exactly, so off-grid data would look like a solver
           exploiting the shift check when it is really a data problem.
        """
        stamps = [q.reoptimization_time]
        for agent in q.agents.values():
            stamps += [agent.shift.start, agent.shift.end]
        stamps += [t for a in q.activities for t in (a.start, a.end)]
        stamps += [ts for ts, _, _ in q.staffing_requirements]
        offsets = {t.strftime("%z") for t in stamps}   # e.g. "-0700"
        if len(offsets) > 1:
            raise ValueError(f"Phase 1 assumption violated: more than one timezone offset {sorted(offsets)}")
        g = TimeGrid.from_instance(q)
        edges = [("reoptimization_time", q.reoptimization_time)]
        edges += [(f"{a.id} shift edge", t) for a in q.agents.values() for t in (a.shift.start, a.shift.end)]
        for name, t in edges:
            if (t - g.origin) % g.step != timedelta(0):
                raise ValueError(f"Phase 1 assumption violated: {name} {hhmm(t)} is off the "
                                 f"{minutes(g.step)} min grid")

    # ---- ids and times (used by the parser) ----
    def all_ids(self, q: Question) -> set[str]:
        """Every activity id in the question, movable or not (to tell unknown_id from not_movable)."""
        return {a.id for a in q.activities}

    def list_ids(self, q: Question, source: str) -> set[str]:
        """The ids a line may name, for the schema's `from:` value."""
        if source != "movable_activities":
            raise ValueError(f"unknown id source {source!r}")
        return {a.id for a in q.activities if q.is_movable(a)}

    def to_time(self, q: Question, hour: int, minute: int) -> datetime:
        """HH:MM read as clock time on the reoptimization date, in the instance's timezone.
        All Phase 1 instances fit inside one day, so the date never needs to be written."""
        return q.reoptimization_time.replace(hour=hour, minute=minute, second=0, microsecond=0)

    def on_grid(self, q: Question, t: datetime, grid: str) -> bool:
        """True if t sits on the placement grid, the same grid the solvers place activities on."""
        if grid != "placement":
            raise ValueError(f"unknown grid {grid!r}")
        g = TimeGrid.from_instance(q)
        return (t - g.origin) % g.step == timedelta(0)

    def in_range(self, q: Question, values: dict) -> bool:
        """The move must not start in the past and must stay inside the agent's shift.
        Why: the reoptimizer's validator never checks the shift, so without this a model could park
        a break after the shift ends and score better for free (a reward hack)."""
        act = self._activity(q, values[ID_FIELD])
        start = values[TIME_FIELD]
        end = start + (act.end - act.start)
        shift = q.agents[act.agent_id].shift
        return start >= q.reoptimization_time and shift.start <= start and end <= shift.end

    # ---- apply and diff ----
    def apply(self, edits: Edits, q: Question) -> Instance:
        """A new Instance with the moved activities shifted, durations kept. The question is untouched.

        Note: only the activities list is new. The returned Instance shares `agents`, `queues`,
        `staffing_requirements` and `one_off_requests` with the question, so never mutate those on the
        result (that would silently change the question and every later reward on it).
        Apply trusts its edits: always decode first (decode does the movable, grid and range checks)."""
        new_start = {e.values[ID_FIELD]: e.values[TIME_FIELD] for e in edits.items}
        unknown = set(new_start) - self.all_ids(q)
        if unknown:
            raise ValueError(f"apply got ids not in the question: {sorted(unknown)}")
        acts = []
        for a in q.activities:
            if a.id in new_start:
                s = new_start[a.id]
                a = replace(a, start=s, end=s + (a.end - a.start))
            acts.append(a)
        return replace(q, activities=acts)

    def diff(self, q: Question, revised: Instance) -> Edits:
        """A solver's revised schedule as MOVE edits, one per movable activity whose start changed.
        Raises ValueError for any change MOVE can't express, rather than silently dropping it."""
        before = {a.id: a for a in q.activities}
        after = {a.id: a for a in revised.activities}
        if set(before) != set(after):
            raise ValueError(f"activities added or removed: {sorted(set(before) ^ set(after))}")
        items = []
        for aid in sorted(before):
            a, r = before[aid], after[aid]
            if r == a:
                continue
            if not q.is_movable(a):
                raise ValueError(f"{aid} is not movable but was changed")
            # Only start/end may change, and only together (same duration).
            if replace(a, start=r.start, end=r.start + (a.end - a.start)) != r:
                raise ValueError(f"{aid} changed in a way MOVE can't express")
            items.append(Edit(VERB, {ID_FIELD: aid, TIME_FIELD: r.start}))
        return Edits(tuple(items))

    def _activity(self, q: Question, aid: str) -> Activity:
        """Look up one activity by id."""
        return next(a for a in q.activities if a.id == aid)

    # ---- the prompt ----
    def encode(self, q: Question) -> str:
        """The prompt: header, rules, staffing curves, agents, answer format. Same question, same text."""
        sections = [self._header(q), self._rules(q), self._queues(q), self._agents(q),
                    'Answer with one line per move, "MOVE <id> <HH:MM>", then END. '
                    "Unlisted activities stay as they are."]
        return "\n\n".join(sections)

    def _header(self, q: Question) -> str:
        """Reoptimization time, staffing interval and placement grid."""
        step = minutes(TimeGrid.from_instance(q).step)
        return (f"Reoptimization at {hhmm(q.reoptimization_time)}. "
                f"Staffing interval: {q.interval_minutes} min. Start times on a {step} min grid. "
                "Move breaks/lunches that have not started to reduce understaffing.")

    def _rules(self, q: Question) -> str:
        """Policy rules, built from the question's own policy values (the ones validate() enforces)."""
        return "\n".join([
            "Rules:",
            f"- Breaks are {q.break_minutes} min, lunches {q.lunch_minutes} min; keep each activity's duration.",
            f"- Lunch starts {hours(q.lunch_earliest)}-{hours(q.lunch_latest)} after shift start.",
            "- 2-break agents: one break before lunch, one after.",
            f"- At least {minutes(q.min_gap)} min between an agent's breaks/lunch.",
            "- No overlap with fixed events. Stay inside the shift. Only listed movable ids may move.",
            # The scorer's formula (score().total), so the model knows what "better" means. A test checks
            # it against score() on hand-01. Changing the prompt later means retraining, so keep it stable.
            "- Cost = sum over intervals of weight × shortage²; lower is better.",
        ])

    def _queues(self, q: Question) -> str:
        """One line per queue: the full staffing curve from the reoptimization time on."""
        lines = ["Queues (weight; from now, required/productive per interval, * = short):"]
        for qid in sorted(q.queues):
            cells = []
            for ts, rq_id, required in sorted(q.staffing_requirements):
                if rq_id != qid or ts < q.reoptimization_time:
                    continue
                prod = _productive(q, qid, ts)
                cells.append(f"{hhmm(ts)} {required}/{prod}{'*' if prod < required else ''}")
            lines.append(f"{qid} w={q.queues[qid].understaffing_weight:g}: " + " ".join(cells))
        return "\n".join(lines)

    def _agents(self, q: Question) -> str:
        """One line per agent: queue, shift, fixed events, done activities, then movable ones last."""
        lines = ["Agents:"]
        for aid in sorted(q.agents):
            lines.append(self._agent_line(q, q.agents[aid]))
        return "\n".join(lines)

    def _agent_line(self, q: Question, agent: Agent) -> str:
        """e.g. 'a0 billing 08:00-16:00 | fixed: - | done: a0_b1 break 09:15 | movable: a0_b2 break 15:00(15)'."""
        acts = sorted(q.activities_for(agent.id), key=lambda a: (a.start, a.id))
        fixed = [f"{a.id} {a.activity_type} {hhmm(a.start)}-{hhmm(a.end)}" for a in acts if a.fixed]
        # Started activities can't move, but still count for the spacing rule, so they are shown.
        done = [f"{a.id} {a.activity_type} {hhmm(a.start)}" for a in acts
                if not a.fixed and not q.is_movable(a)]
        movable = [f"{a.id} {a.activity_type} {hhmm(a.start)}({minutes(a.end - a.start)})"
                   for a in acts if q.is_movable(a)]
        shift = f"{hhmm(agent.shift.start)}-{hhmm(agent.shift.end)}"
        return (f"{agent.id} {agent.queue_id} {shift} | fixed: {' '.join(fixed) or '-'}"
                f" | done: {' '.join(done) or '-'} | movable: {' '.join(movable) or '-'}")
