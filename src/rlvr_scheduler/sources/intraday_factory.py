"""
Random VALID intraday instances for Phase 1.

ORIGIN: copied from github.com/7wik/intraday-schedule-reoptimizer, file tests/instance_factory.py,
commit 7bc0fe71b709b3614b8e05d6826992d676b9a094 (the same commit as the installed
intraday-activity-reoptimizer package). That file lives in the repo's tests and is not installed,
so it is vendored here so it also works on Colab.

CHANGES from the original (everything else is unchanged):
  1. Agents per instance: randint(2, 6) -> randint(4, 6)       (DESIGN.md: ~4-6 agents)
  2. VIP queue removed: no "vip" queue and no VIP-cap logic    (DESIGN.md: v1 has no VIP queue)
  3. One-offs: unchanged, the original already emits none      (DESIGN.md: v1 has no one-offs)

What it varies: queue count (1-3) and weights, agent count, shift lengths (<5h no entitlement,
5-7h one break, >=7h two breaks + lunch), shift start times, the staffing curve, and the
reoptimization time. Entitlement activities are placed so the policies hold by construction;
anything that still trips the validator is resampled, so callers always receive an instance whose
published schedule is legal.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta

BASE = datetime.fromisoformat("2026-06-02T08:00:00-07:00")
QUEUE_NAMES = ["billing", "tier_2", "support"]


def _iso(dt: datetime) -> str:
    return dt.isoformat()


def _slot_between(rng: random.Random, lo: datetime, hi: datetime, step_min: int) -> datetime:
    """A grid-aligned time in [lo, hi] (caller guarantees lo <= hi)."""
    span = int((hi - lo).total_seconds() // 60) // step_min
    return lo + timedelta(minutes=step_min * rng.randint(0, max(0, span)))


def _act(aid: str, agent: str, kind: str, start: datetime, minutes: int) -> dict:
    return {"id": aid, "agent_id": agent, "activity_type": kind,
            "start": _iso(start), "end": _iso(start + timedelta(minutes=minutes))}


def random_instance_dict(rng: random.Random) -> dict:
    step = 15  # breaks are 15 min, so the grid must divide them
    queues, qids = [], []
    for i in range(rng.randint(1, 3)):
        queues.append({"id": QUEUE_NAMES[i], "understaffing_weight": rng.choice([1, 1.5, 2, 3])})
        qids.append(QUEUE_NAMES[i])
    # CHANGE 2: the original added a "vip" queue half the time here; removed.

    agents, flex = [], []
    for k in range(rng.randint(4, 6)):          # CHANGE 1: was randint(2, 6)
        qid = rng.choice(qids)                  # CHANGE 2: VIP-cap logic removed
        start = BASE + timedelta(hours=rng.randint(0, 3))
        hours = rng.choice([4, 6, 8])
        end = start + timedelta(hours=hours)
        aid = f"a{k}"
        agents.append({"id": aid, "queue_id": qid,
                       "shift": {"start": _iso(start), "end": _iso(end)}, "fixed_events": []})

        if hours >= 7:                          # 2 breaks + lunch
            lunch = _slot_between(rng, start + timedelta(hours=3),
                                  min(start + timedelta(hours=6), end - timedelta(minutes=30)), step)
            flex.append(_act(f"{aid}_lunch", aid, "lunch", lunch, 30))
            flex.append(_act(f"{aid}_b1", aid, "break",
                             _slot_between(rng, start, lunch - timedelta(minutes=45), step), 15))
            flex.append(_act(f"{aid}_b2", aid, "break",
                             _slot_between(rng, lunch + timedelta(minutes=60),
                                           end - timedelta(minutes=15), step), 15))
        elif hours >= 5:                        # 1 break, no lunch
            flex.append(_act(f"{aid}_b1", aid, "break",
                             _slot_between(rng, start, end - timedelta(minutes=15), step), 15))

    day_start = min(datetime.fromisoformat(a["shift"]["start"]) for a in agents)
    day_end = max(datetime.fromisoformat(a["shift"]["end"]) for a in agents)
    staffing = []
    for qid in qids:
        cap = sum(1 for a in agents if a["queue_id"] == qid)
        t = day_start
        while t < day_end:
            staffing.append({"ts": _iso(t), "queue_id": qid,
                             "required_agents": rng.randint(0, max(1, cap))})
            t += timedelta(minutes=step)

    reopt = _slot_between(rng, day_start, day_end - timedelta(minutes=step), step)
    return {"metadata": {"interval_minutes": step, "reoptimization_time": _iso(reopt)},
            "queues": queues, "agents": agents,
            "published_flexible_activities": flex,
            "one_off_activity_requests": [],    # CHANGE 3: none (as in the original)
            "staffing_requirements": staffing}


def random_valid_instance(rng: random.Random, tries: int = 40):
    """Return (dict, Instance) whose published schedule passes the validator."""
    from intraday_activity_reoptimizer.core.model import load_instance
    from intraday_activity_reoptimizer.validator import validate
    for _ in range(tries):
        data = random_instance_dict(rng)
        inst = load_instance(data)
        if not validate(inst):
            return data, inst
    raise RuntimeError("could not generate a valid random instance")
