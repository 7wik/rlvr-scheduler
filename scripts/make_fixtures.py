"""Build tests/fixtures/tiny_tasks.jsonl and its README. Run once by the main session.

    python scripts/make_fixtures.py

Every number written here comes from the reoptimizer (score, validate, cpsat, hillclimb) or, for
hand-01, from a case worked out on paper (and then checked against the reoptimizer).
Tests never import this file; they read the jsonl through tests/conftest.py.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

from intraday_activity_reoptimizer.core.model import load_instance
from intraday_activity_reoptimizer.objective import build_objective
from intraday_activity_reoptimizer.scorer import score
from intraday_activity_reoptimizer.solvers import get_optimizer
from intraday_activity_reoptimizer.validator import validate

from rlvr_scheduler.sources.intraday_factory import random_valid_instance

OUT_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures"
FIRST_SEED = 1000
N_SEEDED = 9
CPSAT_TIME_S = 10.0
HILLCLIMB_TIME_S = 60.0
REOPTIMIZER_COMMIT = "7bc0fe71b709b3614b8e05d6826992d676b9a094"
OBJECTIVE = build_objective("moved", "lexicographic")   # coverage first, then fewest moves


def hand_01() -> dict:
    """1 queue, 2 agents on 08:00-14:00 (6h -> exactly 1 break each), 15-min grid, reopt 08:30.

    Staffing: 2 required in every interval, except 0 required at 11:00.
    Published: both breaks at 09:00 -> at 09:00 productive 0, shortfall 2 -> penalty 2^2 = 4.
      Every other interval has both agents productive, so score_before = 4.
    Optimum: both breaks at 11:00 (demand 0 there, so no shortfall anywhere) -> score_opt = 0.
      It is the only zero schedule: a break anywhere else leaves 1 of 2 required -> penalty >= 1.
    """
    base = datetime.fromisoformat("2026-06-02T08:00:00-07:00")
    t = lambda h, m=0: (base.replace(hour=h, minute=m)).isoformat()
    staffing = []
    ts = base
    while ts < base.replace(hour=14):
        staffing.append({"ts": ts.isoformat(), "queue_id": "support",
                         "required_agents": 0 if ts.hour == 11 and ts.minute == 0 else 2})
        ts += timedelta(minutes=15)
    agents = [{"id": a, "queue_id": "support", "shift": {"start": t(8), "end": t(14)},
               "fixed_events": []} for a in ("a0", "a1")]
    flex = [{"id": f"{a}_b1", "agent_id": a, "activity_type": "break",
             "start": t(9), "end": t(9, 15)} for a in ("a0", "a1")]
    return {"metadata": {"interval_minutes": 15, "reoptimization_time": t(8, 30)},
            "queues": [{"id": "support", "understaffing_weight": 1}],
            "agents": agents, "published_flexible_activities": flex,
            "one_off_activity_requests": [], "staffing_requirements": staffing}


def solve(raw: dict) -> tuple[dict | None, str]:
    """Return (record without id/seed, '') or (None, reason it was skipped)."""
    inst = load_instance(raw)
    if validate(inst):
        return None, "published schedule invalid"
    before = score(inst).total
    cp = get_optimizer("cpsat").optimize(inst, OBJECTIVE, CPSAT_TIME_S)
    if cp.status != "OPTIMAL":
        return None, f"cpsat status {cp.status}"
    if not cp.score_after < before:
        return None, f"already optimal (score_before {before:g} == score_opt {cp.score_after:g})"
    revised = {a.id: a for a in cp.revised.activities}
    solution = {aid: revised[aid].start.isoformat() for aid in sorted(cp.moved)}

    # Self-check: replaying the solution with dataclasses.replace reproduces score_opt, no violations.
    acts = []
    for a in inst.activities:
        if a.id in solution:
            s = datetime.fromisoformat(solution[a.id])
            a = replace(a, start=s, end=s + (a.end - a.start))
        acts.append(a)
    replay = replace(inst, activities=acts)
    assert validate(replay) == [] and score(replay).total == cp.score_after

    hc = get_optimizer("hillclimb").optimize(inst, OBJECTIVE, HILLCLIMB_TIME_S)
    assert hc.status == "FEASIBLE" and cp.score_after <= hc.score_after <= before
    return {"instance": raw,
            "answer": {"score_before": before, "score_opt": cp.score_after, "solution": solution},
            "cpsat_status": cp.status,
            "hillclimb_score": hc.score_after}, ""


def main() -> None:
    records, skipped = [], []
    seed = FIRST_SEED
    while len(records) < N_SEEDED:
        raw, _ = random_valid_instance(random.Random(seed))
        rec, why = solve(raw)
        if rec is None:
            skipped.append((seed, why))
        else:
            records.append({"id": f"tiny-{len(records):02d}", "seed": seed, **rec})
        seed += 1

    rec, why = solve(hand_01())
    assert rec is not None, why
    assert rec["answer"]["score_before"] == 4.0 and rec["answer"]["score_opt"] == 0.0, rec["answer"]
    records.append({"id": "hand-01", "seed": None, **rec})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl = OUT_DIR / "tiny_tasks.jsonl"
    jsonl.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
    sha = hashlib.sha256(jsonl.read_bytes()).hexdigest()

    lines = [
        "# Shared test fixtures: `tiny_tasks.jsonl`",
        "",
        "Generated by `python scripts/make_fixtures.py`. Do not edit by hand; rerun the script instead.",
        "",
        f"- sha256 of `tiny_tasks.jsonl`: `{sha}`",
        f"- reoptimizer commit: `{REOPTIMIZER_COMMIT}`",
        "- generator: `rlvr_scheduler.sources.intraday_factory.random_valid_instance(random.Random(seed))`",
        f"- seeds walked: {FIRST_SEED}..{seed - 1}; kept the first {N_SEEDED} that pass the filters"
        " below. No selection on hillclimb.",
        "- filters (DESIGN.md): published schedule valid; CP-SAT status OPTIMAL within"
        f" {CPSAT_TIME_S:g} s; score_before > score_opt",
        "- objective: `build_objective(\"moved\", \"lexicographic\")` (coverage first, then fewest moves)",
        f"- hillclimb: same objective, {HILLCLIMB_TIME_S:g} s limit",
        "",
        "## Record format (one JSON object per line)",
        "",
        "- `id`, `seed` (null for hand-built)",
        "- `instance`: the schema dict, exactly as `load_instance` accepts it (the question)",
        "- `answer`: `score_before`, `score_opt`, `solution` (ONE optimal answer: activity id -> new"
        " ISO start, only moved activities)",
        "- `cpsat_status`, `hillclimb_score`",
        "",
        "## Tasks",
        "",
        "| id | seed | agents | queues | movable | score_before | score_opt | hillclimb | moves in solution |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in records:
        inst = load_instance(r["instance"])
        movable = sum(1 for a in inst.activities if inst.is_movable(a))
        a = r["answer"]
        lines.append(f"| {r['id']} | {r['seed']} | {len(inst.agents)} | {len(inst.queues)} | {movable} | "
                     f"{a['score_before']:g} | {a['score_opt']:g} | {r['hillclimb_score']:g} | "
                     f"{len(a['solution'])} |")
    lines += ["", "## Skipped seeds", ""]
    lines += [f"- {s}: {w}" for s, w in skipped] or ["- none"]
    lines += ["", "## hand-01 (worked out by hand)", "",
              "1 queue (weight 1), 2 agents on 08:00-14:00 (6h shift -> exactly 1 break each), 15-min grid,",
              "reoptimization at 08:30. 2 agents required in every interval except 0 at 11:00.",
              "Both breaks are published at 09:00, so at 09:00 nobody is productive: shortfall 2, penalty",
              "2^2 = 4, and every other interval is fully covered -> **score_before = 4**. Putting both breaks",
              "at 11:00 (zero demand) leaves no shortfall anywhere -> **score_opt = 0**. Any other break",
              "position leaves 1 of 2 required, so this is the only zero-cost schedule.", ""]
    (OUT_DIR / "README.md").write_text("\n".join(lines))
    print(f"wrote {len(records)} tasks, skipped {len(skipped)} seeds, sha256 {sha}")


if __name__ == "__main__":
    main()
