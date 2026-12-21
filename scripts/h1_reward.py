"""Experiment 12 (H1): does the reward pay validity more than coverage? Post hoc, CPU only.

Splits every saved reward into a validity part v and an improvement part q (reward = v + q), compares
SFT+RL with SFT, and applies the decision rule in experiments/12-h1-reward/README.md. Also scores every
single-move answer on each test-v1 instance (observation 4). No model is run.

    python scripts/h1_reward.py      # writes experiments/12-h1-reward/summary.json and observations.md
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from intraday_activity_reoptimizer.core.model import load_instance

from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.interfaces import AnswerKey, ParseError, Task
from rlvr_scheduler.rewards.tiered import TieredReward

sys.path.insert(0, str(Path(__file__).resolve().parent))
from post_hoc_analysis import outcome  # noqa: E402  same outcome bins as the Phase 1 post hoc report

ROOT = Path(__file__).resolve().parents[1]
TASKS_JSONL = ROOT / "docs/reports/final/tasks.jsonl"
TEST_JSONL = ROOT / "data/intraday-v1/test.jsonl"
TEST_SHA256 = "de9118c8e04f2822bef282b4bc73dd2e0cedd96fec367d274aa27d99b3602537"  # data/intraday-v1/README.md
OUT_DIR = ROOT / "experiments/12-h1-reward"
A, B = "sft+rl", "sft-only"
BINS = ["optimal", "better", "same", "worse", "invalid", "unparsed", "no-op"]

# Tier values of the TieredReward used in Phase 1 (rewards/tiered.py defaults).
UNPARSED_V, INVALID_V, FLOOR, CEILING = -1.0, -0.5, -0.4, 1.0


# ---------------------------------------------------------------- the reward split
def split(breakdown: dict) -> tuple[float, float]:
    """(v, q): v is the validity part (-1 unparsed, -0.5 invalid, 0 valid); q the clipped improvement if valid."""
    if not breakdown["parsed"]:
        return UNPARSED_V, 0.0
    if breakdown["n_violations"]:
        return INVALID_V, 0.0
    return 0.0, min(CEILING, max(FLOOR, breakdown["improvement"]))


def _per_task_diffs(rows_a: list[dict], rows_b: list[dict]) -> tuple[list[str], list[float], list[float]]:
    """Task ids, and per task (a - b) of v and of q, paired by task_id."""
    a = {r["task_id"]: r for r in rows_a}
    b = {r["task_id"]: r for r in rows_b}
    if set(a) != set(b):
        raise ValueError(f"task ids differ: {sorted(set(a) ^ set(b))}")
    ids = sorted(a)
    dv, dq = [], []
    for t in ids:
        (va, qa), (vb, qb) = split(a[t]["breakdown"]), split(b[t]["breakdown"])
        dv.append(va - vb)
        dq.append(qa - qb)
    return ids, dv, dq


def reward_gap(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Mean reward gap a - b over tasks, and its two parts: delta = dv + dq."""
    _, dv, dq = _per_task_diffs(rows_a, rows_b)
    return {"delta": statistics.fmean(v + q for v, q in zip(dv, dq)),
            "dv": statistics.fmean(dv), "dq": statistics.fmean(dq)}


def verdict(delta: float, dv: float, dq: float) -> str:
    """The pre-registered rule (README): judged on the share of the gain, no minimum size."""
    if delta <= 0:
        return "inconclusive"
    return "supported" if dv > dq else "not supported"


# ---------------------------------------------------------------- observation 4: single moves
def single_move_texts(task: Task) -> list[str]:
    """Every one-line answer 'MOVE <id> <HH:MM>' + END that the codec accepts and that changes something.

    Times walk the placement grid from the reoptimization time to the end of that day; the codec's own
    decode decides which are legal (in shift, not in the past). A move to the current start is left out:
    it changes nothing, so it is END, not a move."""
    q = task.question
    codec = EditCodec()
    end_of_day = q.reoptimization_time.replace(hour=0, minute=0) + timedelta(days=1)
    texts = []
    for act in q.activities:
        if not q.is_movable(act):
            continue
        t = q.reoptimization_time
        while t < end_of_day:
            if t != act.start:
                text = f"MOVE {act.id} {t.strftime('%H:%M')}\nEND"
                if not isinstance(codec.decode(text, q), ParseError):
                    texts.append(text)
            t += timedelta(minutes=q.interval_minutes)
    return texts


def best_single_move(task: Task, reward: TieredReward) -> dict:
    """The best reward any single move earns, and how many single moves are legal, valid and improving."""
    best_reward, best_text, n_valid, n_improving = None, None, 0, 0
    texts = single_move_texts(task)
    for text in texts:
        b = reward(task, text)
        if b.n_violations == 0:
            n_valid += 1
            n_improving += b.improvement > 0
        if best_reward is None or b.total > best_reward:
            best_reward, best_text = b.total, text
    return {"best_reward": best_reward, "best_text": best_text, "n_legal": len(texts),
            "n_valid": n_valid, "n_improving": n_improving}


# ---------------------------------------------------------------- the run
def ci95(values: list[float]) -> list[float]:
    """95% percentile bootstrap interval of the mean (scipy), fixed seed so the numbers repeat."""
    from scipy.stats import bootstrap   # imported here: only the run needs scipy, not the tests
    res = bootstrap((np.array(values),), np.mean, n_resamples=10_000, method="percentile", random_state=0)
    return [float(res.confidence_interval.low), float(res.confidence_interval.high)]


def load_test_tasks() -> list[Task]:
    data = TEST_JSONL.read_bytes()
    if hashlib.sha256(data).hexdigest() != TEST_SHA256:
        raise SystemExit("data/intraday-v1/test.jsonl does not match the sha256 in its README; stopping")
    tasks = []
    for line in data.decode().splitlines():
        rec = json.loads(line) if line.strip() else None
        if not rec or "instance" not in rec:
            continue
        a = rec["answer"]
        answer = AnswerKey(score_before=a["score_before"], score_opt=a["score_opt"],
                           solution={k: datetime.fromisoformat(v) for k, v in a["solution"].items()})
        tasks.append(Task(id=rec["id"], question=load_instance(rec["instance"]), answer=answer))
    return tasks


def main() -> None:
    rows = defaultdict(dict)
    for line in open(TASKS_JSONL):
        r = json.loads(line)
        rows[r["row"]][r["task_id"]] = r
    ids = sorted(rows["cpsat"])
    n = len(ids)

    # every stored reward must split exactly
    for name in rows:
        for r in rows[name].values():
            v, q = split(r["breakdown"])
            assert v + q == r["breakdown"]["total"], (name, r["task_id"])

    # 1. reward per outcome bin, and bin transitions
    bins = {}
    for name in (B, A):
        by_bin = defaultdict(list)
        for t in ids:
            r = rows[name][t]
            by_bin[outcome(r)].append(r["breakdown"]["total"])
        bins[name] = {k: {"n": len(by_bin[k]), "mean_reward": statistics.fmean(by_bin[k]) if by_bin[k] else None,
                          "total_reward": sum(by_bin[k])} for k in BINS}
    moves = Counter(f"{outcome(rows[B][t])} -> {outcome(rows[A][t])}" for t in ids)

    # 2. reward split + verdict
    _, dv, dq = _per_task_diffs(list(rows[A].values()), list(rows[B].values()))
    gap = reward_gap(list(rows[A].values()), list(rows[B].values()))
    split_out = {**gap, "delta_ci95": ci95([v + q for v, q in zip(dv, dq)]),
                 "dv_ci95": ci95(dv), "dq_ci95": ci95(dq),
                 "mean_reward": {name: statistics.fmean(rows[name][t]["breakdown"]["total"] for t in ids)
                                 for name in (B, A)},
                 "verdict": verdict(gap["delta"], gap["dv"], gap["dq"])}

    # 3. prize vs shortcut from saved answers
    prize = []
    for t in ids:
        entry = {"task_id": t, "best_valid_minus_end": rows["cpsat"][t]["breakdown"]["total"]
                 - rows["noop"][t]["breakdown"]["total"]}
        for name in (B, A, "hillclimb"):
            v, q = split(rows[name][t]["breakdown"])
            entry[name] = q if v == 0 else None          # reward earned when valid, else None
        prize.append(entry)

    def valid_q(name):
        return [p[name] for p in prize if p[name] is not None]

    prize_summary = {"best_valid_minus_end": sorted({p["best_valid_minus_end"] for p in prize}),
                     "end_minus_invalid": 0.0 - INVALID_V}
    for name in (B, A, "hillclimb"):
        qs = valid_q(name)
        prize_summary[name] = {"n_valid": len(qs), "mean_reward_when_valid": statistics.fmean(qs),
                               "median_reward_when_valid": statistics.median(qs),
                               "n_valid_above_0.5": sum(x > 0.5 for x in qs),
                               "n_valid_above_0": sum(x > 0 for x in qs)}

    # 4. best single move per test-v1 instance
    reward = TieredReward(EditCodec(), reference="optimum")
    single = [{"task_id": task.id, **best_single_move(task, reward)} for task in load_test_tasks()]
    assert sorted(s["task_id"] for s in single) == ids
    best = [s["best_reward"] for s in single if s["best_reward"] is not None]
    single_summary = {"n_tasks": len(single), "n_tasks_without_legal_move": sum(s["best_reward"] is None for s in single),
                      "best_reward_mean": statistics.fmean(best), "best_reward_median": statistics.median(best),
                      "best_reward_min": min(best), "best_reward_max": max(best),
                      "n_tasks_best_above_0.5": sum(x > 0.5 for x in best),
                      "n_tasks_best_eq_1": sum(x == 1.0 for x in best),
                      "share_of_legal_moves_improving": sum(s["n_improving"] for s in single)
                      / sum(s["n_legal"] for s in single)}

    # 5. coverage (added after the first results, owner-approved): the score in effect per task, where a
    # broken answer leaves the published schedule in place. Lower is better.
    before = {t: rows["noop"][t]["breakdown"]["score_after"] for t in ids}
    opt = {t: rows["cpsat"][t]["breakdown"]["score_after"] for t in ids}
    total_gap = sum(before[t] - opt[t] for t in ids)

    def in_effect(name, t):
        v, _ = split(rows[name][t]["breakdown"])
        return rows[name][t]["breakdown"]["score_after"] if v == 0 else before[t]

    coverage = {}
    for name in ("noop", B, A, "hillclimb", "cpsat"):
        s = {t: in_effect(name, t) for t in ids}
        coverage[name] = {"total_score": sum(s.values()),
                          "share_of_gap_closed": sum(before[t] - s[t] for t in ids) / total_gap,
                          "n_improved": sum(s[t] < before[t] for t in ids),
                          "n_unchanged": sum(s[t] == before[t] for t in ids),
                          "n_worse": sum(s[t] > before[t] for t in ids)}
    coverage["head_to_head"] = {f"{A} better": sum(in_effect(A, t) < in_effect(B, t) for t in ids),
                                "tie": sum(in_effect(A, t) == in_effect(B, t) for t in ids),
                                f"{B} better": sum(in_effect(A, t) > in_effect(B, t) for t in ids)}

    summary = {"experiment": "12-h1-reward", "post_hoc": True, "n_tasks": n, "rows": [B, A],
               "source": str(TASKS_JSONL.relative_to(ROOT)),
               "decision_rule": "supported iff delta > 0 and dv > dq; not supported iff delta > 0 and dv <= dq; "
                                "else inconclusive",
               "obs1_reward_by_bin": bins, "obs1_bin_moves": dict(moves.most_common()),
               "obs2_reward_split": split_out,
               "obs3_prize_vs_shortcut": {"summary": prize_summary, "per_task": prize},
               "obs4_best_single_move": {"summary": single_summary, "per_task": single},
               "obs5_coverage": coverage}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("obs1_reward_by_bin", "obs1_bin_moves", "obs2_reward_split")}, indent=2))
    print(json.dumps(prize_summary, indent=2))
    print(json.dumps(single_summary, indent=2))
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
