"""Experiment 13 (H2 + H3): sample many answers per task, then measure pass@k and the learning signal.

Two commands:

    python -m rlvr_scheduler.passk sample <config> [--limit N]     # GPU for HF models; appends samples.jsonl
    python -m rlvr_scheduler.passk report --samples sft=PATH --samples sft+rl=PATH \\
        --data train=PATH --data val=PATH [--out experiments/13-passk-h2-h3/summary.json]   # CPU
        [--compare NEW=BASE ...] [--experiment NAME]   # any pairs; default sft+rl - sft

Definitions and decision rules: experiments/13-passk-h2-h3/README.md. `sample` is resumable: tasks already in
samples.jsonl are skipped, so a crashed or timed-out Kaggle run continues where it stopped.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any

import yaml

from rlvr_scheduler.registry import build
from rlvr_scheduler.run import with_shared_settings

OUTCOMES = ("valid", "improved", "half", "optimal")
KS = (1, 4, 8, 16, 64)
GS = (4, 8, 16)
H2_MIN_U4_GAIN = 0.15      # README H2 rule
TOL = 1e-9                 # u16 - u4 is a difference of floats: 0.40 - 0.25 is 0.15000000000000002


# ---------------------------------------------------------------- pure functions
def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of k answers drawn from n (c of them good) is good: 1 - C(n-c,k)/C(n,k)."""
    if not 0 < k <= n:
        raise ValueError(f"k must be in 1..n, got k={k}, n={n}")
    if not 0 <= c <= n:
        raise ValueError(f"c must be in 0..n, got c={c}, n={n}")
    return 1.0 - comb(n - c, k) / comb(n, k)


def signal_share(rewards: list[float], G: int) -> float:
    """Share of groups of G independent answers whose rewards are not all equal (GRPO learns only from these)."""
    n = len(rewards)
    return 1.0 - sum((count / n) ** G for count in Counter(rewards).values())


def improvement_signal_share(p: float, G: int) -> float:
    """Share of groups of G answers holding at least one improving and one non-improving answer."""
    return 1.0 - p ** G - (1.0 - p) ** G


def bin_task(c: int, n: int) -> str:
    """never / sometimes / always, by how many of the n answers succeeded."""
    return "never" if c == 0 else "always" if c == n else "sometimes"


def succeeded(breakdown: dict, outcome: str) -> bool:
    """Did this answer reach the outcome? All four need a valid answer (parses, no violations)."""
    if outcome not in OUTCOMES:
        raise ValueError(f"unknown outcome {outcome!r}; expected one of {OUTCOMES}")
    valid = bool(breakdown["parsed"]) and breakdown["n_violations"] == 0
    if outcome == "valid" or not valid:
        return valid
    threshold = {"improved": 0.0, "half": 0.5, "optimal": 1.0}[outcome]
    i = breakdown["improvement"]
    return i > 0 if outcome == "improved" else i >= threshold


def best_of_n(breakdowns: list[dict]) -> float:
    """The best answer if a perfect judge picked one: improvement when valid, 0 for an invalid answer.
    Can be negative: if every answer is valid and makes things worse, the best of them is still worse."""
    return max(b["improvement"] if succeeded(b, "valid") else 0.0 for b in breakdowns)


def h2_verdict(u4: float, u16: float) -> str:
    """README H2 rule (judged on train, SFT)."""
    if u4 >= 0.5:
        return "not supported"
    return "supported" if u16 - u4 >= H2_MIN_U4_GAIN - TOL else "ability-limited"


def h3_verdict(pass1: float, pass64: float) -> str:
    """README H3 table (judged on val v2, SFT, "improved")."""
    if pass64 < 0.3:
        return "ability"
    if pass64 >= 0.6 and pass1 < 0.3:
        return "rl levers"
    return "both"


# ---------------------------------------------------------------- sample
def _sha256(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample(cfg: dict[str, Any], limit: int | None = None) -> int:
    """Sample n answers per task for every split in cfg['passk']['splits'], scoring each with the reward."""
    pk = cfg["passk"]
    splits: dict[str, int | None] = pk["splits"]
    source_splits = cfg["source"]["splits"]
    for split in splits:
        if split == "test":
            raise SystemExit("passk never samples a test split (test sets are evaluated once, at the end)")
        if split not in source_splits:
            raise SystemExit(f"split {split!r} is not defined in source.splits {sorted(source_splits)}")
        # Frozen-data rule: check every file before drawing a single sample.
        path = source_splits[split]["path"]
        if _sha256(path) != pk["sha256"][split]:
            raise SystemExit(f"{path} does not match the sha256 in the config; stopping before any sample")

    codec = build("codec", cfg["codec"])
    source = build("source", cfg["source"])
    reward = build("reward", cfg["reward"], codec=codec)

    todo = []
    for split, n_tasks in splits.items():
        tasks = sorted(source.load(split), key=lambda t: t.id)
        todo += [(split, t) for t in (tasks if n_tasks is None else tasks[:n_tasks])]

    out = Path(cfg["output_dir"]) / "samples.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["split"], r["task_id"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    todo = [(s, t) for s, t in todo if (s, t.id) not in done]
    remaining = len(todo)
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        print(f"nothing to do: {len(done)} tasks already in {out}")
        return 0

    # Long prompts x 64 copies don't fit a T4 at once: let PyTorch grow memory segments instead of fragmenting.
    import os
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    policy = build("policy", with_shared_settings("policy", cfg["policy"], cfg), codec=codec, reward=reward)
    n = pk["n"]
    # The n answers are drawn in n // chunk calls of `chunk` each, to fit GPU memory. HFPolicy resets its seed on
    # every call, so each call gets its own seed (seed, seed + 1, ...): otherwise every chunk would be identical.
    chunk = pk.get("chunk") or n
    if n % chunk:
        raise SystemExit(f"passk.n = {n} must be a multiple of passk.chunk = {chunk}")
    base_seed = getattr(policy, "seed", None)
    t0 = time.time()
    with open(out, "a") as f:
        for i, (split, task) in enumerate(todo, 1):
            prompt = codec.encode(task.question)
            completions, tokens = [], []
            for j in range(n // chunk):
                if base_seed is not None:
                    policy.seed = base_seed + j
                completions += policy.generate([prompt], n=chunk, questions=[task.question])[0]
                last = getattr(policy, "last_num_tokens", None)
                tokens = tokens + last[0] if last and tokens is not None else None
            rec = {"model": cfg["name"], "split": split, "task_id": task.id, "completions": completions,
                   "breakdowns": [dataclasses.asdict(reward(task, c)) for c in completions],
                   "num_tokens": tokens}
            f.write(json.dumps(rec) + "\n")
            f.flush()                      # a crash loses at most the task in progress
            print(f"[{i}/{len(todo)}] {split} {task.id}  {time.time() - t0:.0f}s", flush=True)
    per_task = (time.time() - t0) / len(todo)
    print(f"TIMING {cfg['name']}: {per_task:.1f} s per task; {remaining} tasks were left before this call "
          f"-> projected {per_task * remaining / 3600:.2f} GPU-hours for all of them")
    return 0


# ---------------------------------------------------------------- report
def _ci95(values: list[float]) -> list[float]:
    """95% percentile bootstrap interval of the mean (scipy), fixed seed."""
    import numpy as np
    from scipy.stats import bootstrap
    if len(set(values)) == 1:
        return [values[0], values[0]]
    res = bootstrap((np.array(values),), np.mean, n_resamples=10_000, method="percentile", random_state=0)
    return [float(res.confidence_interval.low), float(res.confidence_interval.high)]


def task_stats(rec: dict) -> dict:
    """Everything the report needs from one task's n answers."""
    bds = rec["breakdowns"]
    n = len(bds)
    counts = {o: sum(succeeded(b, o) for b in bds) for o in OUTCOMES}
    p = counts["improved"] / n
    fails = Counter("unparsed" if not b["parsed"] else "invalid" if b["n_violations"] else
                    "improved" if b["improvement"] > 0 else "same" if b["improvement"] == 0 else "worse"
                    for b in bds)
    return {"task_id": rec["task_id"], "n": n, "counts": counts,
            "pass": {o: {k: pass_at_k(n, counts[o], k) for k in KS if k <= n} for o in OUTCOMES},
            "bin": {o: bin_task(counts[o], n) for o in OUTCOMES},
            "s": {G: signal_share([b["total"] for b in bds], G) for G in GS},
            "u": {G: improvement_signal_share(p, G) for G in GS},
            "best_of_n": best_of_n(bds), "answers": dict(fails)}


def _mean(xs):
    return statistics.fmean(xs)


def summarize(stats: list[dict]) -> dict:
    """Means over tasks for one model on one split."""
    out = {"n_tasks": len(stats),
           "pass_at_k": {o: {k: _mean([s["pass"][o][k] for s in stats]) for k in stats[0]["pass"][o]}
                         for o in OUTCOMES},
           "bins": {o: dict(Counter(s["bin"][o] for s in stats)) for o in OUTCOMES},
           "any_signal_share": {G: _mean([s["s"][G] for s in stats]) for G in GS},
           "improvement_signal_share": {G: _mean([s["u"][G] for s in stats]) for G in GS},
           "best_of_n_mean_improvement": _mean([s["best_of_n"] for s in stats]),
           "answers": dict(sum((Counter(s["answers"]) for s in stats), Counter()))}
    return out


def _hillclimb(data_path: str) -> dict[str, float]:
    """Hillclimb's improvement per task, from the frozen data file (score_before, score_opt, hillclimb_score)."""
    out = {}
    for line in Path(data_path).read_text().splitlines():
        rec = json.loads(line) if line.strip() else None
        if rec and "instance" in rec:
            a = rec["answer"]
            out[rec["id"]] = (a["score_before"] - rec["hillclimb_score"]) / (a["score_before"] - a["score_opt"])
    return out


def _compare(by: dict, new: str, base: str) -> dict:
    """NEW - BASE per split, paired by task, with bootstrap CIs. Splits whose task sets differ are skipped."""
    out = {}
    for split in sorted({s for _, s in by}):
        a, b = by.get((new, split)), by.get((base, split))
        if not a or not b or set(a) != set(b):
            continue
        ids = sorted(a)
        comp = {}
        for o in OUTCOMES:
            for k in (1, 64):
                d = [a[t]["pass"][o][k] - b[t]["pass"][o][k] for t in ids]
                comp[f"pass@{k} {o}"] = {"mean": _mean(d), "ci95": _ci95(d)}
        d = [a[t]["u"][4] - b[t]["u"][4] for t in ids]
        comp["u_4"] = {"mean": _mean(d), "ci95": _ci95(d)}
        out[split] = comp
    return out


def report(samples: dict[str, str], data: dict[str, str], out_path: str,
           compare: list[tuple[str, str]] | None = None, experiment: str = "13-passk-h2-h3") -> dict:
    """compare: (NEW, BASE) pairs -> comparisons["NEW - BASE"][split]. None (exp 13): sft+rl - sft -> comparisons[split]."""
    by = {}   # (model, split) -> {task_id: stats}
    for model, path in samples.items():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                by.setdefault((model, rec["split"]), {})[rec["task_id"]] = task_stats(rec)

    for new, base in compare or []:
        if new not in samples or base not in samples:
            raise SystemExit(f"--compare {new}={base}: both models must be given with --samples")
    summary: dict[str, Any] = {"experiment": experiment, "models": {}, "comparisons": {}, "verdicts": {}}
    for (model, split), st in sorted(by.items()):
        summary["models"].setdefault(model, {})[split] = summarize(list(st.values()))
    for split, path in data.items():
        hc = _hillclimb(path)
        ids = {t for (m, s), st in by.items() if s == split for t in st}
        summary.setdefault("hillclimb_mean_improvement", {})[split] = _mean([hc[t] for t in sorted(ids)])

    # Paired differences with bootstrap CIs. Default (exp 13): SFT+RL - SFT, keyed by split only.
    if compare:
        for new, base in compare:
            summary["comparisons"][f"{new} - {base}"] = _compare(by, new, base)
    elif {"sft", "sft+rl"} <= set(samples):
        summary["comparisons"] = _compare(by, "sft+rl", "sft")

    sft = summary["models"].get("sft", {})
    if "train" in sft:
        u = sft["train"]["improvement_signal_share"]
        summary["verdicts"]["H2"] = {"u4": u[4], "u16": u[16], "verdict": h2_verdict(u[4], u[16]),
                                     "s4_consistency_check": sft["train"]["any_signal_share"][4]}
    if "val" in sft:
        p = sft["val"]["pass_at_k"]["improved"]
        summary["verdicts"]["H3"] = {"pass@1": p[1], "pass@64": p[64], "verdict": h3_verdict(p[1], p[64])}

    Path(out_path).write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# ---------------------------------------------------------------- CLI
def _pairs(items: list[str]) -> dict[str, str]:
    return dict(item.split("=", 1) for item in items)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m rlvr_scheduler.passk")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("config")
    s.add_argument("--limit", type=int, default=None)
    r = sub.add_parser("report")
    r.add_argument("--samples", action="append", required=True, help="MODEL=path/to/samples.jsonl")
    r.add_argument("--data", action="append", default=[], help="SPLIT=path/to/data.jsonl (for hillclimb)")
    r.add_argument("--out", default="experiments/13-passk-h2-h3/summary.json")
    r.add_argument("--compare", action="append", default=[], help="NEW=BASE: report NEW - BASE (repeatable)")
    r.add_argument("--experiment", default="13-passk-h2-h3", help="name written into summary.json")
    args = ap.parse_args(argv)
    if args.cmd == "sample":
        return sample(yaml.safe_load(open(args.config)), args.limit)
    compare = [tuple(c.split("=", 1)) for c in args.compare]
    summary = report(_pairs(args.samples), _pairs(args.data), args.out, compare or None, args.experiment)
    print(json.dumps(summary["verdicts"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
