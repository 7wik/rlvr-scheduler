"""Build the exp 20 training data data/intraday-v3/{train-a,train-b}.jsonl (2,000 + 6,000 schedules) and its README.

    python scripts/make_dataset_v3.py time     # the first 100 seeds, then the projected total for the build
    python scripts/make_dataset_v3.py build    # all blocks (continues where it stopped), then merge
    python scripts/make_dataset_v3.py merge    # only the merge: train-a, train-b, README

Same generator, filters, CP-SAT settings and record format as v1/v2 (`make_fixtures.py`), except that hillclimb is
skipped (`hillclimb_score` is null): it is not needed for training. Several processes run at once, each on its own
block of seeds; every seed's result is appended as soon as it is known, so a stopped build continues. The merge sorts
by seed and keeps the first 8,000 that pass, so the result does not depend on which process was faster. Every
schedule is checked by fingerprint against all earlier splits (v1 train/val/test, v2 val; read for that check only).
"""
from __future__ import annotations

import collections
import hashlib
import json
import multiprocessing
import random
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from intraday_activity_reoptimizer.core.model import load_instance
from intraday_activity_reoptimizer.scorer import score
from intraday_activity_reoptimizer.solvers import get_optimizer
from intraday_activity_reoptimizer.validator import validate

from make_dataset import instance_key
from make_dataset_v2 import v1_keys
from make_fixtures import CPSAT_TIME_S, OBJECTIVE, REOPTIMIZER_COMMIT
from rlvr_scheduler.sources.intraday_factory import random_valid_instance

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "intraday-v3"
PARTS = OUT_DIR / "parts"                    # one file per block: one line per seed (record or skip reason)
FIRST_SEED, N_A, N_B = 100000, 2000, 6000
PROCS, BLOCK = 4, 3500                       # 14,000 seeds; v2 kept 70% of the seeds it walked
V2_VAL = ROOT / "data" / "intraday-v2" / "val.jsonl"
V2_VAL_SHA = "d07918ac2f46d9934b3956f2c2530f543ff3907ee0dc8c11ffdf308fd445d02d"


def solve(raw: dict) -> tuple[dict | None, str]:
    """make_fixtures.solve without hillclimb: (record without id/seed, '') or (None, reason it was skipped)."""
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
    acts = []                                # self-check: replaying the solution reproduces score_opt
    for a in inst.activities:
        if a.id in solution:
            s = datetime.fromisoformat(solution[a.id])
            a = replace(a, start=s, end=s + (a.end - a.start))
        acts.append(a)
    replay = replace(inst, activities=acts)
    assert validate(replay) == [] and score(replay).total == cp.score_after
    return {"instance": raw, "answer": {"score_before": before, "score_opt": cp.score_after, "solution": solution},
            "cpsat_status": cp.status, "hillclimb_score": None}, ""


def run_block(start: int, stop: int) -> None:
    """Walk seeds [start, stop), skipping those already in the block's file; append each result."""
    path = PARTS / f"seeds-{start}.jsonl"
    done = {json.loads(l)["seed"] for l in path.read_text().splitlines() if l.strip()} if path.exists() else set()
    with open(path, "a") as f:
        for seed in range(start, stop):
            if seed in done:
                continue
            raw, _ = random_valid_instance(random.Random(seed))
            rec, why = solve(raw)
            f.write(json.dumps({"seed": seed, "record": rec, "skip": why or None}, sort_keys=True) + "\n")
            f.flush()


def run_all(per_block: int) -> float:
    """PROCS processes, one per block, each walking its first `per_block` seeds. Returns seconds."""
    PARTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    procs = [multiprocessing.Process(target=run_block, args=(s, s + per_block))
             for s in range(FIRST_SEED, FIRST_SEED + PROCS * BLOCK, BLOCK)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
    return time.time() - t0


def merge() -> None:
    lines = {}
    for path in sorted(PARTS.glob("seeds-*.jsonl")):
        for l in path.read_text().splitlines():
            if l.strip():
                x = json.loads(l)
                lines[x["seed"]] = x
    kept, skipped, seed = [], collections.Counter(), FIRST_SEED
    while len(kept) < N_A + N_B:                     # seed order; every seed up to the last kept must be done
        if seed not in lines:
            sys.exit(f"seed {seed} is not done yet ({len(kept)} kept so far): run build again or add blocks")
        x = lines[seed]
        if x["record"] is None:
            skipped[x["skip"].split(" (")[0]] += 1
        else:
            kept.append({"id": f"train3-{len(kept):05d}", "seed": seed, **x["record"]})
        seed += 1
    last = seed - 1
    # Data hygiene: no repeat inside v3, nothing shared with any earlier split.
    assert hashlib.sha256(V2_VAL.read_bytes()).hexdigest() == V2_VAL_SHA, "val v2 changed"
    old = v1_keys() | {instance_key(json.loads(l)) for l in V2_VAL.read_text().splitlines() if l.strip()}
    keys = [instance_key(r) for r in kept]
    assert len(set(keys)) == len(keys), "duplicate schedule inside v3"
    assert not set(keys) & old, "v3 shares a schedule with an earlier split"
    files = {"train-a.jsonl": kept[:N_A], "train-b.jsonl": kept[N_A:]}
    shas = {}
    for name, recs in files.items():
        path = OUT_DIR / name
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in recs))
        shas[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    moves = collections.Counter(min(len(r["answer"]["solution"]), 5) for r in kept)
    write_readme(files, shas, last, skipped, moves)
    print(f"v3: {len(kept)} schedules, seeds {FIRST_SEED}..{last}, skipped {sum(skipped.values())}; sha256 {shas}")


def write_readme(files, shas, last, skipped, moves) -> None:
    ranges = {name: (recs[0]["seed"], recs[-1]["seed"]) for name, recs in files.items()}
    lines = [
        "# Training data v3: `intraday-v3` (exp 20)",
        "",
        "Frozen. Generated by `python scripts/make_dataset_v3.py build`; never edited by hand or regenerated.",
        "The `.jsonl` files are not committed (`.gitignore`); they are uploaded as a private Kaggle dataset.",
        "",
        "## How it was made",
        "",
        f"- reoptimizer commit: `{REOPTIMIZER_COMMIT}`",
        "- generator, filters, CP-SAT settings and record format: the same as v1 and v2"
        f" (`random_valid_instance(random.Random(seed))`; valid published schedule, CP-SAT OPTIMAL in {CPSAT_TIME_S:g} s"
        " with `build_objective(\"moved\", \"lexicographic\")`, score_before > score_opt)",
        "- **hillclimb skipped:** `hillclimb_score` is null (not needed for training)",
        f"- seeds: walked upwards from {FIRST_SEED} in {PROCS} parallel blocks of {BLOCK}; merged in seed order, the"
        f" first {N_A + N_B} that pass are kept (seeds {FIRST_SEED}..{last})",
        "- data hygiene: no schedule repeats inside v3 or appears in v1 train/val/test or v2 val (fingerprints)",
        "",
        "## Files",
        "",
        "| file | schedules | ids | seeds | sha256 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, recs in files.items():
        lines.append(f"| `{name}` | {len(recs)} | {recs[0]['id']}..{recs[-1]['id']} | "
                     f"{ranges[name][0]}..{ranges[name][1]} | `{shas[name]}` |")
    lines += ["", "Stages of exp 20: 2,000 = train-a; 4,000 = train-a + the first 2,000 of train-b; 8,000 = both.",
              "", "## Solver moves per schedule", "", "| moves | schedules |", "| --- | --- |"]
    lines += [f"| {'5+' if k == 5 else k} | {moves[k]} |" for k in sorted(moves)]
    lines += ["", "## Skipped seeds", "", "| reason | seeds |", "| --- | --- |"]
    lines += [f"| {why} | {n} |" for why, n in skipped.most_common()]
    lines.append("")
    (OUT_DIR / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if (OUT_DIR / "train-a.jsonl").exists():
        sys.exit(f"{OUT_DIR}/train-a.jsonl exists: v3 is frozen, refusing to rebuild")
    if cmd == "time":
        s = run_all(100 // PROCS)
        done = [json.loads(l) for p in PARTS.glob("seeds-*.jsonl") for l in p.read_text().splitlines() if l.strip()]
        rate = sum(x["record"] is not None for x in done) / len(done)
        need = (N_A + N_B) / rate                     # seeds to walk for 8,000 schedules
        print(f"TIMING: {len(done)} seeds in {s:.0f} s with {PROCS} processes ({s / len(done) * PROCS:.1f} s per seed per "
              f"process); {rate:.0%} pass -> about {need:.0f} seeds -> projected {s / len(done) * need / 3600:.2f} h")
    elif cmd == "build":
        print(f"build: {run_all(BLOCK) / 3600:.2f} h", flush=True)
        merge()
    elif cmd == "merge":
        merge()
    else:
        sys.exit(__doc__)
