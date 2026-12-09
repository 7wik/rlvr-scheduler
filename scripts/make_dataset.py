"""Build the frozen Phase 1 dataset data/intraday-v1/{train,val,test}.jsonl and its README.

    python scripts/make_dataset.py                      # first build: refuses if any split file exists
    python scripts/make_dataset.py --regenerate train   # owner-approved rebuild of one split only

With --regenerate, only the named split is rebuilt; the other files are read from disk and must be
byte-identical before and after (their sha256 is checked against the README).

Same record format, filters and solver settings as the test fixtures (it reuses `solve` from
make_fixtures.py), so every config can load these files through `{path}` splits and nothing is ever
regenerated. CP-SAT only; no torch needed. Refuses to overwrite existing files.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

from intraday_activity_reoptimizer.core.model import load_instance

from make_fixtures import CPSAT_TIME_S, HILLCLIMB_TIME_S, REOPTIMIZER_COMMIT, solve
from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.sources.intraday import _record_to_task
from rlvr_scheduler.sources.intraday_factory import random_valid_instance

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "intraday-v1"
# split -> (n, first seed). Seeds are walked upwards; at most 20·n tries each, so the ranges
# [seed, seed + 20·n) never overlap: train 10000-10999, val 20000-20199, test 30000-30999.
# train was 50 at first; the owner raised it to 500 before any training ("data: train 500"). Its seed
# range [10000, 20000) still ends where val's begins.
SPLITS = {"train": (500, 10000), "val": (10, 20000), "test": (50, 30000)}


def build_split(name: str, n: int, first_seed: int) -> tuple[list[dict], list[tuple[int, str]], int]:
    """Walk seeds from first_seed, keep the first n that pass the filters. Returns records, skips, last seed."""
    records, skipped = [], []
    seed = first_seed
    while len(records) < n:
        if seed >= first_seed + 20 * n:
            raise RuntimeError(f"{name}: only {len(records)} of {n} tasks in {20 * n} seeds")
        raw, _ = random_valid_instance(random.Random(seed))
        rec, why = solve(raw)
        if rec is None:
            skipped.append((seed, why))
        else:
            records.append({"id": f"{name}-{len(records):03d}", "seed": seed, **rec})
        seed += 1
    return records, skipped, seed - 1


def instance_key(rec: dict) -> str:
    """A fingerprint of the question, to check no instance appears in two splits."""
    return hashlib.sha256(json.dumps(rec["instance"], sort_keys=True).encode()).hexdigest()


def readme_shas() -> dict[str, str]:
    """The sha256 of each split as recorded in the current README."""
    shas = {}
    for line in (OUT_DIR / "README.md").read_text().splitlines():
        for name in SPLITS:
            if line.startswith(f"| `{name}.jsonl` |"):
                shas[name] = line.rstrip(" |").split("`")[-2]
    return shas


def load_split(name: str, first_seed: int) -> tuple[list[dict], list[tuple[int, str]], int]:
    """Read a kept split from disk. Its skipped seeds are the walked seeds with no record; their reasons
    are recomputed with the same filters (the skip decision doesn't depend on CP-SAT's randomness)."""
    path = OUT_DIR / f"{name}.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    last = max(r["seed"] for r in records)
    kept = {r["seed"] for r in records}
    skipped = []
    for seed in range(first_seed, last + 1):
        if seed not in kept:
            rec, why = solve(random_valid_instance(random.Random(seed))[0])
            assert rec is None, f"{name}: seed {seed} passes the filters but is not in the file"
            skipped.append((seed, why))
    return records, skipped, last


def main() -> None:
    regenerate = sys.argv[2] if len(sys.argv) == 3 and sys.argv[1] == "--regenerate" else None
    if regenerate is None and any((OUT_DIR / f"{s}.jsonl").exists() for s in SPLITS):
        sys.exit(f"{OUT_DIR} already has split files: the dataset is frozen, refusing to overwrite")
    if regenerate is not None and regenerate not in SPLITS:
        sys.exit(f"unknown split {regenerate!r}")
    before = readme_shas() if regenerate else {}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    codec = EditCodec()
    summary, all_keys = {}, {}
    for name, (n, first) in SPLITS.items():
        path = OUT_DIR / f"{name}.jsonl"
        if regenerate is None or name == regenerate:
            records, skipped, last = build_split(name, n, first)
            path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
        else:
            records, skipped, last = load_split(name, first)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if regenerate and name != regenerate:
            assert sha == before[name], f"{name}.jsonl changed: {sha} != README {before[name]}"
        for r in records:                                   # data hygiene: no question in two splits
            k = instance_key(r)
            assert k not in all_keys, f"{r['id']} duplicates {all_keys[k]}"
            all_keys[k] = r["id"]
        # Length stats in characters (token counts need the tokenizer: measured on Colab).
        prompts, targets = [], []
        for r in records:
            t = _record_to_task(r)
            prompts.append(len(codec.encode(t.question)))
            targets.append(len(codec.render(codec.diff(t.question, _apply(t)))))
        summary[name] = dict(n=len(records), first=first, last=last, skipped=skipped, records=records,
                             sha=sha, max_prompt=max(prompts), max_target=max(targets))
        print(f"{name}: {len(records)} tasks, seeds {first}..{last}, skipped {len(skipped)}, "
              f"max prompt {max(prompts)} chars, max target {max(targets)} chars, sha256 {sha[:12]}"
              + ("" if regenerate is None or name == regenerate else " (unchanged)"))
    write_readme(summary)


def _apply(task):
    """The CP-SAT solution applied to the question (durations kept), for the target-length stats."""
    from dataclasses import replace
    acts = [replace(a, start=task.answer.solution[a.id], end=task.answer.solution[a.id] + (a.end - a.start))
            if a.id in task.answer.solution else a for a in task.question.activities]
    return replace(task.question, activities=acts)


def write_readme(summary: dict) -> None:
    lines = [
        "# Phase 1 dataset: `intraday-v1`",
        "",
        "Frozen. Generated by `python scripts/make_dataset.py`; never edited by hand. Every config loads these",
        "files through `{path}` splits; nothing is regenerated at run time.",
        "",
        "History: first built with train n=50; train was regenerated once with n=500 (same seed start 10000)",
        "before any training, owner-approved (`data: train 500`). val and test were left byte-identical.",
        "",
        "**Rule: `test.jsonl` (intraday-test-v1) is evaluated only for the final table.** Never train, tune,",
        "pick checkpoints or debug on it. Use `val.jsonl` for checkpoint selection and tuning.",
        "",
        "## How it was made",
        "",
        f"- reoptimizer commit: `{REOPTIMIZER_COMMIT}`",
        "- generator: `rlvr_scheduler.sources.intraday_factory.random_valid_instance(random.Random(seed))`"
        " (4–6 agents, no VIP queue, no one-offs)",
        "- filters: published schedule valid; CP-SAT status OPTIMAL; score_before > score_opt."
        " Seeds are walked upwards and the first n that pass are kept. No selection on hillclimb.",
        f"- CP-SAT: `build_objective(\"moved\", \"lexicographic\")` (coverage first, then fewest moves),"
        f" {CPSAT_TIME_S:g} s limit. The solver is not seedable (8 workers), so `solution` is ONE optimal"
        " answer; `score_opt` is exact.",
        f"- hillclimb: same objective, {HILLCLIMB_TIME_S:g} s limit (converges in well under a second)",
        "- data hygiene: no instance appears in two splits (checked by fingerprint at generation)",
        "- record format: the same as `tests/fixtures/tiny_tasks.jsonl` (see its README)",
        "",
        "## Files",
        "",
        "| file | tasks | seeds walked | skipped | max prompt (chars) | max target (chars) | sha256 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, s in summary.items():
        lines.append(f"| `{name}.jsonl` | {s['n']} | {s['first']}..{s['last']} | {len(s['skipped'])} | "
                     f"{s['max_prompt']} | {s['max_target']} | `{s['sha']}` |")
    lines += ["", "Targets are the CP-SAT solutions rendered as MOVE lines plus END (`codec.render(codec.diff(...))`).",
              "Token counts need the tokenizer and are measured on Colab.", ""]
    for name, s in summary.items():
        lines += [f"## {name}", "",
                  "| id | seed | agents | queues | movable | score_before | score_opt | hillclimb | moves |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in s["records"]:
            inst = load_instance(r["instance"])
            movable = sum(1 for a in inst.activities if inst.is_movable(a))
            a = r["answer"]
            lines.append(f"| {r['id']} | {r['seed']} | {len(inst.agents)} | {len(inst.queues)} | {movable} | "
                         f"{a['score_before']:g} | {a['score_opt']:g} | {r['hillclimb_score']:g} | "
                         f"{len(a['solution'])} |")
        lines += ["", f"Skipped seeds ({len(s['skipped'])}):", ""]
        lines += [f"- {seed}: {why}" for seed, why in s["skipped"]] or ["- none"]
        lines.append("")
    (OUT_DIR / "README.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
