"""Experiment 14: the skill check. Which step of finding a good move can the 0.5B model not learn?

Six skill questions (P1-P6) use the normal task prompt with its last line (the MOVE instruction) replaced by the
question. For each skill a fresh LoRA on base Qwen2.5-0.5B is trained on one question per v1 train task (Phase 1
SFT recipe, epoch 3 kept) and tested greedily on one question per val v2 task. Answer keys come only from the
reoptimizer's own code: `_productive` (the scorer's count of working staff), the codec's decode/apply and the
tiered reward (validator + scorer). Setup and reading rule: experiments/14-skill-check/README.md.

    python -m rlvr_scheduler.skillcheck run <config> [--timing]     # GPU: train + test each skill
    python -m rlvr_scheduler.skillcheck report <config> --pred-dir DIR [--out ...summary.json]   # CPU

Everything above `run` needs no torch, so questions and grading run on the Mac.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from intraday_activity_reoptimizer.scorer import _productive

from rlvr_scheduler.codecs.edit_codec import EditCodec
from rlvr_scheduler.codecs.intraday import IntradayAdapter, hhmm
from rlvr_scheduler.interfaces import ParseError, Task
from rlvr_scheduler.rewards.tiered import TieredReward
from rlvr_scheduler.sources.intraday import _record_to_task

SKILLS = ["P1", "P2", "P3", "P4", "P5", "P6"]
CODEC = EditCodec()
ADAPTER = IntradayAdapter()
REWARD = TieredReward(codec=CODEC, reference="optimum")


# ---------------------------------------------------------------- data
def load_tasks(path: str, sha256: str) -> list[Task]:
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit(f"{path} does not match its sha256 {sha256[:8]}...: stopping")
    if "test" in Path(path).name:
        raise SystemExit("the skill check never reads a test split")
    recs = [json.loads(line) for line in data.decode().splitlines() if line.strip()]
    return sorted((_record_to_task(r) for r in recs if "instance" in r), key=lambda t: t.id)


# ---------------------------------------------------------------- small helpers on one question
def slots(q, qid: str) -> list[tuple[datetime, int]]:
    """(slot start, required) of queue qid from the reoptimization time on, in time order."""
    return sorted((ts, req) for ts, rq, req in q.staffing_requirements if rq == qid and ts >= q.reoptimization_time)


def covers(q, act, qid: str, ts: datetime) -> bool:
    """True if `act` takes someone off queue qid at ts: removing it raises the scorer's productive count."""
    without = dataclasses.replace(q, activities=[a for a in q.activities if a.id != act.id])
    return _productive(without, qid, ts) > _productive(q, qid, ts)


def movable(q) -> list:
    return sorted((a for a in q.activities if q.is_movable(a)), key=lambda a: a.id)


def single_moves(q, act) -> list[datetime]:
    """Every start the codec accepts for `act` alone (in shift, on grid, not past), except its current start.
    Same enumeration as scripts/h1_reward.py single_move_texts."""
    end_of_day = q.reoptimization_time.replace(hour=0, minute=0) + timedelta(days=1)
    t, out = q.reoptimization_time, []
    while t < end_of_day:
        if t != act.start and not isinstance(CODEC.decode(move_text(act.id, t), q), ParseError):
            out.append(t)
        t += timedelta(minutes=q.interval_minutes)
    return out


def move_text(aid: str, t: datetime) -> str:
    return f"MOVE {aid} {hhmm(t)}\nEND"


def move_outcomes(task: Task, act) -> list[tuple[datetime, float]]:
    """(start, score after) for every VALID single move of act that strictly improves the schedule."""
    out = []
    for t in single_moves(task.question, act):
        b = REWARD(task, move_text(act.id, t))
        if b.n_violations == 0 and b.improvement is not None and b.improvement > 0:
            out.append((t, b.score_after))
    return out


def prompt(q, question: str) -> str:
    """The task prompt with the MOVE instruction replaced by the skill question."""
    return "\n\n".join([ADAPTER._header(q), ADAPTER._rules(q), ADAPTER._queues(q), ADAPTER._agents(q), question])


def queue_of(q, act) -> str:
    return q.agents[act.agent_id].queue_id


# ---------------------------------------------------------------- the six skills
def make_question(task: Task, skill: str) -> dict | None:
    """One question for this task and skill: {prompt, target, grading info}. None if the task has no
    eligible question (P5/P6 without a strictly improving move)."""
    q = task.question
    rng = random.Random(f"{task.id}/{skill}")
    qid = rng.choice(sorted(q.queues))
    rec: dict[str, Any] = {"task_id": task.id, "skill": skill}

    if skill == "P1":
        short = [hhmm(ts) for ts, req in slots(q, qid) if _productive(q, qid, ts) < req]
        rec["target"] = " ".join(short) or "none"
        text = (f"Question: which intervals of queue {qid} are short (productive below required)? Answer with "
                'their start times separated by spaces, e.g. "09:15 09:30", or "none".')

    elif skill == "P2":
        options = []
        for qq in sorted(q.queues):
            for ts, _ in slots(q, qq):
                cov = [a.id for a in movable(q) if covers(q, a, qq, ts)]
                if cov:
                    options.append((qq, ts, cov))
        qid, ts, cov = rng.choice(options)
        rec.update(target=" ".join(sorted(cov)), queue=qid,
                   baseline=rng.choice(sorted(a.id for a in movable(q) if queue_of(q, a) == qid)))
        text = (f"Question: which movable activities take an agent of queue {qid} off the floor in the interval "
                f'starting {hhmm(ts)}? Answer with their ids separated by spaces, e.g. "a0_b2 a2_b2".')

    elif skill == "P3":
        ts, req = rng.choice(slots(q, qid))
        d = _productive(q, qid, ts) - req
        rec["target"] = f"{d:+d}" if d else "0"
        text = (f"Question: in queue {qid}, how many agents are spare or missing in the interval starting "
                f'{hhmm(ts)} (productive minus required)? Answer with a signed number, e.g. "+1", "0" or "-3".')

    elif skill == "P4":
        act = rng.choice([a for a in movable(q) if single_moves(q, a)])
        t = rng.choice(single_moves(q, act))
        qid = queue_of(q, act)
        after = CODEC.apply(CODEC.decode(move_text(act.id, t), q), q)
        length = act.end - act.start
        step = timedelta(minutes=q.interval_minutes)
        touched = [(ts, req) for ts, req in slots(q, qid)
                   if (ts < act.end and ts + step > act.start) or (ts < t + length and ts + step > t)]
        rec["target"] = ", ".join(f"{hhmm(ts)} {req}/{_productive(after, qid, ts)}" for ts, req in touched)
        rec["baseline"] = ", ".join(f"{hhmm(ts)} {req}/{_productive(q, qid, ts)}" for ts, req in touched)
        names = ", ".join(hhmm(ts) for ts, _ in touched)
        text = (f"Question: if {act.id} moves to {hhmm(t)} and nothing else changes, what are required/productive "
                f'in queue {qid} at {names}? Answer like "17:15 1/1, 17:45 4/2".')

    elif skill == "P5":
        best = {a.id: move_outcomes(task, a) for a in movable(q)}
        eligible = [aid for aid, o in best.items() if o]
        if not eligible:
            return None
        aid = rng.choice(eligible)
        score = min(s for _, s in best[aid])
        act = next(a for a in movable(q) if a.id == aid)
        rec.update(target=hhmm(min(t for t, s in best[aid] if s == score)), activity=aid, best_score=score,
                   baseline=hhmm(rng.choice(single_moves(q, act))))
        text = (f"Question: what is the best new start time for {aid}, moving only that activity? "
                'Answer with one time, e.g. "17:15".')

    elif skill == "P6":
        outcomes = {a.id: move_outcomes(task, a) for a in movable(q)}
        eligible = sorted(aid for aid, o in outcomes.items() if o)
        if not eligible:
            return None
        # target: the activity of the best single move overall (lowest score, then earliest time, then id)
        rec.update(target=min((s, t, aid) for aid in eligible for t, s in outcomes[aid])[2], eligible=eligible,
                   baseline=rng.choice([a.id for a in movable(q)]))
        text = ("Question: name one movable activity that a single move (that activity only) can improve, "
                'i.e. lower the cost while keeping every rule. Answer with its id, e.g. "a1_b2".')
    else:
        raise ValueError(skill)

    rec["prompt"] = prompt(q, text)
    return rec


def build(tasks: list[Task], skill: str) -> list[dict]:
    return [r for r in (make_question(t, skill) for t in tasks) if r is not None]


# ---------------------------------------------------------------- grading
def _first_line(text: str) -> str:
    return text.strip().splitlines()[0].strip() if text.strip() else ""


def correct(rec: dict, answer: str, task: Task) -> bool:
    a = _first_line(answer)
    skill = rec["skill"]
    if skill in ("P1", "P2"):
        return set(a.split()) == set(rec["target"].split())
    if skill in ("P3", "P4"):
        return " ".join(a.split()) == rec["target"]
    if skill == "P5":
        try:
            hh, mm = a.split(":")
            t = ADAPTER.to_time(task.question, int(hh), int(mm))
        except (ValueError, TypeError):
            return False
        b = REWARD(task, move_text(rec["activity"], t))
        return b.n_violations == 0 and b.score_after == rec["best_score"]
    if skill == "P6":
        return a in rec["eligible"]
    raise ValueError(skill)


def baseline_answers(train: list[dict], val: list[dict]) -> list[str]:
    """P1/P3: the most common train answer; others: the per-question baseline drawn in make_question."""
    if val and val[0]["skill"] in ("P1", "P3"):
        common = Counter(r["target"] for r in train).most_common(1)[0][0]
        return [common] * len(val)
    return [r["baseline"] for r in val]


# ---------------------------------------------------------------- GPU: train and test one skill
def _train_and_test(cfg: dict, skill: str, train: list[dict], val: list[dict], out: Path,
                    epochs: int, timing: bool, targets: list[str]) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from trl import SFTConfig, SFTTrainer

    from rlvr_scheduler.policies.hf import QWEN_05B, HFPolicy

    r = cfg["recipe"]
    policy = HFPolicy(model=QWEN_05B[0], revision=QWEN_05B[1], device=cfg["device"], dtype="float32",
                      max_new_tokens=r["max_new_tokens"], batch_size=r["test_batch_size"], name="qwen-0.5b")
    eos = policy.tokenizer.eos_token
    # Every answer must fit in max_new_tokens (counted with the end-of-turn token), or tests would cut it off.
    # every train and val target of this skill (not only the cut-down timing set), counted with the eos token
    n_long, longest = max((len(policy.tokenizer(t + eos)["input_ids"]), t) for t in targets)
    print(f"{skill}: longest target {n_long} tokens (max_new_tokens {r['max_new_tokens']}): {longest!r}", flush=True)
    if n_long > r["max_new_tokens"]:
        raise SystemExit(f"{skill}: a target needs {n_long} tokens > max_new_tokens {r['max_new_tokens']}")
    examples = [{"prompt": policy.format_prompt(x["prompt"]), "completion": x["target"] + eos} for x in train]
    for i, ex in enumerate(examples):    # never truncate, as in trainers/sft.py
        n = len(policy.tokenizer(ex["prompt"] + ex["completion"])["input_ids"])
        if n > r["max_length"]:
            raise SystemExit(f"{skill} train example {i} is {n} tokens > max_length {r['max_length']}")
    policy.model = get_peft_model(policy.model, LoraConfig(
        r=r["lora_r"], lora_alpha=r["lora_alpha"], lora_dropout=r["lora_dropout"],
        target_modules=r["target_modules"], task_type="CAUSAL_LM"))
    on_cuda = str(policy.device).startswith("cuda")
    args = SFTConfig(output_dir=str(out / "train"), num_train_epochs=epochs, learning_rate=r["lr"],
                     warmup_steps=r["warmup_ratio"], per_device_train_batch_size=r["batch_size"],
                     gradient_accumulation_steps=r["grad_accum"], max_length=r["max_length"],
                     completion_only_loss=True, save_strategy="no", seed=r["seed"], fp16=on_cuda, bf16=False,
                     use_cpu=not on_cuda, logging_steps=5, report_to="none")
    t0 = time.time()
    policy.model.train()
    SFTTrainer(model=policy.model, args=args, train_dataset=Dataset.from_list(examples),
               processing_class=policy.tokenizer).train()
    train_s = time.time() - t0
    policy.model.eval()
    if not timing:
        policy.model.save_pretrained(str(out / "adapter"))
    t0 = time.time()
    answers = [c[0] for c in policy.generate([x["prompt"] for x in val])]
    test_s = time.time() - t0
    with open(out / "predictions.jsonl", "w") as f:
        for x, a in zip(val, answers):
            f.write(json.dumps({"task_id": x["task_id"], "skill": skill, "answer": a}) + "\n")
    del policy
    torch.cuda.empty_cache()
    return {"train_s": train_s, "test_s": test_s, "n_train": len(train), "n_test": len(val), "epochs": epochs}


def run(cfg: dict, timing: bool) -> int:
    train_tasks = load_tasks(cfg["train"]["path"], cfg["train"]["sha256"])
    val_tasks = load_tasks(cfg["val"]["path"], cfg["val"]["sha256"])
    root = Path(cfg["output_dir"]) / ("timing" if timing else "")
    for skill in (["P1"] if timing else SKILLS):     # P1: the longest answers (up to 24 times)
        out = root / skill
        if (out / "done.json").exists():
            print(f"{skill}: done already, skipped")
            continue
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        train, val = build(train_tasks, skill), build(val_tasks, skill)
        targets = [x["target"] for x in train + val]     # all checked against max_new_tokens
        print(f"{skill}: {len(train)} train / {len(val)} val questions built in {time.time() - t0:.0f} s", flush=True)
        if timing:     # time on the 40 longest train examples and the 5 longest-answer val questions
            train = sorted(train, key=lambda x: -len(x["target"]))[:40]
            val = sorted(val, key=lambda x: -len(x["target"]))[:5]
        info = _train_and_test(cfg, skill, train, val, out, 1 if timing else cfg["recipe"]["epochs"], timing, targets)
        (out / "done.json").write_text(json.dumps(info) + "\n")
        print(f"{skill}: {info}", flush=True)
        if timing:
            per_ex = info["train_s"] / info["n_train"]          # per example per epoch
            per_q = info["test_s"] / info["n_test"]
            epochs = cfg["recipe"]["epochs"]
            hours = len(SKILLS) * (500 * epochs * per_ex + 200 * per_q) / 3600
            print(f"TIMING skillcheck: {per_ex:.2f} s per train example per epoch, {per_q:.2f} s per test "
                  f"question -> projected {hours:.2f} GPU-hours for all six skills (budget {cfg['budget_t4_hours']})")
            if hours > cfg["budget_t4_hours"]:
                print("over budget: stop and ask the owner before the full run")
                return 3
    return 0


# ---------------------------------------------------------------- report (CPU)
def _ci95(values: list[float]) -> list[float]:
    import numpy as np
    from scipy.stats import bootstrap
    if len(set(values)) == 1:
        return [values[0], values[0]]
    res = bootstrap((np.array(values),), np.mean, n_resamples=10_000, method="percentile", random_state=0)
    return [float(res.confidence_interval.low), float(res.confidence_interval.high)]


def label(acc: float, base: float) -> str:
    if acc >= 0.8:
        return "learned"
    return "not learned at all" if acc - base <= 0.10 else "missing"


def report(cfg: dict, pred_dir: str, out_path: str) -> dict:
    train_tasks = load_tasks(cfg["train"]["path"], cfg["train"]["sha256"])
    val_tasks = load_tasks(cfg["val"]["path"], cfg["val"]["sha256"])
    by_id = {t.id: t for t in val_tasks}
    summary: dict[str, Any] = {"experiment": "14-skill-check", "skills": {}}
    for skill in SKILLS:
        path = Path(pred_dir) / skill / "predictions.jsonl"
        if not path.exists():
            print(f"{skill}: no predictions at {path}")
            continue
        val = build(val_tasks, skill)
        preds = {r["task_id"]: r["answer"] for r in map(json.loads, path.read_text().splitlines()) if r}
        if set(preds) != {r["task_id"] for r in val}:
            raise SystemExit(f"{skill}: predictions do not cover exactly the {len(val)} val questions")
        hits = [float(correct(r, preds[r["task_id"]], by_id[r["task_id"]])) for r in val]
        base = [float(correct(r, a, by_id[r["task_id"]]))
                for r, a in zip(val, baseline_answers(build(train_tasks, skill), val))]
        acc, b = sum(hits) / len(hits), sum(base) / len(base)
        summary["skills"][skill] = {"n": len(val), "accuracy": acc, "ci95": _ci95(hits), "baseline": b,
                                    "label": label(acc, b)}
        if skill == "P1" and acc < 0.8:
            summary["skills"][skill]["flag"] = "setup suspect"
    summary["missing"] = [s for s, v in summary["skills"].items() if v["label"] != "learned"]
    Path(out_path).write_text(json.dumps(summary, indent=2) + "\n")
    return summary


# ---------------------------------------------------------------- CLI
def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m rlvr_scheduler.skillcheck")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--timing", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("config")
    p.add_argument("--pred-dir", required=True)
    p.add_argument("--out", default="experiments/14-skill-check/summary.json")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    if args.cmd == "run":
        return run(cfg, args.timing)
    s = report(cfg, args.pred_dir, args.out)
    for skill, v in s["skills"].items():
        print(f"{skill}: accuracy {v['accuracy']:.3f} {v['ci95']} baseline {v['baseline']:.3f} -> {v['label']}"
              f"{' (' + v['flag'] + ')' if 'flag' in v else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
