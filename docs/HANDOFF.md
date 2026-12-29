# Handoff: where the RLVR project stands (updated Dec 29, 2026)

Read this first in any new chat or Claude Code session. One page of **current state**: where things are, next
actions, rules. History lives in git, `LEARNINGS.md` and `experiments/`.

**This file is the only copy.** All repo changes, this file included, go through the owner's Claude Code; claude.ai
project threads suggest changes but do not commit.

## Where things are

- **Repo:** GitHub `7wik/rlvr-scheduler`. The README has the current result, the experiments table and how to run it.
- **Design:** `DESIGN.md` (source of truth); a longer design doc with the decision log (D1–D10) is a private
  claude.ai page (needs the owner's login).
- **What we learned:** `LEARNINGS.md` (Phase 1, then exps 12 to 21). Phase 1 details: `docs/results.md` and
  `docs/reports/final/`.
- **Data:** `data/intraday-v1/` frozen (train 500, val 10, test 50; test v1 evaluated once). `data/intraday-v2/val.jsonl`
  frozen (200 tasks): the judging set (D3). `data/intraday-v3/` (8,000 training schedules, exps 20 and 21): README in
  git, `.jsonl` rebuilt by `scripts/make_dataset_v3.py`. Test v2 is not built yet.
- **Compute:** Kaggle (two T4s, one pinned GPU per process). The owner's Mac runs nothing torch-related.

## State (2026-12-29)

- **Best model: curriculum, 8,000 schedules, then GRPO** (exp 21). On the 200 val schedules its first answer is
  optimal 50.5% of the time and recovers 60% of the coverage (first SFT + RL: 13.5%, 29%; hillclimb 96%). Still about a
  quarter of its sampled answers are invalid.
- Exps 12 to 21 are done; their results are in each `experiments/NN-name/README.md`. PRs #15 (exp 19), #16 (exp 18) and
  #17 (exp 21) are covered by the go-public PR from `docs/go-public`, which brings exps 18 to 21 and the public docs to
  `main` together.
- Raw results and adapters stay local in `results/` (gitignored) and in the Kaggle outputs.

## Next actions

1. **Go public** (brief: `docs/plans/go-public-brief.md`): owner reviews and merges the go-public PR, then makes the
   repo public, checks the README in a private window, turns on secret scanning and push protection, publishes the
   blog and adds its link to the README.
2. **Next experiment: not decided.** Open questions from exp 21: one seed per run (RL's effect varied a lot between
   runs); about a quarter of answers invalid; 20,000 schedules not tried; the later models' test set not built.

## Environment

- Project env: conda env `rlvr` (`python -m pytest -q`); `scipy` is the optional `stats` extra.
- Kaggle CLI (`kaggle` 2.2.5) works from the Mac for status and downloads; a pushed notebook loses its Secrets, so the
  owner starts runs that need a token in the web UI. The CLI shows no live logs.
- Testing from exp 21 on uses vLLM 0.36.0 in its own venv (`experiments/21-grpo-8000/vllm_sample.py`). It differs from
  HF (float32) by up to about 5 points on some measures, so compare models only within one engine.

## Rules that hold

- A test set is evaluated exactly once, at the end. No tuning after seeing test numbers; experiments are judged on val.
- One change per experiment. Decision rules written and committed before a run.
- Every gate checks per instance; exact `==` for scores, tolerance only for divisions.
- Every Kaggle process pins one GPU (`CUDA_VISIBLE_DEVICES`). Compute is scarce: every plan says which steps need a GPU.
- Post hoc analyses are labelled post hoc. Never `git add -A`; never force-push. See `CLAUDE.md`.
