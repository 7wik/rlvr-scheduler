# Handoff: where the RLVR project stands (updated Dec 20, 2026)

Read this first in any new chat or Claude Code session. Keep it to about one page of **current state**: where
things are, next actions, rules. History lives in git, the decision log (Rethink tab) and `experiments/`.

**This file is the only copy.** There is no copy in the claude.ai project files. Project threads edit it here
and commit it on wrap-up; Satwik runs `git pull` before starting work in Claude Code.

## Where things are

- **Repo:** GitHub `7wik/rlvr-scheduler`, local at `~/Documents/learning/rlvr-scheduler`.
- **Design doc (Claude Doc):** https://claude.ai/artifact/Kbqx5dp5S8xfbVn6F7XojY
  - main tab: the design (source of truth with `DESIGN.md`), incl. "Paper notes (arXiv)";
  - **Rethink** tab: decisions D1–D10 and the decision log, order of work, hypotheses H1–H5, related work.
- **Public summary:** `LEARNINGS.md` (Phase 1 section, 2026-12-10; every number linked to its file).
- **Plans:** `docs/plans/week-2026-12-14.md` (this week's briefs), `docs/plans/redesign-todo.md` (full to-do,
  incl. Infrastructure), `docs/plans/step-11-passk.md` (pass@k plan; moves to `experiments/11-passk/plan.md`, D7).
- **Data:** `data/intraday-v1/` frozen (train 500, val 10, test 50). Test v1 has been evaluated, once.
  `data/intraday-v2/val.jsonl` frozen (200 tasks, seeds 40000..40283, sha256 `d07918ac…`): the judging set
  from now on (D3). Test v2 is not built yet.
- **Compute:** Kaggle (two T4s, one pinned GPU per process). The Mac runs nothing torch-related.

## Phase 1: closed (steps 0–10)

- Final test table: `docs/reports/final/` (`table.md`, `stats.json`, `tasks.jsonl`, `step0_checks.json`;
  post hoc: `post_hoc_optimal.md`, `post_hoc_analysis.md` from `scripts/post_hoc_analysis.py`).
- Result in one line: SFT learns the rules, not the objective; RL from base collapses to `END`; SFT + RL is not
  distinguishable from SFT on test; all models far behind hillclimb (0.23 vs 0.98). See `LEARNINGS.md`.

## Next actions

1. **H1 done (2026-12-20):** `experiments/12-h1-reward/` (PR #3, merged). Supported by the pre-registered rule
   but weak: of SFT+RL's reward gain over SFT on test v1 (+0.084, 95% CI [−0.116, 0.283]), +0.060 is validity,
   +0.024 improvement. Not the `END` shortcut (2 of 50). Coverage barely moved (gap closed: SFT 25%, SFT+RL 29%,
   hillclimb 98%). One good move beats the +0.5 shortcut on 30/50 tasks, but only 18% of moves help: the
   bottleneck looks like finding good moves, not the reward tiers. Measures carry-over to test, not learning.
2. **Next: H2 + H3 together (one pass@k run).** Brief 3 (inference notebook, plan mode first) then Brief 4 (the
   GPU run, 5-task timing check first). Plan: `docs/plans/step-11-passk.md`, now incl. 100 train tasks for H1.
   H4 is answered by the power calculation; H5 needs training and stays open.
3. **Schedule slipped:** the week plan (`docs/plans/week-2026-12-14.md`) had the blog on Fri Dec 18. Re-date the
   blog (Brief 5) after the pass@k run.
4. **Later, after every hypothesis H1–H5 is tested (owner):** save GRPO rollouts in the next GRPO run (H1
   part 3, the reward split during training); candidate H6, train on broken input schedules. Both listed in
   `docs/plans/redesign-todo.md`. Then the first training fix, one change only, per the D2 stage table.
5. **Before making the repo public (D1):** check that `docs/reports/step-10-final.md`, `README.md` and
   `docs/results.md` tell the same story as `LEARNINGS.md`. Decisions D1–D10 are in the Rethink tab.
6. **Environment:** the project env is the conda env `rlvr` (`~/miniconda3/envs/rlvr/bin/python -m pytest -q`).
   `scipy` is an optional `stats` extra (owner-approved 2026-12-19), installed there.

## How the work is organised (from Dec 14)

- A claude.ai Project "rlvr-scheduler": the project chat (coordinator) decides and briefs; each task gets its own
  **thread**; Satwik codes in Claude Code on the Mac (plan mode, sub-agents). Threads read files, not each
  other's history.
- **Wrap-up checklist** (every thread, when Satwik says "wrap up"):
  1. Rewrite "Next actions" above to the current state (rewrite, don't append).
  2. Update the decision's status in the Rethink tab.
  3. If a decision was made or changed, add one row to the decision log (Rethink tab): date, decision, what
     changed, why, what it affects.
  4. Commit the doc changes to this repo (this file, `docs/plans/`, `LEARNINGS.md` as needed) through a PR.

## Rules that hold

- A test set is evaluated exactly once, at the end. No tuning after seeing test numbers; experiments are judged
  on val (val v2: 200 tasks, when built).
- One change per experiment. Decision rules written before a run.
- Every gate checks per instance; exact `==` for scores (exact floats), tolerance only for divisions.
- Claude Code: plan mode, one sub-agent per step, tests written first by the test-writer, owner approves
  tests, commit per step after the gate passes. Never `git add -A`; never force-push.
- Every Kaggle process pins one GPU (`CUDA_VISIBLE_DEVICES`).
- Post hoc analyses are labelled post hoc.
- Compute is scarce: every plan says which steps need a GPU or retraining.
