# Handoff: where the RLVR project stands (updated Dec 14, 2026)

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

1. **Before making the repo public (D1):** check that `docs/reports/step-10-final.md`, `README.md` and
   `docs/results.md` tell the same story as `LEARNINGS.md` (no leftover "RL fixes validity"; "not distinguishable",
   not "RL doesn't help"; post hoc tests labelled). The Phase 1 docs are committed (`76f44d9`).
2. **Decisions D1–D10: done (2026-12-13)**, recorded in the Rethink tab with a decision-log row each.
   In short: D1 public once in good shape · D2 direction (a), (b) ruled out, stage targets fixed, framed as
   "when and why RL adds over SFT" · D3 val v2 = 200 now, test v2 = 500 later, bounded metric · D4 compare
   model families with SFT only, after a bigger CP-SAT train set and a frozen prompt format · D5 Phase 2 later ·
   D6 build the pipeline in stages, inference-only first · D7 `experiments/NN-name/` with fixed README +
   `summary.json` · D8 probes long term, blog Fri Dec 18 · D9 deferred until the diagnosis ends (prompt-state
   row before D4) · D10 McNemar + paired bootstrap in every comparison, primary outcome pre-registered.
3. **This week (Dec 14–18):** test H1–H4 (H5 needs training, deferred), blog by Friday. Briefs:
   `docs/plans/week-2026-12-14.md` (H1 CPU checks → val v2 200 → pass@k inference notebook → pass@k run → blog).
4. **Next week:** first training fix chosen by the stage-1 result (one change only), per the D2 stage table.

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
