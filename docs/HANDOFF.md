# Handoff: where the RLVR project stands (updated Dec 11, 2026)

Read this first in any new chat. Keep it short: state, next action, rules. History lives in the files linked here.

## Where things are

- **Repo:** `~/Documents/learning/rlvr-scheduler` (GitHub `7wik/rlvr-scheduler`).
- **Design doc (Claude Doc):** https://claude.ai/artifact/Kbqx5dp5S8xfbVn6F7XojY
  - main tab: the design (source of truth with `DESIGN.md`), incl. "Paper notes (arXiv)";
  - **Rethink** tab: decisions D1–D9 with options and recommendations, order of work, related work, open questions.
- **Public summary:** `LEARNINGS.md` (Phase 1 section, 2026-12-10; every number linked to its file).
- **Plans for what's next:** `docs/plans/redesign-todo.md` (full to-do, incl. Infrastructure) and
  `docs/plans/step-11-passk.md` (first experiment; moves to `experiments/11-passk/plan.md` if D7 is adopted).
- **Data:** `data/intraday-v1/` frozen (train 500, val 10, test 50). Test v1 has been evaluated, once.
- **Compute:** Kaggle (two T4s, one pinned GPU per process). The Mac runs nothing torch-related.

## Phase 1: closed (steps 0–10)

- Final test table: `docs/reports/final/` (`table.md`, `stats.json`, `tasks.jsonl`, `step0_checks.json`;
  post hoc: `post_hoc_optimal.md`, `post_hoc_analysis.md` from `scripts/post_hoc_analysis.py`).
- Step-10 report and README committed by Claude Code in `4fe2fa7`.
- Result in one line: SFT learns the rules, not the objective; RL from base collapses to `END`; SFT + RL is not
  distinguishable from SFT on test; all models far behind hillclimb (0.23 vs 0.98). See `LEARNINGS.md`.

## Next actions

1. **Before making the repo public:** check that `docs/reports/step-10-final.md`, `README.md` and
   `docs/results.md` tell the same story as `LEARNINGS.md` (no leftover "RL fixes validity"; "not distinguishable",
   not "RL doesn't help"; post hoc tests labelled).
2. **Commit what is still untracked** (not `notebook78b612b1ce.ipynb`), from the Mac (remote is SSH):
   `git add LEARNINGS.md docs/HANDOFF.md docs/reports/final/post_hoc_analysis.md scripts/post_hoc_analysis.py docs/plans/redesign-todo.md docs/plans/step-11-passk.md`
   then commit and push. Then make the repo public.
3. **Decide D1–D9** in the Rethink tab; record each decision there.
4. Then, per the order of work: one-click pipeline notebook (tokens `GITHUB_TOKEN`, `HF_TOKEN` as Kaggle
   secrets) → `experiments/11-passk/` → pass@k run → choose the next step and the LLM from its decision table.

## How the work is organised (from Dec 11)

- A claude.ai Project "rlvr-scheduler": one **hub chat** (instructions: `docs/HUB.md`) decides and briefs; **worker chats** do one task each
  and write their result to a file; Claude Code executes (plan mode, sub-agents). Chats read files, not each
  other's history. When the hub chat gets long, start a new one from this file.
- After each task: update this file's "Next actions" and the decision's status in the Rethink tab.

## Rules that hold

- A test set is evaluated exactly once, at the end. No tuning after seeing test numbers; experiments are judged
  on val (val v2: 200 tasks, when built).
- One change per experiment. Decision rules written before a run.
- Every gate checks per instance; exact `==` for scores (exact floats), tolerance only for divisions.
- Claude Code: plan mode, one sub-agent per step, tests written first by the test-writer, owner approves
  tests, commit per step after the gate passes. Never `git add -A`; never force-push.
- Every Kaggle process pins one GPU (`CUDA_VISIBLE_DEVICES`).
- Post hoc analyses are labelled post hoc.
