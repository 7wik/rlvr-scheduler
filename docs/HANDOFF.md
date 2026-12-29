# Handoff: where the RLVR project stands (updated Dec 29, 2026)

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
2. **H2 + H3 done (2026-12-21):** `experiments/13-passk-h2-h3/` (PR #5). Kaggle, 64 samples per task at T = 1.0,
   SFT vs SFT+RL. **H2 not supported:** 64% of groups of 4 had an improving and a non-improving answer (bar 50%);
   RL was not starved of signal. **H3 "both", on the edge:** val pass@64 improved 0.99, pass@1 0.309 (line 0.3);
   pass@64 optimal only 0.54 (train 0.63). RL sharpened: pass@1 improved 0.31 → 0.45, pass@64 flat. Best of 64
   reaches 0.84 of the possible improvement (hillclimb 0.97). Post hoc: `out_of_range` is 94% of parse errors;
   invalid answers are mostly 1 violation; RL's gain is keeping multi-move answers valid. The rule's next step
   for "both": input changes first, then re-measure. The sampling is chunked 4 × 16 after a T4 out-of-memory stop.
3. **Decisions (owner, 2026-12-22):**
   - **H4 parked:** the power calculation (`scripts/mcnemar_power.py`) stays out of the blog; no experiment
     write-up for now. Its conclusion: the 50-task Phase 1 test had about 15% power for a real +10-point gain
     (200 tasks: 59%, 500: 95%), so "not distinguishable" is weak evidence either way.
   - **Blog (week plan's Brief 5):** H1–H3 with results; H5 listed as "open, skill check next". Re-date it (was Dec 18).
   - **Repo public (D1):** yes, as a separate task later, after a check for secrets and stray files. Docs consistency (step-10 report,
     README, `docs/results.md` vs `LEARNINGS.md`): no leftover "RL fixes validity" found (2026-12-21).
   - **Experiment order:** [`docs/plans/next-experiments.md`](plans/next-experiments.md) (agreed 2026-12-23).
     Stage 1: exp 14 = skill check (probes P1–P6), exp 15 = spare and missing staff in the prompt, in parallel.
     Stage 2, one of them, picked by stage 1: exp 16 = short samples, exp 17 = working steps (H5). Stage 3,
     only once a fix helped: exp 18 = GRPO on the fixed model, saving rollouts. Exps 14–18 come before new data:
     they keep the 500 v1 train tasks, so they compare with exp 13's `sft`. Experiment numbers are not used for
     the H4 write-up.
   - **Later list:** v2 train/test + SFT baseline, constrained decoding, training-signal changes, the rest of
     the input changes, scale / final test v2 / Phase 2. Also later: save GRPO rollouts in the next GRPO run;
     candidate H6 (broken input schedules); the one-click Kaggle pipeline at the first training run.
   - **Exp 13 review nits** (ultrareview: resume, timing regex, report guards) not fixed ("let's not overkill");
     model names and task counts were checked by hand at report time instead.
4. **Next: stage 1 of [`docs/plans/next-experiments.md`](plans/next-experiments.md).** Brief 0b is done (PR #8):
   `passk report --compare NEW=BASE` (default output byte-identical to exp 13's), and the notebook's
   `JOB = 'pair'` (one command per T4 from its own branch, set in `PAIR`; one lane failing doesn't stop the
   other; no timing logic: run once with `--limit 5` commands, then the full run). No new tests for it (owner:
   keep it simple). **Exp 14 done** (skill check, 2026-12-23): P1 92% and P2 94% learned; P3 (count the gap) 27%,
   not learned at all; P4 71%, P5 47%, P6 67% missing. (Corrected 2026-12-25: exp 14's raw P3 answers point to
   looking up the right slot, not counting: short/spare/exact right only 41%, while P4 copied the required number
   right on 139 of 139 slots. Whether it can do the sum is still unknown.) **Exp 15 done** (gap per slot
   in the prompt, 2026-12-24): did not help, it hurt (pass@64 optimal 0.540 → 0.470, CI −0.12 to −0.02).
   Limit: it changed two things (added the gap AND removed the `*` short marker), so it shows that numbers
   instead of `*` hurt, not that the numbers themselves are useless.
   **Next: stage 2 = exp 17 (working steps, small run: 50 val tasks × 16), then maybe exp 19 (training in stages),
   per [`docs/plans/exp-17-and-19-brief.md`](plans/exp-17-and-19-brief.md) (owner, 2026-12-24).** **Exp 17 done**
   (2026-12-24, 50 val tasks × 16): not "works" (short-slot 63.0% vs sft 60.0%, improved 23.3% vs 32.6%); steps
   mostly false (slot state 22.8%, targets 23.8%, activity there 81.2%): it writes "short" 98.5% of the time.
   Rule → exp 19. **Next: exp 19, skills in layers** (curriculum SFT, no RL), per
   [`docs/plans/exp-19-layers-brief.md`](plans/exp-19-layers-brief.md) (replaces Task 2 of the exp 17 brief). **Exp 19 done** (2026-12-25, `experiments/19-layers/`, 50 val tasks × 16):
   A (layers) works and beats B (full task only) on improved, +4.7 points [+0.6, +9.3]; short-slot 88% (sft 56%);
   the notes are now true (look up 96%, calculate 100%, track 88%). But A is valid only 49.5%: its broken rules are
   the timing rules (break before/after lunch, lunch window, gaps), and the old sft+GRPO model still leads on
   improved (46.3% vs 33.1%). Keep `results/exp19/{A,B}/layer5/adapter`. **Next: exp 18, GRPO on A and B**, per
   [`docs/plans/exp-18-grpo-curriculum-brief.md`](plans/exp-18-grpo-curriculum-brief.md) (owner, 2026-12-25). **Exp 18 done** (2026-12-28,
   `experiments/18-grpo-curriculum/`, 50 val tasks × 16): rule line 1 holds, 2 and 3 don't. GRPO lifts A's improved
   .331 → .471 [+.095, +.184], but A+GRPO ties the old sft+GRPO (.463) and B+GRPO (.479). Again RL taught rules
   (valid .495 → .715; the training gain is all "follows the rules more"), partly by moving less; optimal within 16
   fell (.48 → .38). **Next, per the rule: stop tuning GRPO; generate more schedules for the "decide" layer**
   (no brief yet). **Exp 20 done** (`experiments/20-more-data/`, data v3: 8,000 new train schedules): more data helps
   both formats and both still climb; C (curriculum) beats S (older setup). **Exp 21 done** (2026-12-29,
   `experiments/21-grpo-8000/`, vLLM, 16 samples on all 200 val tasks, the 50 and the 150 reported apart): GRPO helps at
   every size for both formats, and at smaller sizes it mostly buys validity. Best model so far: **C 8,000 + GRPO**,
   improved .655 / optimal .343 on the 150 (old sft+GRPO .451 / .137); still 26% invalid. Rules 1–4 and 6 pass.
   Final GRPO adapters in `results/exp21/grpo-*/grpo/checkpoint-100` (gitignored; full outputs on Kaggle).
   **Next: not decided** (owner). Notebooks now run on Kaggle as
   scripts (`nbconvert --to script` then `python -u`), so progress prints live. The blog draft (week plan's
   Brief 5) is not scheduled yet.
5. **Idea, not decided:** difficulty filtering for GRPO should use the half or optimal bar: on "improved", 99 of
   100 train tasks are "sometimes" (exp 13).
6. **Environment:**
   - The project env is the conda env `rlvr` (`~/miniconda3/envs/rlvr/bin/python -m pytest -q`). `scipy` is an
     optional `stats` extra (owner-approved 2026-12-19), installed there (1.17).
   - `scripts/mcnemar_power.py` crashed on scipy 1.17 (`binomtest` refuses n = 0 discordant pairs); fixed with a
     guard in `reject_region` (2026-12-22), numbers unchanged.
   - Kaggle CLI works from the Mac: `kaggle` 2.2.5 (`uv tool install --with six kaggle`), token at
     `~/.kaggle/access_token` (owner's, never printed). Watch and fetch runs with `kaggle kernels status` /
     `kaggle kernels output ksatwik/notebook78b612b1ce`; the owner still starts runs in the web UI.
   - Exp 13 raw samples stay local in `results/passk/` (gitignored); needed for any re-analysis.
   - Testing from exp 21 on uses vLLM 0.36.0 in its own venv (`experiments/21-grpo-8000/vllm_sample.py`): 200 tasks × 16
     in 3–14 min per model instead of hours. It differs from HF (float32) by up to about 5 points on some measures, so
     compare models only within one engine.
   - macOS sometimes blocks the terminal's access to `~/Documents` mid-session; reopening the terminal fixes it.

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
