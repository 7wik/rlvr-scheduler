# Redesign to-do: from "learns the rules" to "learns the objective"

Status: **draft for the owner's review** (2026-12-09). Nothing here starts before Phase 1 is closed.

**Why.** On the 50 test tasks, SFT learned the format and the rules (valid 0 -> 72%) but not where to put
people; SFT + RL is not distinguishable from SFT on any outcome; everything is far behind hillclimb. The prompt
already shows shortages, so the gap is computation: the model has to find short slots, overlapping activities
and spare staff, convert clock times to intervals, and predict each move's effect, all silently.

**Rules that carry over.** Test evaluated once, at the end. One change at a time, judged on val. Tests first.
`interfaces.py` and the prompt change only with the owner's approval (a prompt change means retraining).

## 0. Close Phase 1 (by Fri Dec 11)
- [x] Step-10 report written around "firm" vs "not shown" (paired CIs as headline; McNemar tables post hoc)
- [x] Post hoc McNemar with Bonferroni noted: done in `docs/reports/final/post_hoc_analysis.md` (no separate file)
- [x] `docs/results.md`: test first, val relabelled as development; note mean improvement is unbounded below
- [x] README rewritten as a diagnostic study; DESIGN.md carry-over table filled
- [ ] Commit (not `notebook78b612b1ce.ipynb`), push, make the repo public. Committed and pushed; **public: yes,
      as a separate task later (owner, 2026-12-22)**, after a check for secrets and stray files

## Infrastructure: one notebook, one click (before step 11; applies to every later step)
**Requirement (owner):** upload once, press Run All, come back to the results. No editing cells, no
downloading/re-uploading checkpoints or outputs between jobs.
- [ ] One Kaggle notebook (`notebooks/pipeline.ipynb`) driven by one committed config (`configs/pipeline_*.yaml`)
      listing the stages in order (e.g. data -> passk -> sft -> grpo -> eval); nothing to edit in the notebook
- [ ] The notebook clones the repo at a pinned commit and prints it; the config file name is the only input
- [ ] Each stage reads the previous stage's outputs from `/kaggle/working` directly (no dataset hand-offs)
- [ ] Gates run automatically between stages (step-0 checks, smoke checks); a failure stops the run with a
      clear message before later stages start
- [ ] Resumable: a stage whose outputs already exist (with a done marker) is skipped, so a crashed or
      timed-out run continues from where it stopped
- [ ] Both T4s used: independent stages run in parallel, one pinned GPU per process
- [ ] Fits Kaggle's session limit (check the current GPU session and weekly quotas); a timing check on a
      tiny config runs first and prints the projected total
- [ ] Results land in one place: `results/<run>/summary.md` (all tables, gate results, timings, commit) plus
      the raw files (no checkpoints)
- [ ] **Decided: results pushed to GitHub.** At the end (and after each stage, so partial runs are kept) the
      notebook commits `results/<run>/` to the branch `runs/<run>` (`git add -f`, since `results/*` is
      gitignored on main) and pushes. Never main, never force-push. Token from the Kaggle secret `GITHUB_TOKEN`.
- [ ] **Decided: checkpoints on Hugging Face.** Kept checkpoints (SFT, GRPO) pushed to a private HF model repo
      `<hf-user>/rlvr-scheduler-ckpts`, one folder per run and stage; later configs name them as
      `hf://<repo>/<run>/<stage>` and the notebook downloads them. Token from the Kaggle secret `HF_TOKEN`.
      One-time: upload the existing SFT checkpoint-189 and the kept GRPO checkpoints (rl-only 25, sft+rl 100).
- [ ] Token hygiene: tokens read only through `UserSecretsClient`, never printed, never written to a file or a
      git remote URL that is saved (use a credential helper / env var); a check fails the run if either token
      appears in any output file
- [ ] Owner setup, once (Claude does not create tokens):
      - GitHub: fine-grained token, repository access = only `7wik/rlvr-scheduler`, permission Contents: read and write
      - Hugging Face: create the private repo; fine-grained token with write access to that repo only
      - Kaggle: notebook -> Add-ons -> Secrets: add `GITHUB_TOKEN` and `HF_TOKEN` and attach them to the
        notebook; Settings -> Internet on (needs a phone-verified account)
- [ ] Tests for the stage runner (order, skip-if-done, stop-on-gate-failure) with a mock policy, on CPU

## 1. Fix the measurement first (before any new model)
- [ ] New frozen data `intraday-v2`: train 1000+, val 200, test 500 (sha256); v1 test stays as a historical check.
      Val 200 done (2026-12-15); train and test still to build
- [x] Bounded headline metric: improvement capped at -0.4 (as the reward), plus % improved and % made worse
- [x] Power check: the smallest difference in % improved that val 200 / test 500 can detect
      (`scripts/mcnemar_power.py`: about 13 points at 200, 8 at 500). H4 write-up parked and not in the blog
      (owner, 2026-12-22)
- [ ] Pre-register the test comparisons and the primary metric in the plan before training
- [ ] Re-run SFT-only on v2 as the new baseline

## 2. Can the models ever solve it? Then which step fails? (val v2)
**Now planned in [`next-experiments.md`](next-experiments.md):** the probes are exp 14, the skill check (P1–P6, stage 1).
- [x] Step 11 pass@k diagnostic (`docs/plans/step-11-passk.md`): 200-task dev set, n=64 samples per task,
      pass@1..64, never/sometimes/always bins, signal share for G=4/8/16, best-of-64; decision table fixed first.
      Done: `experiments/13-passk-h2-h3/` (2026-12-21)
- [ ] Difficulty filtering for the next GRPO run: keep train tasks the SFT model solves sometimes (0 < p < 1).
      Exp 13: on "improved", 99 of 100 train tasks are "sometimes", so filter on the half or optimal bar
- [ ] P1: list the short slots
- [ ] P2: which movable activities overlap a given slot
- [ ] P3: which slots have spare staff
- [ ] P4: the new curve after a given move
- [ ] P5: given the activity to move, choose the time
- [ ] Write up: the first failing probe decides where to intervene

## 3. Make the input computable (one change per run)
**Now planned in [`next-experiments.md`](next-experiments.md):** spare and missing staff per slot is exp 15 (stage 1); the other
input changes stay on the later list.
- [ ] Mark spare staff (+1, +2) as well as shortages
- [ ] Slot numbers alongside (or instead of) clock times
- [ ] Per movable activity: current slots and allowed start slots
- [ ] Retrain SFT; compare with the v2 baseline

## 4. Make validity free: constrained decoding
- [ ] Grammar for ids and on-grid times (parse = 100%)
- [ ] Mask placements that break an agent's rules (valid = 100%), so RL can only learn the objective
- [ ] Re-run GRPO on top; does improvement move now?

## 5. Scratchpad: programmatic reasoning traces
**Now planned in [`next-experiments.md`](next-experiments.md):** this is exp 17, working steps (H5, stage 2 option).
- [ ] Generate traces from the solver's answer (short slot -> overlapping activity -> spare slot -> MOVE)
- [ ] SFT on traces + answer; GRPO rewards the final answer only; raise max_new_tokens
- [ ] Compare with step 3/4's best on val
- [ ] Exp 16, short samples (the data half of H5, stage 2 option): SFT on 500 v1 train + 1,000 short tasks
      (2–3 agents, 1 queue, 1–2-move optimum) vs + 1,000 full-size tasks; see `next-experiments.md`, Brief 3

## 6. If needed: one move at a time
- [ ] Environment: one MOVE, return the updated curve, repeat until END
- [ ] Per-move reward = change in cost; multi-turn GRPO

## 7. Training-signal changes (only after 3-5)
- [ ] 8-16 answers per prompt
- [ ] Reward: improvement among valid answers, penalty for moves that don't help (disruption)
- [ ] Curriculum: 1-move instances first

## 8. Scale (only with a recipe that works at 0.5B)
- [ ] Qwen 1.5B-3B on the best recipe (Vast.ai)

## 9. Final
- [ ] Freeze the recipe; evaluate test v2 once; paired bootstrap + McNemar as pre-registered

## Later: after every hypothesis H1–H5 has been tested (owner, 2026-12-20)
- [ ] Save GRPO rollouts in the next GRPO run (per step: prompt id, completion, reward breakdown), so the
      reward split during training can be computed: brief 1 part (3), skipped in `experiments/12-h1-reward/`
- [ ] Candidate hypothesis (H6?): train on broken input schedules (repair rules as well as coverage). `END` is
      then invalid, so giving up earns nothing. Needs a new dataset and a reward baseline for broken inputs.
      Log it in the Rethink tab at wrap-up; overlaps with Phase 2 (NRRP starts from disrupted schedules)

## Later: Phase 2 (INRC-II)
- [ ] Only after step 9: port the best recipe (SET schema, validator/scorer, CP-SAT model, adapters)
