# Brief: make the repo ready to go public with the blog

Written 2026-12-29. Replaces the older go-public brief of Dec 22 (its open items are included here).

**No GPU, no training, no new experiments.** Docs, a license, notebook clone cells and checks only.

Do not touch: `src/`, `tests/`, `data/`, any `summary.json`, any decision rule, any result already written in a report
except where this brief says so. Never print a token or a secret, not even part of one. Plan first, then wait for
the owner's approval.

**Decisions for the owner to confirm when approving the plan**

- License: MIT (recommended). Copyright name to use: ask the owner.
- Commit email: every commit shows the author email publicly (see step 1c).

## Branch and PR

Start `docs/go-public` from `exp/21-grpo-8000`. That branch already contains exps 18, 19, 20 and 21, none of which is
on `main` yet. Open **one** PR from `docs/go-public` into `main`, so the experiments and the docs land together.
Keep one commit per step below. The owner merges.

## Step 1. Safety check (do this first and stop on any finding)

a. Scan the full history of **all** branches, local and remote, for secrets with a proper scanner
   (`gitleaks git --redact` or similar; ask before installing it). Report only the file, commit and kind of finding.
   A simple pattern search for GitHub, Hugging Face, Kaggle, OpenAI and AWS tokens found nothing on 2026-12-29, but that is
   not a full scan.
b. List anything personal in tracked files: local paths, email addresses, private links (claude.ai pages, Kaggle
   dataset names), names of other people. Propose what to remove. Do not remove it yet.
c. Tell the owner which author emails appear in the history. Do not rewrite history: it would need a force-push. If the
   owner does not want an email public, stop and offer a fresh public repo as the alternative.
d. Check **without logging in** that `https://github.com/7wik/intraday-schedule-reoptimizer` opens. `pyproject.toml`
   installs from it, so if it is private nobody else can install this repo. If it is private, stop and tell the owner.
e. `notebook78b612b1ce.ipynb` in the repo root is untracked and holds saved outputs. Do not commit it.

## Step 2. Finish the exp 20 and exp 21 reports

- `experiments/21-grpo-8000/README.md`: add a table for all 200 val tasks with the greedy "best answer" rate and
  "coverage recovered" for every model. Coverage recovered = (mean cost before - mean cost after) / (mean cost before
  - mean CP-SAT cost), where an invalid answer leaves the schedule unchanged. Compute it from the raw answers in
  `results/exp21/`. Expected values:

  | Model | Best answer, before -> after GRPO | Coverage recovered, before -> after GRPO |
  | --- | --- | --- |
  | sft (500) | 15.0 -> 13.5% | 31 -> 29% |
  | S 2,000 | 19.0 -> 16.5% | 34 -> 40% |
  | S 4,000 | 26.0 -> 15.5% | 44 -> 25% |
  | S 8,000 | 23.5 -> 30.5% | 43 -> 56% |
  | A (curriculum, 500) | 14.0 -> 13.0% | 23 -> 23% |
  | C 2,000 | 42.0 -> 38.5% | 41 -> 54% |
  | C 4,000 | 45.5 -> 47.5% | 53 -> 54% |
  | C 8,000 | 49.5 -> 50.5% | 54 -> 60% |

  Hillclimb recovers 96%. If a value differs by more than rounding, stop and report it.
- Same file: say that rule 5 ("GRPO helps at every size") holds for one sampled try. With the greedy answer, S 4,000 got
  worse and C 4,000 did not change. Note the NaN gradient norms at steps 60 and 97 of the S 4,000 run.
- `experiments/20-more-data/README.md` still says "(pending)" under Observations and Conclusion. Fill them in from the
  numbers already in that file.

## Step 3. New README.md

The current README stops at Phase 1. Rewrite the top and keep the Phase 1 table lower down. Draft:

> # rlvr-scheduler
>
> How much of an exact solver's skill can a very small language model learn? This repo trains Qwen2.5-0.5B-Instruct to
> repair contact-center schedules, using a CP-SAT solver to create and grade the training data.
>
> **Result:** on 200 validation schedules, the first answer matches the solver's best score 51% of the time, up from
> 14% for the first SFT + RL model. It recovers 60% of the coverage the solver recovers, up from 29%.
>
> **This is a study of how small models learn, not a replacement for a solver.** A simple local search recovers 96%.
>
> Read the story: BLOG LINK (the owner adds it)
>
> | Model | Training schedules | Best answer | Coverage recovered |
> | --- | --- | --- | --- |
> | SFT | 500 | 15% | 31% |
> | SFT + RL | 500 | 14% | 29% |
> | Answers only + RL | 8,000 | 31% | 56% |
> | Curriculum | 8,000 | 50% | 54% |
> | **Curriculum + RL** | 8,000 | **51%** | **60%** |
> | Simple local search | none | fill in from the data | 96% |
> | CP-SAT | none | 100% | 100% |
>
> First (greedy) answer, 200 validation schedules, one training run per model. These schedules were also used to
> choose what to try next. The final test set for these models has not been run.

Then, in this order and kept short:

1. **What we learned**, three or four bullets linked to the experiment that shows each one: RL alone learned to change
   nothing (Phase 1); the model could not look up a slot (exp 14); the curriculum taught which break to move and more data
   taught where to put it (exps 19 to 21); RL's effect varied a lot between runs (exp 21).
2. The two plots that already exist: `experiments/20-more-data/plot.png` and `experiments/21-grpo-8000/plot.png`.
   Caption each with its own setup (exp 20: 50 tasks, Hugging Face sampling).
3. **Experiments**: one table row per folder in `experiments/`, with the question, a one-line result and a link.
4. **How to run it**: the local smoke run first, then the Kaggle steps for exps 19 to 21.
5. **Phase 1 test results**: the existing table and method note, unchanged, with one line saying these are the first
   models, scored once on 50 test schedules.
6. **How this was built**: two sentences saying that the owner set the direction and made the decisions, and that the
   code was written with Claude Code. The owner edits this text.
7. Limits, repo layout (add `experiments/`, `data/intraday-v2/`, `data/intraday-v3/`), links, license.

`data/intraday-v3/*.jsonl` is not in git. Say so, and give the exact `scripts/make_dataset_v3.py` command and the sha256
values from its README, so that others can rebuild it. Say that CP-SAT may return a different, equally good answer, so
the files may not match byte for byte.

## Step 4. Older documents

- `experiments/13-passk-h2-h3/README.md`, line 184, "valid, no change" is wrong. Recompute from `summary.json`
  (`answers.same` / 12,800). Expected 12.7% (SFT) and 13.9% (SFT + RL); the file says 2.1% and 2.3%. Check that each column
  adds up to 100% within rounding.
- `LEARNINGS.md`: add a short dated section for exps 12 to 21, each number linked to its file. Fix "Next", which still
  lists pass@k. Leave the Phase 1 numbers alone.
- `docs/results.md`: one line at the top saying this is Phase 1, with a link to the README for later results.
- `docs/reports/step-9-grpo.md`, lines 53 and 103: add a dated note that the validity gain was not confirmed on test
  (0.72 -> 0.80, p = 0.42). Do not rewrite the old text.
- `docs/HANDOFF.md`: shorten it to one page of current state and next actions. Mark claude.ai links as private.
- `CLAUDE.md` and `docs/HANDOFF.md` both say that project threads commit HANDOFF.md. Correct that: all repo changes go
  through the owner's Claude Code.

## Step 5. License and notebooks

- Add `LICENSE` (after the owner confirms) and the matching `license` field in `pyproject.toml`.
- `notebooks/kaggle_run.ipynb`, `notebooks/colab_run.ipynb` and README.md say the repo is private. Make the clone work
  without a token: use one only if it is set, and keep the code that hides it. Update the text.
- Confirm that no committed notebook has saved outputs.

## Done when

- Every number in README.md and LEARNINGS.md matches a `summary.json`, `docs/reports/final/` or the raw answers. Show the
  owner a list of number -> source.
- `pytest -q` passes and `python -m rlvr_scheduler.run configs/smoke.yaml` works in a **fresh clone and a new venv**,
  following only the README.
- All relative links in README.md open.
- The PR is open. Do not change the repo's visibility: the owner does that.

## After the owner merges

1. GitHub -> Settings -> General -> Danger Zone -> Change visibility -> Public.
2. Open the README in a private browser window and check the links, plots and install steps.
3. Turn on secret scanning and push protection under Settings (Security).
4. Put the repo link in the blog, publish it, then put the blog link in the README.
