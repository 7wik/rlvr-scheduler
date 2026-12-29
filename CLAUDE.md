# CLAUDE.md — rlvr-scheduler

Train a small LLM (Qwen2.5-0.5B + LoRA) with SFT and GRPO (via TRL) to repair intraday schedules, using the
`intraday-schedule-reoptimizer` validator, scorer and CP-SAT solver as the verifiable reward.
The full design is in `DESIGN.md`. Read it before starting any task, and treat it as the source of truth.

## Current state

`docs/HANDOFF.md` is the one copy of the current state and next actions. Read it at the start of a session.
It lives only in this repo. All repo changes, HANDOFF.md included, go through the owner's Claude Code; claude.ai
project threads suggest changes but do not commit.

## How we work

- **The owner is learning.** Explain key decisions in plain words. Prefer small, readable code over clever code.
- **Lightweight code (owner, 2026-12-23):** from here on, write the least code that answers the question, so the
  owner can follow everything. Reuse what exists; no new modules, classes, options, flags or safety checks the
  experiment doesn't need; a short script or notebook cell over a framework. Explain in plain words what it does.
- **Plan first.** For any new component, propose a short plan and wait for approval before writing code.
- **One sub-agent per component**, in this order: `sources` → `codecs` (generic `EditCodec`) → `rewards` →
  `policies/mock` → `evaluators` → `run.py` + `configs/smoke.yaml`.
  - Each sub-agent gets only: its section of `DESIGN.md`, `src/rlvr_scheduler/interfaces.py`, and `tests/fixtures/`.
  - It edits only its own folder and its own test file.
  - It returns a short summary of decisions and a diff, not full files.
- **Never change `interfaces.py`** without the owner's explicit approval. If a contract seems wrong, stop and report.

## Tests

- Tests are written **before** the implementation, by a separate test-writer sub-agent that has not seen the code.
- Expected values come only from the reoptimizer (`validator.validate()`, `scorer.score()`, the `cpsat` solver)
  or from tiny cases worked out by hand. Never derive expected values from the code under test.
- Never edit a test to make it pass. If a test looks wrong, stop and explain why.
- The owner approves each test only when the reason for its expected value can be stated in one sentence.

## Gate checks (must pass before the next step starts)

| Step | Passes when |
| --- | --- |
| `interfaces.py` | Owner has read and approved it |
| Generator + cache | Recomputed `score_before` / `score_opt` match the cache; `score_before > score_opt` |
| `EditCodec` round trip | CP-SAT answer → edit lines → parse → apply → no violations, score == `score_opt` |
| `EditCodec` negatives | Unknown id, off-grid time, duplicate, non-movable, missing `END` all rejected |
| Reward | Bad parse −1.0, invalid −0.5, no-op 0.0, optimum 1.0 exactly |
| Smoke run | `python -m rlvr_scheduler.run configs/smoke.yaml` prints the table; no-op = 0; 0 ≤ hillclimb ≤ 1; cpsat = 1.0; nothing above 1.0 |

`score_opt` is computed with the lexicographic objective (coverage first), so it is the minimum coverage score.
`greedy` is not used in Phase 1: it only places one-offs, so on these instances it equals no-op.

Run the full suite with `pytest -q` after every component.

## Commits

- After a step's gate check passes (and the owner has confirmed it), make exactly one commit for that step.
  You are authorized to commit at that point without asking again.
- Message: `step N: <component> - gate passed` plus a one-line summary of what was verified.
- Stage only that step's code and tests (`git add <paths>`, never `git add -A`). Never commit checkpoints,
  results, `.venv` or secrets.
- If a remote is configured, push the branch after each commit (never main). Never force-push.

## Rules for new work (from Dec 14)

- Phase 1's build order above is history. For new work: one sub-agent per experiment or module, following its
  brief in `docs/plans/`. The other rules (plan first, tests first, never edit a test to pass) still hold for
  shared code.
- **Lighter experiments (owner, 2026-12-23), from exp 15 on:** each experiment is one notebook in
  `experiments/NN-name/` that imports the existing reward, codec and sampling code. No new `src/` modules, and no
  new tests unless shared code changes (then tests first, as above). Still required: the decision rule committed
  before the run, the sha256 checks, the GPU timing check, `summary.json`, and never a test split. Instead of a
  test suite, show the owner a handful of example inputs and outputs before the GPU run.
- Experiments (D7): each gets `experiments/NN-name/` with a README (status + result line, goal, setup, decision
  rule, observations, conclusion) and `summary.json`. Commit the decision rule before any run.
- Frozen data: never regenerate or edit `data/intraday-v1/` or `data/intraday-v2/`; check their sha256 against
  the data README before a run. Test sets are evaluated exactly once.
- GPU budget: before any GPU run, run a 5-task timing check and print the projected total; stop and ask if it
  is over the budget in the brief. Every plan says which steps need a GPU or retraining.
- Branches: agents work on a branch and open a PR; Satwik merges. Never push to main.
- Stats: use library functions, never hand-rolled versions. McNemar: `statsmodels` `mcnemar(table, exact=True)`;
  paired bootstrap: `scipy.stats.bootstrap` where it fits. (Neither is a declared dependency yet: ask first.)
- CI: there is no CI yet. Every PR must pass `pytest -q` locally (GPU/Colab tests skip themselves);
  adding a GitHub Actions job that runs `pytest -q` on each PR is a suggested next step.

## Conventions

- Python 3.11+, type hints, dataclasses. No new dependencies without asking.
- Config-driven: components are picked by name in YAML via `registry.py`; `device` and `dtype` live in config.
- Must run on Google Colab (free T4): fp16, LoRA, small batches, checkpoints saved to Drive, resumable runs.
- Same reward for all three training runs (SFT only, RL only, SFT + RL). Track no-op rate in every run.
- For SFT + RL: merge the SFT LoRA into the base weights, then start a fresh LoRA for GRPO.

## Public benchmarks (Phase 2) — what changes

Same code, different config plus per-task adapters. See DESIGN.md, "Fine-tuning for a public benchmark".
- `task`: `intraday` (MOVE) → `nrrp` (SET schema).
- `source.train` / `source.val`: generated instances in the benchmark's format, labeled by our CP-SAT model.
- `source.test: public`: the official public instances, **evaluation only — never train, tune or pick checkpoints on them.**
- `reward.reference`: `optimum` on generated training instances (`best_known` if CP-SAT times out).
- `eval.reference`: `best_known` (published cost or best solver result).
- New adapters before any Phase 2 run: SET schema, `list_ids`, `apply`, validator + scorer, CP-SAT model.

## Out of scope this week

Agent version (solver as a tool), models above 3B, one-off placement, public benchmarks (Phase 2).
