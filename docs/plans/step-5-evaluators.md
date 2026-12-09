# Plan: step 5, `evaluators` (`BasicEvaluator`)

Status: **approved by the owner** (decisions below; `interfaces.py` change approved and applied)

## What it does

`BasicEvaluator(codec, reward, reference="optimum").run(policy, tasks) -> EvalResult`. It asks the policy for
one answer per task, grades each answer with the reward, and turns the per-task breakdowns into one row of the
results table (`Metrics`). The breakdowns are returned too, because the smoke gate checks every instance, not
the mean.

File: `src/rlvr_scheduler/evaluators/basic.py`. Test file: `tests/test_evaluators.py`.

## How one run works

1. **Check the input:** `tasks` must be non-empty with unique ids (breakdowns are keyed by id), else
   `ValueError`.
2. **Ask the policy once:** `policy.generate([codec.encode(t.question) for t in tasks], n=1,
   questions=[t.question for t in tasks])`. The policy gets questions only, never answer keys. If it doesn't
   return exactly one list of one string per task, raise `RuntimeError` (a broken policy, not a bad answer).
3. **Grade:** `breakdowns[t.id] = reward(t, text)`, the same reward the trainer uses.
4. **Score against the evaluator's own reference:** for valid answers,
   `improvement = (score_before − score_after) / (score_before − score_ref)`, computed from the breakdown's
   `score_after` and the task's answer key. Parse failures and invalid answers count as 0.
5. **Metrics** (`Metrics` docstring, over ALL n tasks):

   | field | value |
   | --- | --- |
   | `policy` | `policy.name` |
   | `n` | `len(tasks)` |
   | `parse_rate` | share with `parsed` |
   | `valid_rate` | share that parse and have `n_violations == 0` |
   | `mean_improvement` | mean of the RAW improvement (not clipped), failures as 0 |
   | `pct_optimal` | share valid with improvement ≥ 1.0 |
   | `noop_rate` | share with `is_noop` |

## Why the evaluator recomputes improvement instead of copying the breakdown's

The interface gives the evaluator its own reference so Phase 2 can train against `optimum` and report against
`best_known`. Copying `breakdown.improvement` would silently report against the *reward's* reference. Recomputing
from `score_after` keeps the two separate. In Phase 1 both are `optimum`, so the numbers are identical, and a test
checks exactly that.

## Tests (the test-writer writes them without seeing the code)

1. **Hand case (from the step 0 plan):** 4 tasks whose answers score improvement 1.0, 0.5, a parse error, and an
   invalid schedule → `mean_improvement = (1.0 + 0.5 + 0 + 0) / 4 = 0.375`, `parse_rate = 0.75`,
   `valid_rate = 0.5`, `pct_optimal = 0.25`, `noop_rate = 0`. Built with a test-local scripted policy that returns
   fixed texts: hand-01's optimum and its 0.5 answer (verified in step 3), `"MOVE nope 09:00\nEND"`, and an invalid
   move on a generated fixture found with `validate`.
2. **Smoke invariants, every fixture:**
   - `NoopPolicy`: parse 1, valid 1, mean 0.0, pct_optimal 0, noop 1; every breakdown total 0.0.
   - `SolverPolicy("cpsat")`: mean 1.0, pct_optimal 1.0; every breakdown total exactly 1.0.
   - `SolverPolicy("hillclimb")`: every per-task improvement equals `(sb − hillclimb_score)/(sb − so)` from the
     fixture record; mean equals their average; pct_optimal 0.7 (7 of 10 per the README); all in [0, 1].
3. **Raw, not clipped:** a valid answer worse than −0.4 (e.g. a tiny-05 move with raw −5.0, found with
   `validate`/`score`) contributes its raw value to `mean_improvement`, while its breakdown total is −0.4.
4. **Breakdowns:** exactly one per task id, and each equals `reward(task, text)` for the text the policy returned.
5. **The policy is called once,** with `n=1`, prompts equal to `codec.encode(q)`, and the matching questions
   (a spy policy records its arguments). It never receives a `Task` or `AnswerKey`.
6. **Same numbers as the reward in Phase 1:** with both references `optimum`, each task's evaluator improvement
   equals `breakdown.improvement` (or 0 for failures), using `RandomPolicy` to cover all tiers.
7. **Bad input:** empty `tasks` or duplicate ids → `ValueError`; a policy returning the wrong shape →
   `RuntimeError`; an unsupported reference → `ValueError` (see open question 1).
8. **Purity:** tasks equal their deepcopies after `run`.
9. **Labels:** `metrics.policy == policy.name`, `metrics.n == len(tasks)`.
10. **Disruption metrics (owner addition), from the reoptimizer's `MovedCount` and `AgentsAffected`**
    (`intraday_activity_reoptimizer.objective.disruption`), evaluated on `(question, codec.apply(decoded))`,
    averaged over valid answers only:
    - `NoopPolicy` on every fixture: `mean_moved == 0` and `mean_agents_affected == 0`.
    - hand-01, CP-SAT answer (both breaks to 11:00, the only optimum): moved 2, agents 2.
    - hand-01, single-break answer (`MOVE a0_b1 11:00`): moved 1, agents 1.
    - A run where no answer is valid (all parse errors / invalid) gives `None` for both.
    Verified by hand with the reoptimizer: `END` → 0/0, single break → 1/1, both breaks → 2/2. Note: its `diff`
    counts only real start changes, so "move to current start" counts 0.
11. **Completions:** `EvalResult.completions[task.id]` is exactly the text the policy returned.

## Gate (proposed; CLAUDE.md has no row for this step)

- Test 2 holds: no-op 0.0, CP-SAT 1.0 on every instance, hillclimb in [0, 1] and equal to its cached values,
  nothing above 1.0. This is the smoke gate minus `run.py`.
- The hand case gives 0.375 exactly.
- `pytest -q` passes in full.

## Order of work

Test-writer → owner approves each test → implementation sub-agent edits only `evaluators/` → main session runs
the suite → commit `step 5: evaluator - gate passed`, then push. The reviewer isn't required here.

## Owner decisions

1. **Evaluator reference: `optimum` only in Phase 1;** any other value raises `ValueError` ("decided in Phase 2").
2. **A valid answer below `score_opt` raises `ValueError`** naming the task id.
3. **`EvalResult.completions: dict[str, str]`** (task id → text) added to `interfaces.py`.
4. **One `generate` call for all tasks.**
5. **`Metrics.mean_moved` and `Metrics.mean_agents_affected`** added to `interfaces.py` (same change, owner
   approved): means over valid answers of the reoptimizer's own `MovedCount` and `AgentsAffected`, evaluated on
   `(question, revised)` where `revised = codec.apply(codec.decode(text, question), question)`. `None` when no
   answer is valid. Reported only; the reward is unchanged.
