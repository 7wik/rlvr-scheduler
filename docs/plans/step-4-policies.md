# Plan: step 4, `policies/mock` (policies without a model)

Status: **approved by the owner** (yes to all four questions; reviewer skipped)

## What it does

Policies that answer prompts without a language model, so the codec → reward → evaluator path can run on a
CPU in seconds (DESIGN: "The MockPolicy lets steps 1–4 and 6 run on a CPU in seconds"). They also give the
baseline rows of the results table.

| Class | `name` | What it answers | Needs `questions`? |
| --- | --- | --- | --- |
| `NoopPolicy()` | `noop` | `"END"` (move nothing) | no, ignores them |
| `SolverPolicy(codec, solver="cpsat", time_s=10.0)` | `cpsat` / `hillclimb` | the solver's revised schedule as text: `codec.render(codec.diff(q, result.revised))` | yes |
| `RandomPolicy(codec, seed=0, max_moves=3)` | `random` | 1 to `max_moves` random MOVE lines that always parse (movable id, on-grid time, inside the shift, not in the past); valid or not is up to chance | yes |

All three live in `src/rlvr_scheduler/policies/mock.py`. `HFPolicy` (the real model) comes later.

## Key points

- **Policies see questions only, never answer keys.** `generate(prompts, n, questions)` has no `Task`, so even
  the CP-SAT policy solves the instance itself. Its 1.0 is earned, not copied from the cache.
- **Same path as the model.** Solver answers go through `codec.render` as text, then the reward decodes them
  like any completion. If the codec or reward were wrong, the CP-SAT row would show it.
- **Objective:** `build_objective("moved", "lexicographic")`, the same one used for `score_opt`.
- **`get_optimizer` is imported at module level** in `mock.py`, so tests can patch
  `rlvr_scheduler.policies.mock.get_optimizer` (same pattern as step 1).
- **Never pass `None` to decode** (carried from step 2): policies that need questions raise `ValueError` when
  `questions` is `None`, its length differs from `prompts`, or `prompts[i] != codec.encode(questions[i])`.
  The last check catches a misaligned batch (answering question 3 under prompt 4), which would otherwise look
  like a model failure.
- **Determinism:** hillclimb has no randomness (steepest descent, stops when nothing improves). CP-SAT's moves
  may differ between runs, but its score is always the proven optimum. `RandomPolicy` uses its own
  `random.Random(seed)`, so the same seed gives the same answers.

## Tests (the test-writer writes them without seeing the code)

Expected values come from the cached answer keys and `hillclimb_score` (both from the reoptimizer), from
`validate`/`score`, or are trivially known (`"END"`). The reward used to grade is the gated `TieredReward`.

1. **Shape:** every policy returns `len(prompts)` lists of exactly `n` strings, for `n = 1` and `n = 3`.
2. **No-op:** answers `"END"`; graded 0.0 with `is_noop` on every fixture; works with `questions=None`.
3. **CP-SAT:** graded exactly 1.0 on every fixture.
4. **Hillclimb:** graded exactly `(score_before − hillclimb_score) / (score_before − score_opt)` from the fixture
   record, so 0 ≤ reward ≤ 1, and below 1.0 on tiny-02, 03 and 06 (README).
   - **Convergence (owner check):** the exact match is only machine-independent if hillclimb stops because
     nothing improves, not because of its time limit. Measured: every fixture converges in ≤ 0.14 s against
     the 10 s limit (~75× headroom), and hillclimb has no randomness. Its `Result.status` is always
     `FEASIBLE`, so the test checks convergence directly: from the policy's answer, no single valid move of a
     movable activity (checked with `validate`) lowers the lexicographic objective key (`build_objective(
     "moved", "lexicographic")`). That makes the answer a true local optimum, whatever the machine speed.
5. **Random always parses:** every completion decodes without a `ParseError`, has 1..`max_moves` lines plus
   `END`, and no id twice. Over all fixtures with `n = 8`, both valid and invalid answers occur (checked with
   `validate`), so it exercises both tiers.
6. **Random is seeded:** same seed → identical output; two different seeds differ on at least one fixture.
7. **Bad `questions` raise `ValueError`:** `None`, wrong length, or a prompt that doesn't match its question
   (for `SolverPolicy` and `RandomPolicy`).
8. **Questions untouched:** each question equals its deepcopy after `generate`.
9. **Solver failure raises:** with `get_optimizer` patched to return a result with status `INFEASIBLE`,
   `generate` raises `RuntimeError` naming the solver and status.
10. **Names:** `NoopPolicy().name == "noop"`, `SolverPolicy(codec, "cpsat").name == "cpsat"`, `"hillclimb"`,
    `RandomPolicy(...).name == "random"` (they become the `Metrics.policy` column). An unknown solver name
    raises `ValueError` in the constructor.
11. **`test_llm_ignores_questions`:** skipped (`pytest.mark.skip("HFPolicy not built yet")`).

## Gate (proposed; CLAUDE.md has no row for this step)

- Through the real codec and reward, on every fixture: no-op = 0.0, CP-SAT = 1.0, 0 ≤ hillclimb ≤ 1 and equal
  to its cached value. This is a preview of the smoke invariants, per instance.
- `pytest -q` passes in full.

## Order of work

Test-writer → owner approves each test → implementation sub-agent edits only `policies/` → main session runs
the suite → commit `step 4: mock policies - gate passed`, then push. The reviewer isn't required for this
step (CLAUDE.md requires it only for the codec and the reward); I'd skip it unless you want it.

## Open questions for the owner

1. **Include `RandomPolicy`?** Recommend **yes**. It's ~20 lines, and it's the only no-model policy that
   produces invalid answers, so the evaluator's valid-rate and the −0.5 tier get exercised before a model
   exists. It also stands in for "a model" in the GRPO plumbing tests later. It is not part of the smoke gate.
2. **`n > 1` for solvers.** Recommend **solve once per question and repeat the text `n` times**. Re-solving
   costs up to 10 s each for CP-SAT and adds nothing (same score).
3. **Solver failure** (status not `OPTIMAL`/`FEASIBLE`, or `diff` can't express the answer). Recommend
   **raise**, matching the reward's "crash loudly" decision: a broken baseline row should stop the run, not
   quietly turn into `"END"`.
4. **Solver time limit.** Recommend `time_s=10.0`, matching the fixtures' CP-SAT limit, so the CP-SAT row is
   the same solve that produced `score_opt`.

## Owner decisions after implementation

- **`RandomPolicy` returns `"END"` when no move is possible:** no movable activities, or no movable activity
  has a valid on-grid start inside its shift. Activities with no valid time are skipped and the pick is made
  from the rest. Doing nothing is the correct answer then, so it must not raise. Tested on a hand-built
  question with nothing movable (graded 0.0 with `is_noop`).

## Carried to Phase 2

- RandomPolicy is MOVE-only; Phase 2 SET needs its own.
