# Plan: step 3, `rewards` (`TieredReward`)

Status: **approved by the owner (with the test 3 fallback and decisions below)**

## What it does

`TieredReward(codec, reference="optimum")(task, text) -> RewardBreakdown`. It turns one completion into one
number, plus the breakdown behind it, using the tiers in DESIGN.md:

| Outcome | `total` |
| --- | --- |
| Doesn't parse (any `ParseError`) | **−1.0** |
| Parses, but `validate()` finds violations | **−0.5** |
| Valid | **clip(improvement, −0.4, 1.0)** |

`improvement = (score_before − score_after) / (score_before − score_ref)`. With `reference: optimum`,
`score_ref = score_opt`, so a valid no-op scores exactly 0.0 and the optimum scores exactly 1.0.

This is the number GRPO trains on in all three runs (SFT only, RL only, SFT + RL), so a mistake here quietly
ruins every run. As with the codec, the reviewer sub-agent checks it before you see it.

## Files

- `src/rlvr_scheduler/rewards/tiered.py` (new)
- `tests/test_rewards.py` (new, written first by the test-writer)

Config (at the run.py step): `reward: {name: tiered, reference: optimum}`.

## How one call works

1. **Decode:** `codec.decode(text, task.question)`. If it returns a `ParseError`, return
   `RewardBreakdown(total=-1.0, parsed=False, error=<code>)` right away. `apply` is never reached (carried
   over from the codec review: `apply` trusts its edits).
2. **Apply and validate:** `revised = codec.apply(edits, question)`, then `violations = validate(revised)`
   and `score_after = score(revised).total`.
3. **No-op:** `is_noop` is true when no activity's start differs between `revised` and the question. This
   also covers "moved to the time it already had".
4. **Invalid:** if there are any violations, `total = -0.5`, with `n_violations` and `score_after` filled in
   (useful to see *how* wrong it was) and `improvement = None`.
5. **Valid:** compute `improvement` against the chosen reference. `total = clip(improvement, -0.4, 1.0)`.
   The breakdown keeps the **raw** `improvement`; only `total` is clipped (DESIGN: "clip only for the reward,
   report the raw value").

The reward is a pure function. It never changes `task` (the codec already guarantees `apply` doesn't), and
the same `(task, text)` always gives the same breakdown.

## References (`reward.reference`, from DESIGN.md "When the optimum is unknown")

| reference | `score_ref` | Phase 1 use |
| --- | --- | --- |
| `optimum` (default) | `answer.score_opt` | yes |
| `best_known` | `answer.best_known` | Phase 2; improvement may exceed 1.0 |
| `bound` | `answer.bound` | Phase 2 |
| `none` | improvement = (before − after) / before | no solver |

- An unknown name raises `ValueError` in the constructor.
- If the chosen reference's value is `None` on a task, the call raises `ValueError` naming the task and the
  reference.
- For `none`, `score_before > 0` is guaranteed: the source keeps only `score_before > score_opt >= 0`.

## Tests (the test-writer writes them without seeing the code)

1. **Gate, the four exact values on every fixture:**
   - a bad parse (unknown id, missing END) gives `-1.0`
   - an invalid schedule gives `-0.5`. Most fixtures can be made invalid by moving a movable lunch outside its
     3h–6h window, or breaking break/lunch spacing, while staying inside the shift and on the grid. The test
     confirms the edit is invalid with `validate()`. hand-01 can't be made invalid with MOVE (one break per
     agent and no fixed events), so it's skipped for this case.
   - `"END"` gives exactly `0.0`
   - the rendered cached solution gives exactly `1.0`
2. **Partial credit, worked by hand on hand-01:**
   - moving only `a0_b1` to 11:00 leaves a shortfall of 1 at 09:00, so `score_after = 1` and
     improvement = (4 − 1) / (4 − 0) = **0.75**
   - breaks at 10:00 and 10:30 leave two shortfalls of 1, so `score_after = 2` and the reward is **0.5**
3. **Clipping below:** find a fixture and a single valid move that makes the score worse (search with
   `validate` and `score`, never with the reward). `total == max(-0.4, raw)` and the breakdown keeps the raw
   value. At least one case should have raw < −0.4.
   - **Fallback (owner addition):** if no fixture has a single valid move with raw < −0.4 under `optimum`,
     take any fixture with a valid move that worsens the score (found with `validate`/`score`) and grade it
     with a hand-built `AnswerKey`: reference `best_known`, `best_known = score_before − 1`. The denominator
     is 1, so raw = −(score_after − score_before) ≤ −1.0. Check `total == −0.4` and that the breakdown keeps
     the raw value.
4. **Grade by score, not by `solution`:** the solution plus one extra "move to current start" line still
   gives 1.0.
5. **Breakdown fields for each tier:**
   - parse error: `parsed=False`, `error` set, `n_violations`/`score_after`/`improvement` all `None`
   - invalid: `n_violations == len(validate(applied))`, `score_after` set, `improvement=None`
   - valid: `n_violations == 0` and the raw improvement
6. **`is_noop`:** true for `"END"` and for "move to current start" (total 0.0). False for a real move.
7. **References on hand-built `AnswerKey`s for hand-01:**
   - `none`: the partial answer gives (4 − 1) / 4 = 0.75
   - `best_known=2`: raw (4 − 1) / (4 − 2) = 1.5, while `total` is clipped to 1.0
   - `bound`: same arithmetic as `best_known`
   - a missing value raises `ValueError`
   - an unknown reference name raises `ValueError`
8. **Decode before apply (carried over from step 2):** with `codec.apply` patched to raise, every
   parse-error text still returns −1.0. So `apply` is never reached without a successful decode.
9. **Purity:** the question equals its deepcopy after many calls, and calling twice gives equal breakdowns.
10. **Tier order:** for any fixture, worst valid (−0.4) > invalid (−0.5) > parse error (−1.0). This is checked
    on the actual returned values from tests 1 and 3.
11. **Beating the optimum raises (decision 1):** hand-01 with a hand-built `AnswerKey(score_before=4,
    score_opt=2, ...)` and the optimal answer (both breaks at 11:00, score 0) raises `ValueError` under
    `optimum`. The same answer under `best_known=2` does not raise: raw (4 − 0) / (4 − 2) = 2.0, `total` 1.0.
12. **Tier values are constructor arguments (decision 2):** defaults are −1.0 / −0.5 / −0.4 / 1.0. A custom
    `invalid=-0.45` makes an invalid answer return exactly −0.45. Misordered tiers (e.g. `invalid=-1.5`, or
    `valid_floor=-0.6` below `invalid`) raise `ValueError` in the constructor.

## Gate (CLAUDE.md)

- Bad parse −1.0, invalid −0.5, no-op 0.0, optimum 1.0, exactly. That's test 1.
- `pytest -q` passes in full.
- The reviewer sub-agent reads the diff before the owner sees it.

## Order of work

1. The test-writer writes `tests/test_rewards.py`.
2. The owner approves each test.
3. The implementation sub-agent edits only `rewards/`.
4. The reviewer reads the diff.
5. The main session runs the suite and reports to the owner.
6. One commit: `step 3: reward - gate passed`, then push.

## Owner decisions

1. **A valid answer scoring below `score_opt` with `reference: optimum` raises `ValueError`.** It most likely
   means another validator gap, and it must stop training. `best_known` and `bound` never raise for this.
2. **Tier values are constructor arguments** (`parse_error=-1.0`, `invalid=-0.5`, `valid_floor=-0.4`,
   `valid_ceiling=1.0`), and the constructor checks `parse_error < invalid < valid_floor < 0 < valid_ceiling`.
3. **No catch-all `try/except` in Phase 1.** Bad instances and caches crash loudly; DESIGN's per-call timeout
   stays in "Later".
4. **Test 3 fallback** with a hand-built `best_known = score_before − 1` key (see test 3).
5. **Error messages (owner addition).** Both reward errors, "reference ≥ score_before" and "valid answer below
   the optimum", name the task id and include the completion text, so a crash points at the exact case.
6. **Reference ≥ score_before raises `ValueError`, built now.** A reference that isn't strictly better than the
   published schedule means a broken answer key. Dividing by it would crash (equal) or silently flip the sign
   (greater), so the reward stops instead. A smoothing constant ε was considered and rejected: it breaks the
   exact 0.0 / 1.0 gate values, rewards any tiny gain with full marks when the denominator is ~ε, and does not
   fix the negative-denominator case.

## Carried to Phase 2 (decide then, don't build now)

- **Evaluation on public instances is different from training.** For *training data*, keep raising when the
  reference is ≥ `score_before`. But on public evaluation instances, `score_before ≤ reference` can be
  legitimate: the published schedule may already be optimal, or better than a weak `best_known`. For
  evaluation, use a branch instead of raising:
  - `score_after ≤ score_before` gives 1.0;
  - a worse answer is graded against `max(score_before, 1)`.
- Test 7 (`none`) was tightened after review: graded against a key with `score_opt=2`, so the `none` formula
  (0.75) and the `optimum` formula (1.5) give different answers.
