# Plan: step 2, `codecs` (generic `EditCodec` + intraday schema)

Status: **approved with changes** (see "Owner decisions" at the end)

## What it does

Implements the `Codec` contract from `interfaces.py`:

- `encode(question)`: the prompt text
- `decode(text, question)`: either `Edits` or a `ParseError`
- `apply(edits, question)`: a new `Instance`
- `render(edits)`: edit lines followed by `END`
- `diff(question, revised)`: a solver's answer turned into `Edits`

The codec only ever sees the question, never the answer key. Every reward call goes through `decode` and
`apply`, so a mistake here would make training silently wrong. For that reason the reviewer sub-agent checks
this component before you see it.

## Files

- `src/rlvr_scheduler/codecs/edit_codec.py`: the generic part. It loads the schema, parses lines, checks
  types, handles `END`, and implements `render`.
- `src/rlvr_scheduler/codecs/intraday.py`: the intraday adapter (DESIGN.md's "three small adapters"). It
  provides `encode`, `list_ids`, `grid`, `apply` and `diff`.
- `src/rlvr_scheduler/codecs/tasks/intraday.yaml`: the schema.
- `tests/test_codecs.py`: written first, by the test-writer.

Constructor: `EditCodec(task: str = "intraday")`. It reads `tasks/<task>.yaml` and picks the adapter
registered under that name. Phase 2 adds `nrrp.yaml` plus an `nrrp` adapter, and the parser stays as it is.

## Schema (`tasks/intraday.yaml`)

```yaml
verb: MOVE
fields:
  - {name: activity, type: id,   from: movable_activities}
  - {name: start,    type: time, grid: placement}   # TimeGrid.step = gcd(interval_minutes, durations)
```

Phase 1 implements only the `id` and `time` field types. `int` and `enum` arrive with the `SET` schema in
Phase 2, so no code is written for them now.

## Output format the parser accepts

```
MOVE a3_b1 10:45
MOVE a1_lunch 12:30
END
```

Parsing rules, in plain words:

1. Each line has leading and trailing whitespace stripped (this also removes `\r`), and blank lines are
   skipped.
2. Parsing stops at the first line that is exactly `END`. **Everything after `END` is ignored** (see open
   question 1).
3. A line's first token is the verb, and it must match exactly (`MOVE` in upper case). The line must have
   exactly 1 + (number of fields) tokens, separated by whitespace.
4. A time must be `HH:MM` with exactly two digits each, hours 00–23 and minutes 00–59. It is read as clock
   time on the reoptimization date, in the instance's timezone (all Phase 1 instances fit inside one day).
5. Errors are reported for the **first** bad line, using a 1-based line number. `missing_end` has
   `line=None`.

| Code | When | Example |
| --- | --- | --- |
| `bad_line` | wrong token count, malformed time (`9:00`, `10:7`, `25:00`) | `MOVE a3_b1` |
| `unknown_verb` | first token isn't the schema's verb or `END` | `move a3_b1 10:45`, `SHIFT …` |
| `unknown_id` | the id isn't any activity in the question | `MOVE zz_b9 10:45` |
| `not_movable` | the activity exists but `is_movable` is false (fixed, or already started) | tiny-00's `a2_b1` |
| `off_grid` | the time isn't on the placement grid | `10:07` on a 15-minute grid |
| `out_of_range` | new start before `reoptimization_time`, or `[start, end)` not inside the agent's shift | hand-01 (shift 08:00–14:00, reopt 08:30): `MOVE a0_b1 14:00` ends 14:15, past the shift; `MOVE a0_b1 08:15` is before reopt. (`13:45` is fine: it ends exactly at 14:00.) |
| `duplicate` | the same activity is moved twice (the error points at the second line) | two `MOVE a3_b1 …` lines |
| `missing_end` | no `END` line | `MOVE a3_b1 10:45` with nothing after it |

The checks on a line run in this order: token count, verb, id known, id movable, time format, grid, range,
duplicate. So a line with several problems always gets the same code.

**Why `out_of_range` exists (an important finding):** the reoptimizer's validator never checks that an
activity lies inside its agent's shift. I moved a hand-01 break to 15:00, after its 14:00 shift end, and got
**0 violations, with the score dropping from 4 to 1**. That's a free reward hack, so the codec rejects it,
as DESIGN.md's guardrails ask ("times outside the shift"). Moving into the past (before
`reoptimization_time`) is rejected for the same reason: CP-SAT and hillclimb never place anything there.

## `apply`, `render`, `diff`

- **`apply`** builds a new activity list. Each moved activity is copied with
  `dataclasses.replace(a, start=s, end=s + (a.end - a.start))`, and the result is
  `dataclasses.replace(question, activities=new_list)`, the same way the reoptimizer's hillclimb does it.
  The question is never mutated. An id that isn't in the question raises `ValueError`, because decode should
  have caught it.
- **`render`** writes one `MOVE <id> <HH:MM>` line per edit, sorted by activity id, then `END`. Empty edits
  render as just `END`. `decode(render(e), q) == e` for any edits that decode cleanly.
- **`diff`** takes every movable activity whose start changed and emits an edit for it. If `revised` changes
  something MOVE can't express (a fixed or non-movable activity moved, a duration changed, an activity added
  or removed), it raises `ValueError` rather than silently dropping the change.

## The prompt (`encode`)

The goal is about 1k tokens or less (the T4 budget in DESIGN.md), with the same question always giving
exactly the same text. Its sections are:

```
Reoptimization at 13:45. Grid: 15 min. Move breaks/lunches that have not started to reduce understaffing.

Rules:
- Breaks are 15 min, lunches 30 min; keep each activity's duration.
- Lunch starts 3h-6h after shift start.
- 2-break agents: one break before lunch, one after.
- At least 30 min between an agent's breaks/lunch.
- No overlap with fixed events. Stay inside the shift. Only listed movable ids may move.

Queues (weight; from 13:45, required/productive per interval, * = short):
billing w=2: 13:45 2/2 14:00 2/1* 14:15 2/1* ...
support w=1: ...

Agents:
a0 billing 08:00-16:00 | fixed: - | done: a0_b1 break 09:15 | movable: a0_lunch lunch 13:00(30) a0_b2 break 15:00(15)
...

Answer with one line per move, "MOVE <id> <HH:MM>", then END. Unlisted activities stay as they are.
```

- **The rule lines are built from the question's own policy values**, never typed in as numbers:
  `question.break_minutes`, `question.lunch_minutes`, `question.lunch_earliest`, `question.lunch_latest` and
  `question.min_gap`. These are the reoptimizer's `core/constants.py` values, which `validate()` also uses,
  so the prompt can't state a rule the validator doesn't enforce.
- **Productive counts** come from the scorer's own counting rule, `scorer._productive`. That way the numbers
  in the prompt can never disagree with how the reward scores the result. It is a private function, so a
  test pins it: for every fixture, the `*` intervals must be exactly the intervals in `score(q).shorts` at or
  after the reoptimization time.
- **Activities that already started** are shown as `done` (not movable). They still matter for the 30-minute
  spacing rule.
- **The full staffing curve from the reoptimization time onward** is shown (see open question 3).

## Tests (the test-writer writes them without seeing the code)

1. **Gate (round trip):** for each of the 10 fixtures, the answer key's `solution` is replayed into a revised
   Instance. Then `render(diff(q, revised))` → `decode` → `apply` gives `validate == []` and
   `score == score_opt`. The same check also runs on a fresh CP-SAT `Result.revised` for 3 fixtures.
2. **Hillclimb also round-trips:** `render(diff(q, hillclimb.revised))` → decode → apply gives a score equal
   to the fixture's cached `hillclimb_score`.
3. **Negatives:** each error code on a real fixture or a hand edit (unknown id, off-grid, duplicate,
   non-movable, missing END, bad_line variants, unknown_verb, out_of_range both after the shift end and before
   reoptimization). The test checks the returned `ParseError.code` and `line`.
4. **No-op:** `"END"` gives `Edits(())`, and applying it gives an Instance equal to the question but a
   different object. Moving an activity to its current start also parses.
5. **`apply` never mutates the question (owner's requirement):** take a deepcopy snapshot, apply the
   solution edits and a few others, then check `question == snapshot`.
6. **`render` is order-independent (owner's requirement):** shuffled edits give identical text. Exact
   expected text for hand-01:
   `"MOVE a0_b1 11:00\nMOVE a1_b1 11:00\nEND"`.
7. **Round trip in the other direction:** `decode(render(e), q) == e`.
8. **Parsing details:**
   - surrounding whitespace and blank lines are accepted, and text after `END` is ignored
   - the first error wins
   - line numbers are 1-based
9. **`diff` raises `ValueError`** when a non-movable activity is changed.
10. **The prompt:**
    - it's deterministic
    - it contains every movable id and no `done` id is offered as movable
    - the `*` intervals equal `score(q).shorts` at or after the reoptimization time
    - hand-01's prompt shows `09:00 2/0*` (worked out by hand: both agents are on break at 09:00)
    - every fixture prompt is at most 4,000 characters (about 1k tokens)
    - the rule lines show the reoptimizer's values: the prompt contains `15 min` breaks, `30 min` lunches,
      lunch `3h`–`6h` after shift start, and `30 min` spacing, as given by `constants.BREAK_MINUTES`,
      `LUNCH_MINUTES`, `LUNCH_EARLIEST`, `LUNCH_LATEST` and `MIN_GAP`. The test reads these constants and
      doesn't type the numbers itself.

## Gates (from CLAUDE.md)

- **Round trip:** CP-SAT answer → edit lines → parse → apply gives no violations and score == `score_opt`.
  That's test 1.
- **Negatives:** unknown id, off-grid time, duplicate, non-movable and missing `END` are all rejected. That's
  test 3.
- `pytest -q` passes in full.
- **Reviewer sub-agent:** it reads the diff against DESIGN.md and CLAUDE.md. Its findings come to you together
  with the diff.

## Order of work

1. The test-writer writes `tests/test_codecs.py`.
2. The owner approves each test.
3. The implementation sub-agent edits only `codecs/`.
4. The reviewer reads the diff.
5. The main session runs the suite and reports to the owner.
6. One commit: `step 2: EditCodec - gate passed`.

## Owner decisions

1. Text after `END` is **ignored**.
2. `out_of_range` is a **parse error** (−1.0).
3. The prompt shows the **full staffing curve** from the reoptimization time onward.
4. Importing `scorer._productive` is OK, pinned by the test in item 10.
5. `pyproject.toml` pins the reoptimizer to commit `7bc0fe71b709b3614b8e05d6826992d676b9a094`, because the
   caches, the factory and `_productive` depend on it. This change goes in the step 2 commit.
6. **If test 1 or 2 fails with `out_of_range`**, CP-SAT or hillclimb is exploiting the missing shift check.
   **Stop and tell the owner. Do not loosen the codec.**
7. The prompt's rule lines are built from the reoptimizer's policy values (see "The prompt" and test 10).
8. Tests: all 46 in `tests/test_codecs.py` are approved. Clarifications:
   - **Line numbers count every line**, blank ones included (the number you'd see in an editor).
   - **`decode` keeps line order.** Only `render` sorts.
   - **A move to the current start is kept as an `Edit`.** Deciding whether an answer is a no-op is the
     reward's job (`is_noop` = no start changed).
   - **A bad line wins over `missing_end`.** Lines are checked in order, and `missing_end` can only be known
     at the end.
   - **Prompt layout the tests rely on:**
     - each queue's whole curve sits on ONE line that starts with the queue id (e.g. `billing w=2: …`)
     - each interval is written `HH:MM req/prod`, with a trailing `*` when short
     - movable ids appear after the last `movable:` on an agent line, and no line other than agent lines
       contains `movable:`
   - **"Not movable" in the prompt** covers fixed events as well as activities that already started.
9. **After review** (the reviewer found no reward-breaking bugs):
   - The two loose prompt tests were tightened. `test_prompt_rule_values_from_constants` now anchors each
     value to its rule sentence, and `test_prompt_header_values` checks the header line itself.
     Verified by mutation:
     - "Breaks are 99 min" alone fails the rules test
     - deleting the spacing line alone fails the rules test
     - breaking the header fails the header test
     - the code was restored byte-for-byte afterwards
   - **Phase 1 assumption check:** `encode` and `decode` raise
     `ValueError("Phase 1 assumption violated: ...")` if an instance has more than one timezone offset, or
     if `reoptimization_time` or a shift edge is off the placement grid. There are 7 tests: each of the 3
     cases for both `encode` and `decode`, plus one checking that all fixtures pass. `decode` still never
     raises on bad *text*. It raises only for a bad *instance*.
   - The `apply` docstring notes that it shares `agents`, `queues`, `staffing_requirements` and
     `one_off_requests` with the question, so never mutate those on the result. It also notes that `apply`
     trusts its edits, so always decode first.

## Carried to later steps

- **rewards:** always `decode` before `apply`. `apply` trusts its edits and does not recheck movable, grid or
  range. Add a test showing the reward never reaches `apply` without a successful `decode`.
- **policies:** never pass `None` to `decode` (it raises `AttributeError`). The policy wrapper must turn an
  empty or failed generation into `""`, which decodes as `missing_end`.
- **Phase 2 / new data sources:** the codec assumes one timezone offset, one date, and
  `reoptimization_time` and shift edges on the grid. The new check makes violations loud. A new source should
  also check this when it generates or loads data.
- **Design note (not a codec bug):** the prompt doesn't state the score formula (weight × shortfall²). It
  can be reconsidered if the model struggles to rank moves.
  **Update (owner decision, before any training):** the prompt now states it as the last rule line,
  "Cost = sum over intervals of weight × shortage²; lower is better." A test checks it against `score()` on
  hand-01. Any later prompt change means retraining.
