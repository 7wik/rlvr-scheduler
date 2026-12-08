# Plan: step 1, `sources` (`IntradaySource`)

Status: **approved with changes** (changes folded in below)

## What it does

`load(split)` returns a list of `Task`s for a named split. Each `Task` has a question (the published
`Instance`) and an answer key (`score_before`, `score_opt`, `solution`). CP-SAT runs once per instance and
the results are cached, so training never calls the solver.

## Files

- `src/rlvr_scheduler/sources/intraday.py` (new)
- `tests/test_sources.py` (new, written first by the test-writer)
- `src/rlvr_scheduler/sources/intraday_factory.py` stays as it is

## How the YAML configures it

```yaml
source:
  name: intraday
  cache_dir: results/cache      # on Colab: a Drive folder
  cpsat_time_s: 10
  splits:
    train: {n: 50, seed: 10000}               # max_tries defaults to 20 * n
    val:   {n: 10, seed: 20000, max_tries: 300}
    smoke: {path: tests/fixtures/tiny_tasks.jsonl}   # load a frozen file, solve nothing
```

Constructor: `IntradaySource(splits: dict, cache_dir: str, cpsat_time_s: float = 10.0)`.

`intraday.py` imports `get_optimizer` at module level
(`from intraday_activity_reoptimizer.solvers import get_optimizer`), so tests can patch
`rlvr_scheduler.sources.intraday.get_optimizer`.

## Key decisions, in plain words

1. **Two kinds of split.** A `{n, seed}` split is generated. A `{path}` split is read from a frozen file in
   the same JSONL format as `tests/fixtures/tiny_tasks.jsonl`. The smoke run then uses the 10 fixtures
   directly and needs no solving, and the frozen `intraday-test-v1` later works the same way.
2. **Generation follows the fixture script's rules.** Walk seeds `seed, seed+1, …`, build each instance with
   `random_valid_instance(Random(s))`, and keep it only if it passes all three filters:
   - the published schedule is valid
   - CP-SAT (lexicographic objective) returns `OPTIMAL`
   - `score_opt < score_before`

   Stop once there are `n`. Task ids are `"{split}-{k:03d}"`. Only seeds in `[seed, seed + max_tries)` are
   tried (`max_tries` defaults to `20 * n`). If fewer than `n` tasks are found, raise a clear error
   naming the split, n, the tries used and how many were found.
3. **One public helper:** `make_task(raw, task_id, cpsat_time_s=10.0) -> Task | None`. It returns `None` for an
   instance that fails any filter, including an already-optimal one. Exposing it lets the rejection test call
   it directly.
4. **The cache uses the same format as the fixtures**, written to `cache_dir/<split>.jsonl`. When the cache
   exists, `load` reads it and doesn't solve.
   - Each cache file also records the split's `{n, seed, max_tries}` and the list of **kept seeds**. If the
     config changes, the stale cache raises an error rather than being silently reused.
   - **CP-SAT is not fully deterministic here.** The reoptimizer hard-codes `num_search_workers = 8` and
     exposes no seed (`optimize` takes only `time_limit_s`), so when several optimal schedules exist,
     `solution` may differ between runs. `score_opt` is still exact, because a proven optimum has only one
     value.
5. **Cheap integrity check when reading any file** (cache or path). Recompute `score(question).total` and
   require it to equal `score_before`, and require `score_opt < score_before`. Otherwise raise. Re-solving
   CP-SAT is left to the gate test, because doing it on every load would be too slow.
6. **Data hygiene.** If two generated splits' seed ranges `[seed, seed + max_tries)` overlap, the source
   raises an error. The tests also check that train and val share no identical instance.
7. **Unknown split name:** raises `KeyError` with the valid names in the message.

## Cache file format and errors (the exact contract tests rely on)

`cache_dir/<split>.jsonl`:
- **Line 1, the header:**
  `{"header": {"split": "train", "n": 3, "seed": 10000, "max_tries": 60, "kept_seeds": [10000, 10002, 10003]}}`
- **Lines 2+:** one task per line, in the same record format as `tests/fixtures/tiny_tasks.jsonl`
  (`id`, `seed`, `instance`, `answer` {`score_before`, `score_opt`, `solution`}, `cpsat_status`), in
  kept-seed order. `hillclimb_score` is not required.
- A `{path}` file may have no header (the fixtures don't). Its records are read the same way.
- `{path}` splits **keep the ids from the file** (e.g. `tiny-00`, `hand-01`) and **write no cache** (the file
  already is one). A relative `path` is resolved against the current working directory (plain `Path(path)`),
  and run.py and Colab run from the repo root.
- Seed ranges are half-open: `[10000, 10040)` and `[10040, …)` only touch, so they do **not** overlap.

Errors:
| Situation | Raises |
| --- | --- |
| Unknown split name | `KeyError` |
| Overlapping `[seed, seed + max_tries)` between generated splits (checked in the constructor) | `ValueError` |
| Cache header doesn't match the split's config (stale cache) | `ValueError` |
| A record fails the integrity check (`score_before` recomputed differs, or `score_opt >= score_before`) | `ValueError` |
| Fewer than `n` tasks within `max_tries` | `RuntimeError` |

## Tests (written by the test-writer, who won't see the code)

Each test comes with a one-line reason for its expected value.

1. **Gate:** on a fresh 3-task split, recomputed `score_before` matches, a CP-SAT re-solve matches
   `score_opt`, and `score_before > score_opt`.
2. **Rejection (owner's requirement):** `make_task` on hand-01 with both breaks already at 11:00 returns
   `None`. Reason: the score is 0, which can't be beaten, so `score_opt == score_before`. Also, every loaded
   task satisfies `score_opt < score_before`.
3. **Every generated task** (not `{path}` splits, because hand-01 has 2 agents):
   - ids are unique
   - there are 4–6 agents, no VIP queue and no one-offs
   - every `solution` id is movable
   - replaying `solution` gives no violations and a score of `score_opt`
4. **The cache works:**
   - a second source object reads the cache and returns equal tasks, with
     `rlvr_scheduler.sources.intraday.get_optimizer` patched to raise if called
   - two fresh cache directories with the same config produce identical files once `solution` is ignored
     (see decision 4). That includes the same kept seeds, ids, instances and scores.
   - the cache file records the kept seeds, and rebuilding each from `random_valid_instance(Random(seed))`
     gives that task's instance
5. **The `{path}` split** on `tiny_tasks.jsonl` returns tasks equal to conftest's `tiny_tasks`.
6. **Tampered or stale cache:** editing `score_before` in a cache record makes `load` raise `ValueError`.
   Reusing a cache directory with a changed `n` also raises `ValueError`.
7. **Bad config:** an unknown split raises `KeyError`, overlapping `[seed, seed + max_tries)` ranges raise an
   error, and a split that can't find `n` tasks within `max_tries` raises an error (for example `n=5`,
   `max_tries=1`, which can yield at most 1 task).
8. **Generated instances never repeat:** train and val share no identical instance (compared by a hash of
   the canonical JSON).

## Gate

From CLAUDE.md: recomputed `score_before` / `score_opt` match the cache, and `score_before > score_opt`.
That's test 1, plus `pytest -q` passing in full.

## Order of work

1. The test-writer drafts `tests/test_sources.py`.
2. The owner approves each test (its reason fits in one sentence).
3. The implementation sub-agent writes `intraday.py`, editing only `sources/`.
4. The main session runs the full suite and shows the owner the diff.
5. One commit: `step 1: sources - gate passed`.

## Owner decisions

- `{path}` split type and the stale-cache check: approved.
- Caches live under `results/` and are never committed.
- Changes: deterministic-or-ignore-solution cache comparison, kept seeds recorded, `max_tries`,
  test 3 for generated tasks only, and `get_optimizer` imported at module level for patching.
- Tests: all 17 in `tests/test_sources.py` approved. `{path}` ids are kept, relative paths resolve against
  cwd, `{path}` splits write no cache, and touching seed ranges are not an overlap.
