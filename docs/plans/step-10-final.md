# Plan: step 10, final test table (evaluation only)

Status: **approved** (the owner's spec, 2026-12-09).

**Rule: the test set is evaluated exactly once.** No changes to models, configs or checkpoints after seeing the
test numbers.

## 1. Step-0 consistency checks, first in the final job

The job 2 merge cell is already fixed (`b6a5b0d`). Its step-0 checks move into `JOB = 'final'`, which runs them
after the clone and before any install or test evaluation. They read, from the attached input datasets:
- `rlvr-tiny-grpo` (job 2's output): `results/tiny-sft-rl/sft+rl/grpo/grpo_select.json` and
  `results/tiny-rl-only/rl-only/grpo/grpo_select.json`;
- `rlvr-tiny-sft` (job 1's output): `results/tiny/metrics.json`.

Checks:
- sft+rl step 0 equals sft-only;
- rl-only step 0 equals qwen-0.5b-zeroshot.

Compared on mean_improvement, parse_rate, valid_rate and noop_rate, within an absolute tolerance of 1e-9. Any
mismatch stops the job before the test set is touched. The results go to
`/kaggle/working/results/final/step0_checks.json`, together with the kept checkpoints chosen for each GRPO row.

## 2. Final evaluation job

`configs/final_kaggle.yaml`:
- `eval_split: test` and `final_table: true`;
- the only split is `test: {path: data/intraday-v1/test.jsonl}` (50 tasks);
- no trainers; greedy decoding; one pinned GPU.

Rows:
- noop and qwen-0.5b-zeroshot;
- sft-only: adapter = the SFT kept checkpoint;
- rl-only: adapter = its kept GRPO checkpoint;
- sft+rl: adapter = `[SFT kept checkpoint, sft+rl kept GRPO checkpoint]`, loaded as in training (merge the first,
  then load the second);
- hillclimb and cpsat.

The kept GRPO checkpoints are read from each row's `grpo_select.json`. The notebook links them to fixed paths
(`/tmp/rlvr-kept/rl-only`, `/tmp/rlvr-kept/sft+rl`), so the committed config never changes. Paths are checked
before installing.

### Code changes (test-writer first)

- `HFPolicy(adapter=...)` accepts a path or a list of paths. With a list, every adapter except the last is
  loaded and merged into the weights in order; the last stays a PEFT adapter. A single path behaves as today.
  `self.adapter` stores what was given.
- `src/rlvr_scheduler/stats.py`, standard library only:
  - `per_task(records, row)` gives `{task_id: (improvement, valid)}`. Improvement is the raw improvement when
    valid, else 0, matching `Metrics.mean_improvement`. Valid means parsed with 0 violations.
  - `bootstrap_ci(values, n_resamples=1000, seed=0)` gives `(mean, lower, upper)` as a 95% percentile interval.
  - `paired_bootstrap_ci(a, b, n_resamples=1000, seed=0)` resamples the same task ids for both rows. It gives
    the mean difference a − b, the lower and upper bounds, and `real` = the interval excludes 0.
  - `step0_checks(...)` compares the step-0 evals with the job 1 rows.
  - The CLI `python -m rlvr_scheduler.stats <config>` reads `output_dir/tasks.jsonl` and writes
    `stats.json` and `stats.md`.
- The `stats` section of the config sets n_resamples 1000, seed 0, and these comparisons: sft+rl − sft-only,
  sft-only − zero-shot, sft+rl − rl-only, sft+rl − hillclimb, each for mean improvement and valid rate.

The method: 95% confidence intervals from a paired bootstrap over test instances (1,000 resamples; Efron 1979,
Koehn 2004).

### Outputs

`results/final/`: `table.md`, `metrics.json`, `tasks.jsonl`, `stats.json`, `stats.md`, `step0_checks.json`.

## 3. After the results come back (they go in `docs/reports/final/`)

- Record the step-0 results in `docs/reports/step-9-grpo.md`.
- Write `docs/reports/step-10-final.md`.
- Update `docs/results.md` (test first; val relabelled as development results).
- Rewrite `README.md`.
- Fill in DESIGN.md's carry-over table.
- Commit "results: final test table + README" and push.
