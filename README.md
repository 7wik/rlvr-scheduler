# rlvr-scheduler

How much of an exact solver's skill can a very small language model learn? This repo trains Qwen2.5-0.5B-Instruct to
repair contact-center schedules, using a CP-SAT solver to create and grade the training data.

**Result:** on 200 validation schedules, the first answer matches the solver's best score 51% of the time, up from
14% for the first SFT + RL model. It recovers 60% of the coverage the solver recovers, up from 29%.

**This is a study of how small models learn, not a replacement for a solver.** A simple local search recovers 96%.

Read the story: [Teaching a tiny language model to repair schedules like a solver](https://7wik.github.io/posts/small-model-solver/)

| Model | Training schedules | Best answer | Coverage recovered |
| --- | --- | --- | --- |
| SFT | 500 | 15% | 31% |
| SFT + RL | 500 | 14% | 29% |
| Answers only + RL | 8,000 | 31% | 56% |
| Curriculum | 8,000 | 50% | 54% |
| **Curriculum + RL** | 8,000 | **51%** | **60%** |
| Simple local search | none | 88.5% | 96% |
| CP-SAT | none | 100% | 100% |

First (greedy) answer, 200 validation schedules, one training run per model. These schedules were also used to
choose what to try next. The final test set for these models has not been run. Best answer = the answer's score equals
CP-SAT's. Coverage recovered = (mean cost before − mean cost after) / (mean cost before − mean CP-SAT cost); an invalid
answer leaves the schedule unchanged. Source: [exp 21's greedy table](experiments/21-grpo-8000/README.md#results).

## The task

A contact center's published schedule leaves some 15-minute slots understaffed. The model reads the schedule as text
and answers with `MOVE <activity> <HH:MM>` lines, which move breaks and lunches that haven't started yet. The answer is
applied and judged by the [`intraday-schedule-reoptimizer`](https://github.com/7wik/intraday-schedule-reoptimizer):
its validator checks the rules, and its scorer measures the understaffing cost (Σ weight × shortage²). The reward is
−1 for an unreadable answer, −0.5 for an invalid one, 0 for no change and 1.0 for CP-SAT's optimum. Training is LoRA
SFT and GRPO (TRL) on free T4 GPUs (Colab, Kaggle).

## What we learned

- **RL alone learned to change nothing.** GRPO from the base model answered `END` on every schedule within 13 steps:
  unreadable answers score −1, so "no change" (0) wins early ([Phase 1](docs/results.md)).
- **The model could not look up a slot.** It read the schedule well (92–94%), but could not find the right slot's gap
  ([exp 14](experiments/14-skill-check/README.md)); writing the numbers into the prompt hurt
  ([exp 15](experiments/15-prompt-details/README.md)).
- **The curriculum taught which break to move, and more data taught where to put it.** Training the skills in layers
  raised "right break" from 56% to 88% ([exp 19](experiments/19-layers/README.md)); more schedules raised "right place"
  and the optimum rate ([exp 20](experiments/20-more-data/README.md), [exp 21](experiments/21-grpo-8000/README.md)).
- **RL's effect varied a lot between runs.** GRPO raised one sampled try at every data size, but for the first (greedy)
  answer it helped at 8,000 schedules, did nothing at 4,000 for the curriculum and made the older setup worse at 4,000
  ([exp 21](experiments/21-grpo-8000/README.md)).

![Exp 20: improved and right place against training schedules](experiments/20-more-data/plot.png)

*Exp 20: more training data, without RL. One sampled try on 50 validation schedules (val-050..099), 16 answers each,
Hugging Face sampling, 95% intervals.*

![Exp 21: improved against training schedules, before and after GRPO](experiments/21-grpo-8000/plot.png)

*Exp 21: before (solid) and after (dashed) GRPO. One sampled try, 16 answers per schedule, vLLM sampling; left the 50
schedules used before, right 150 new validation schedules; 95% intervals.*

## Experiments

Each folder has a README (goal, setup, the decision rule written before the run, results, conclusion) and a
`summary.json`. Exp 16 was planned but not run.

| Exp | Question | Result |
| --- | --- | --- |
| Phase 1 ([report](docs/results.md)) | Can SFT, GRPO and SFT + GRPO learn the task at all? | SFT learns the format; RL alone collapses to "no change"; SFT + RL not measurably better than SFT on test |
| [12](experiments/12-h1-reward/README.md) | Does the reward pay validity more than coverage? | Supported but weak: most of RL's gain was validity |
| [13](experiments/13-passk-h2-h3/README.md) | Is the learning signal too small? Can the model ever do it? | Signal is there; with 64 tries almost every schedule gets improved, but the optimum only about half the time |
| [14](experiments/14-skill-check/README.md) | Which step of finding a good move can't the model learn? | Reading the schedule yes; finding the right slot's gap no |
| [15](experiments/15-prompt-details/README.md) | Does writing out spare and missing staff help? | No, it made answers worse |
| [17](experiments/17-working-steps/README.md) | Do short working steps before the answer help? | No; the steps were mostly false |
| [18](experiments/18-grpo-curriculum/README.md) | Does GRPO fix the curriculum model's rule-breaking? | It helps (+14 points improved), but only ties the old SFT + RL |
| [19](experiments/19-layers/README.md) | Does teaching the skills in layers beat the full task? | Yes on improved (+4.7 points) and right break (88%), but half the answers break a rule |
| [20](experiments/20-more-data/README.md) | Does more training data help? | Yes for both setups, still climbing at 8,000; the curriculum beats the older setup |
| [21](experiments/21-grpo-8000/README.md) | Does GRPO help at every data size? | Yes for one sampled try; best model curriculum + 8,000 + GRPO |

## How to run it

**1. Local smoke run** (mock policies and solvers, no GPU, seconds):
```bash
git clone https://github.com/7wik/rlvr-scheduler.git && cd rlvr-scheduler
python -m venv .venv && source .venv/bin/activate      # Python 3.11+
pip install -e '.[dev]'
pytest -q
python -m rlvr_scheduler.run configs/smoke.yaml     # prints the table: no-op 0, hillclimb in [0, 1], cpsat 1.0
```

**2. Phase 1 on Kaggle** (free T4 x2): `notebooks/kaggle_run.ipynb`, run with **Save & Run All**. Set `JOB` in the
first cell and run the jobs in order:

| JOB | what it does | afterwards |
|---|---|---|
| `sft` | noop, zero-shot, SFT only, hillclimb, CP-SAT on val (`configs/tiny_kaggle_sft.yaml`) | save the output as dataset `rlvr-tiny-sft` |
| `sanity` | GRPO on one instance for 25 steps; reward must rise; timing | – |
| `grpo` | RL only (GPU 0) and SFT + RL (GPU 1) in parallel, 200 steps each | make the output available as dataset `rlvr-tiny-grpo` |
| `final` | step-0 checks, then all 7 rows **once** on test, plus bootstrap statistics (`configs/final_kaggle.yaml`) | – |

The `sanity`, `grpo` and `final` jobs need the earlier jobs' outputs attached as inputs. `notebooks/colab_run.ipynb`
covers the first steps on Colab. Neither notebook needs a token: it uses `GITHUB_TOKEN` from Secrets only if one is set.

**3. Exps 19 to 21 on Kaggle.** Each experiment is one notebook in `experiments/NN-name/`, run as a script, one process
per GPU. In `notebooks/kaggle_run.ipynb` set `JOB = 'pair'` and one command per GPU in `PAIR`, for example for exp 21:

```
jupyter nbconvert --to script --stdout experiments/21-grpo-8000/exp21.ipynb > /kaggle/working/exp21-gpu0.py && WORKER=0 SESSION=1 python -u /kaggle/working/exp21-gpu0.py
```

The experiments build on each other (exp 19's adapters → exps 18 and 20 → exp 21): attach the earlier runs' outputs
as Kaggle inputs. Each notebook's first cell names the adapters it expects and checks the data's sha256 first.

**Data.** `data/intraday-v1/` (train 500, val 10, test 50) and `data/intraday-v2/val.jsonl` (200 validation
schedules) are in git. `data/intraday-v3/*.jsonl` (8,000 training schedules for exps 20 and 21) is not. Rebuild it
with

```bash
pip install -e '.[dev]'
python scripts/make_dataset_v3.py build     # 4 processes, a few minutes
```

The files used had sha256 `d090d1786dea7da2a4c45fd7890ae7bcd5695bf0c1067a11b237493fdff2f0a8` (`train-a.jsonl`) and
`ffeb071f079ee147d2ab368dac54b72d2d29132266a9304d7fb25d4219a849b9` (`train-b.jsonl`); see
[its README](data/intraday-v3/README.md). CP-SAT may return a different, equally good answer for some schedules, so a
rebuild may not match byte for byte.

## Phase 1 test results

The first models (SFT, RL only, SFT + RL on 500 schedules), scored once on 50 test schedules (`data/intraday-v1/`).

| row | parse | valid [95% CI] | mean improvement [95% CI] | % optimal [95% CI] | no-op |
|---|---|---|---|---|---|
| no-op (do nothing) | 1.00 | 1.00 | 0.000 | 0% | 1.00 |
| Qwen 0.5B zero-shot | 0.00 | 0.00 | 0.000 | 0% | 0.00 |
| SFT only | 0.96 | 0.72 [0.60, 0.82] | 0.108 [−0.158, 0.329] | 18% [8, 28] | 0.00 |
| RL only (GRPO) | 1.00 | 1.00 | 0.000 | 0% | 1.00 |
| **SFT + RL** | 1.00 | 0.80 [0.68, 0.90] | **0.228 [0.057, 0.396]** | 14% [4, 24] | 0.04 |
| hillclimb (local search) | 1.00 | 1.00 | 0.985 [0.961, 1.000] | 96% [90, 100] | 0.00 |
| CP-SAT (optimum) | 1.00 | 1.00 | 1.000 | 100% | 0.00 |

**Method:** 95% confidence intervals from a paired bootstrap over test instances (1,000 resamples; Efron 1979,
Koehn 2004). A difference counts as real when its interval excludes 0. The % optimal intervals, and McNemar
tests on it, were added after seeing the test results.

**Columns:**
- **mean improvement:** the share of the possible improvement reached, averaged over all tasks; invalid answers
  count as 0, and worse-than-before answers count negative;
- **% optimal:** the share of tasks that reach CP-SAT's score;
- **no-op:** the share of answers that change nothing.

Findings, development results, training dynamics and limits: [`docs/results.md`](docs/results.md).

## How this was built

The owner set the direction and made the decisions: which question to ask next, each decision rule, and what to
conclude. The code was written with [Claude Code](https://claude.com/claude-code), following the rules in
[`CLAUDE.md`](CLAUDE.md).

## Limits

- One training run (one seed) per model; differences between runs can be large (exp 21).
- The 200 validation schedules were also used to choose what to try next. The test set for the later models has not
  been run.
- Only a 0.5B model. The squared cost is not the same as "% of time the staffing requirement is met".
- Exp 21 samples with vLLM (float16), earlier experiments with Hugging Face (float32); some numbers differ by up to
  about 5 points between the two, so compare models within one experiment.

## Repo layout

```
src/rlvr_scheduler/
  interfaces.py        contracts every component is built against
  sources/             instance generator + loader (CP-SAT answer key, cached)
  codecs/              prompt rendering and MOVE-line parsing (schema-driven EditCodec)
  rewards/tiered.py    the verifiable reward
  policies/            mock, solver and Hugging Face (LoRA adapters) policies
  trainers/            SFT and GRPO (TRL)
  evaluators/basic.py  the results table
  stats.py             bootstrap CIs and step-0 checks
  run.py, registry.py  config-driven runner
configs/               smoke, Colab and Kaggle configs (final_kaggle.yaml = the Phase 1 test table)
experiments/           one folder per experiment (12 to 21): notebook, README, summary.json
data/intraday-v1/      frozen train/val/test splits (Phase 1)
data/intraday-v2/      frozen validation set (200 schedules), used from exp 13 on
data/intraday-v3/      README only: 8,000 training schedules, rebuilt by scripts/make_dataset_v3.py
scripts/               dataset builders and analyses
notebooks/             Kaggle and Colab notebooks
docs/                  results, plans and step reports (docs/reports/final = raw Phase 1 test outputs)
tests/                 pytest suite (torch tests run on Colab/Kaggle)
```

## Links

- Design and rationale: [`DESIGN.md`](DESIGN.md)
- Phase 1 results: [`docs/results.md`](docs/results.md); what we learned: [`LEARNINGS.md`](LEARNINGS.md)
- Data: [`data/intraday-v1/README.md`](data/intraday-v1/README.md), [`data/intraday-v2/README.md`](data/intraday-v2/README.md), [`data/intraday-v3/README.md`](data/intraday-v3/README.md)
- How work is done in this repo: [`CLAUDE.md`](CLAUDE.md)

## License

MIT, see [`LICENSE`](LICENSE).
