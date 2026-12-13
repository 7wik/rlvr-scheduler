# rlvr-scheduler

LLM post-training (SFT + GRPO) for intraday schedule repair, with a verifiable reward from a validator, a scorer
and a CP-SAT solver.

## Summary

A contact center's published schedule leaves some 15-minute slots understaffed. The model reads the schedule as
text and answers with `MOVE <activity> <HH:MM>` lines, which move breaks and lunches that haven't started yet. The
answer is applied and judged by the `intraday-activity-reoptimizer`: its validator checks the rules, and its
scorer measures the understaffing cost (Σ weight × shortage²). The CP-SAT optimum defines a score of 1.0.

We fine-tuned Qwen2.5-0.5B-Instruct with LoRA in three ways: SFT on CP-SAT's answers, GRPO from the base model,
and SFT followed by GRPO. Everything ran on free T4 GPUs.

On 50 held-out test instances:
- SFT teaches the format and some correct repairs.
- GRPO alone collapses into always answering "change nothing".
- SFT + GRPO is the only model whose improvement is reliably above zero, but it is **not measurably better than
  SFT alone**.
- All models remain far below the solvers.

This is a tiny-tier **learning exercise, not a product**.

## Test results (50 instances, evaluated once, greedy decoding)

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

## Key findings

- **Zero-shot fails completely:** 0% of answers are readable.
- **SFT works partly.** Validity rises from 0% to 72%, and 18% of tasks reach the optimum; both gains over
  zero-shot are real. Its mean improvement is not reliably above 0, because some valid answers make the
  schedule much worse.
- **GRPO from scratch falls into the no-op trap.** Unreadable answers score −1, so "change nothing" (score 0)
  wins every group early. The model answers `END` everywhere within 13 training steps.
- **SFT + GRPO: improvement 0.23, reliably above 0, but the gain over SFT alone is not real** on improvement,
  validity or % optimal. Qualitatively, GRPO pushes breaks later: that fixes rule violations, but it sometimes
  deepens a shortage.
- **Far below the solvers:** about −0.76 in improvement against hillclimb.
- **Caveat on the objective:** the squared cost is not the same as "% of time the staffing requirement is met".
  Even CP-SAT's optimum raises that share only from 59% to 65% on val. A real deployment would pick the
  objective with the business.

## Conclusions and next steps

**Bottom line.** Imitation (SFT) gives the format. RL from scratch finds the safe "do nothing" answer. RL on top
of SFT learns the rules before the objective. At this scale an LLM doesn't come close to a solver, and this
problem gives it no business case.

**Next, if continued:**
- a bigger model (1.5B–3B);
- 8 answers per GRPO group;
- a reward term that penalizes unnecessary moves;
- a larger test set, for tighter intervals;
- Phase 2: public benchmarks with instances large enough that solvers struggle.

Full results, development (val) results, training dynamics and limits: [`docs/results.md`](docs/results.md).

## How to reproduce

**1. Local smoke run.** Mock policies and solvers, no GPU, seconds:
```bash
pip install -e '.[dev]'
pytest -q
python -m rlvr_scheduler.run configs/smoke.yaml     # prints the table: no-op 0, hillclimb in [0, 1], cpsat 1.0
```

**2. Training and evaluation on Kaggle** (free T4 x2): `notebooks/kaggle_run.ipynb`. It runs unattended with
**Save & Run All**. Set `JOB` in the first cell and run the jobs in order:

| JOB | what it does | afterwards |
|---|---|---|
| `sft` | noop, zero-shot, SFT only, hillclimb, CP-SAT on val (`configs/tiny_kaggle_sft.yaml`) | save the output as dataset `rlvr-tiny-sft` |
| `sanity` | GRPO on one instance for 25 steps; reward must rise; timing | – |
| `grpo` | RL only (GPU 0) and SFT + RL (GPU 1) in parallel, 200 steps each | make the output available as dataset `rlvr-tiny-grpo` |
| `final` | step-0 checks, then all 7 rows **once** on test, plus bootstrap statistics (`configs/final_kaggle.yaml`) | – |

The repo is private, so the notebook needs a `GITHUB_TOKEN` in Kaggle Secrets. The `sanity`, `grpo` and `final`
jobs need the earlier jobs' outputs attached as inputs. `notebooks/colab_run.ipynb` covers the same steps on
Colab.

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
configs/               smoke, Colab and Kaggle configs (final_kaggle.yaml = the test table)
data/intraday-v1/      frozen train/val/test splits
notebooks/             Kaggle and Colab notebooks
docs/                  results, plans and step reports (docs/reports/final = raw test outputs)
tests/                 pytest suite (torch tests run on Colab/Kaggle)
```

## More

- Design and rationale: [`DESIGN.md`](DESIGN.md)
- Results: [`docs/results.md`](docs/results.md)
- Data: [`data/intraday-v1/README.md`](data/intraday-v1/README.md)
- How work is done in this repo: [`CLAUDE.md`](CLAUDE.md)
