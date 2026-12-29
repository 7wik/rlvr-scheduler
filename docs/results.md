# Phase 1 results: intraday schedule repair with SFT and GRPO

*This is Phase 1 (the first models, Dec 2026). Later results (exps 12 to 21): [README](../README.md).*

**Status:** tiny tier (Qwen2.5-0.5B), final. The main result is the **test** table: 50 held-out instances,
evaluated exactly once, with no change to models, configs or checkpoints afterwards. The val results below were
used during development and for checkpoint selection.

## Setup in one paragraph

**Task.** Given a contact-center intraday schedule with understaffed 15-minute slots, move breaks and lunches
that haven't started (as `MOVE <id> <HH:MM>` lines, then `END`) to reduce the understaffing cost,
Σ weight × shortage².

**Reward.** Verifiable: the `intraday-activity-reoptimizer` validator and scorer, with the CP-SAT optimum as
the 1.0 reference.
- −1.0 for an unreadable answer;
- −0.5 for an answer that breaks a rule;
- otherwise (before − after) / (before − optimum), with worse-than-before capped at −0.4.

**Model and data.** Qwen2.5-0.5B-Instruct with LoRA (r 16). Training data: 500 generated instances (4–6
agents), labelled with CP-SAT. The same reward is used for every run.

**Three training recipes:**
- **SFT only:** 3 epochs on CP-SAT's answers; the best val epoch is kept.
- **RL only:** GRPO from the base model.
- **SFT + RL:** GRPO from the SFT checkpoint, merged into the base, with a fresh LoRA.

GRPO settings: 4 answers per prompt, KL β 0.04, lr 1e-5, 200 steps; the best val checkpoint is kept (step 100
for SFT + RL). Everything runs on a free T4 (Colab or Kaggle).

## Main result: test set (50 instances, greedy decoding)

95% confidence intervals from a paired bootstrap over test instances (1,000 resamples; Efron 1979, Koehn 2004).

| row | parse | valid [95% CI] | mean improvement [95% CI] | % optimal [95% CI]* | no-op | mean moved |
|---|---|---|---|---|---|---|
| no-op (do nothing) | 1.00 | 1.00 | 0.000 | 0% | 1.00 | 0.00 |
| Qwen 0.5B zero-shot | 0.00 | 0.00 | 0.000 | 0% | 0.00 | – |
| **SFT only** | 0.96 | 0.72 [0.60, 0.82] | 0.108 [−0.158, 0.329] | 18% [8, 28] | 0.00 | 2.39 |
| **RL only** | 1.00 | 1.00 | 0.000 | 0% | 1.00 | 0.00 |
| **SFT + RL** | 1.00 | 0.80 [0.68, 0.90] | **0.228 [0.057, 0.396]** | 14% [4, 24] | 0.04 | 2.62 |
| hillclimb (local search) | 1.00 | 1.00 | 0.985 [0.961, 1.000] | 96% [90, 100] | 0.00 | 2.16 |
| CP-SAT (optimum) | 1.00 | 1.00 | 1.000 | 100% | 0.00 | 2.20 |

**Columns:**
- **parse:** the answer is in the right format;
- **valid:** it parses and breaks no rule;
- **mean improvement:** the share of the possible improvement reached, averaged over all 50 tasks (parse
  failures and invalid answers count as 0; worse-than-before counts at its raw negative value);
- **% optimal:** the share of all 50 tasks where the answer reaches CP-SAT's score;
- **no-op:** the answer changes nothing;
- **mean moved:** activities moved, over valid answers.

\* The CIs for % optimal were added after seeing the test results.

**Paired comparisons.** The same resampled tasks are used for both rows; "real" means the 95% CI of the
difference excludes 0.

| comparison | mean improvement | valid rate | % optimal (McNemar p) |
|---|---|---|---|
| SFT + RL vs SFT only | +0.12 [−0.12, 0.41], **not real** | +0.08 [−0.06, 0.24], **not real** | −0.04, **not real** (p 0.73) |
| SFT only vs zero-shot | +0.11 [−0.16, 0.33], **not real** | +0.72 [0.60, 0.82], real | +0.18, real (p 0.004) |
| SFT + RL vs RL only | +0.23 [0.06, 0.40], real | −0.20, real (`END` is always valid) | +0.14, real (p 0.016) |
| SFT + RL vs hillclimb | −0.76 [−0.93, −0.59], real | −0.20, real | −0.82, real (p < 0.001) |

Details, per-task outcomes and sample completions: `docs/reports/step-10-final.md`.

## What we found (every claim from the test numbers)

1. **Zero-shot, the 0.5B model can't do the task:** 0% readable answers on test.
2. **SFT teaches the format and some of the task.**
   - Parse 0% → 96%, valid 0% → 72%, optimal on 18% of tasks. All of these are real gains over zero-shot.
   - Its average improvement (0.11) is **not reliably above 0**. Some valid answers leave far more
     understaffing than the published schedule (worst: −3.5 times the possible gain), and they cancel the good
     ones.
3. **RL without SFT collapses into doing nothing (the "no-op trap").**
   - RL only answers `END` on every test task.
   - Why: unreadable answers score −1.0, so `END` (0.0) is the first answer that beats the group, and a valid,
     improving repair essentially never appears by chance.
   - Training logs show the collapse within 13 GRPO steps, after which most sample groups have identical
     rewards and nothing is left to learn.
   - The trap was predicted in the design; the reward was deliberately not patched for this run.
4. **SFT + RL is the only model whose improvement is reliably above 0** (0.23, CI [0.06, 0.40]).
   - **It is not measurably better than SFT only** on any metric: improvement, validity or % optimal. The point
     estimates favour it on improvement (+0.12) and validity (+0.08), and SFT only on % optimal (18% vs 14%), but
     all three CIs include 0.
   - So on this data we **cannot claim GRPO improved on SFT**.
5. **What GRPO changed, qualitatively.** The two models often give nearly the same answer. Where they differ,
   GRPO tends to push second breaks and lunches later, which fixes spacing violations but sometimes lands a
   break in an already-short slot. This is seen in the val analysis and in the test samples; it's a
   description, not a tested claim.
6. **Every model is far behind the solvers:** SFT + RL vs hillclimb is −0.76 in improvement and −82 points in
   % optimal, both real.

## Development results on val (10 instances; used for checkpoint selection)

| row | parse | valid | mean improvement | % optimal | no-op | mean moved |
|---|---|---|---|---|---|---|
| no-op | 1.00 | 1.00 | 0.000 | 0% | 1.00 | 0.00 |
| Qwen 0.5B zero-shot | 0.00 | 0.00 | 0.000 | 0% | 0.00 | – |
| SFT only | 1.00 | 0.50 | 0.365 | 10% | 0.00 | 4.00 |
| RL only | 1.00 | 1.00 | 0.000 | 0% | 1.00 | 0.00 |
| SFT + RL | 1.00 | 0.90 | 0.406 | 10% | 0.00 | 4.67 |
| hillclimb | 1.00 | 1.00 | 0.981 | 80% | 0.00 | 3.00 |
| CP-SAT | 1.00 | 1.00 | 1.000 | 100% | 0.00 | 3.20 |

- Val was optimistic for SFT only (0.365 vs 0.108 on test): only 10 tasks, also used to pick the kept epoch.
- On val, the per-task analysis found the "push later" pattern, and over-moving (4.7 moves vs CP-SAT's 3.2). On
  test the over-moving is smaller (2.6 vs 2.2). See `docs/reports/step-9-grpo.md`.

## Training dynamics (GRPO, means of 16 sampled answers per step)

| | RL only | SFT + RL |
|---|---|---|
| train reward | −0.94 → ~−0.05 by step 13, then flat | −0.14 → ~0.2 at steps 80–160, ~0.15 at the end |
| answer length | 32 → **1 token** (`END`) | 26–33 → 42–44 tokens (more moves late) |
| groups with identical rewards (no signal) | 57–83% | 9–20% |
| KL from the start model | 1.1–2.0 | 0.01 → 0.08 |

Read the GRPO loss with care: it stays near 0 by construction, because advantages are centred within each
group. The reward, not the loss, shows progress.

## A caveat about the objective

Our cost (Σ weight × shortage²) is not the same as **"% of time the staffing requirement is met"**.
- Squaring the shortage favours spreading it thin; the service-level view favours concentrating it.
- On val, the share of staffed slots that meet the requirement is 59.2% published, 64.8% at the CP-SAT optimum,
  and 58.9% for SFT only.
- So even the optimal repair gains only about 6 points, and a model can lower the cost while lowering this
  share.
- A real deployment would need to choose its objective with the business.

## What this does and doesn't show

- **This is a learning exercise, not a product.** CP-SAT solves these instances optimally in under 10 seconds,
  so a model that "catches up" to it has no business case on its own.
- Tiny tier only: a 0.5B model, 500 training instances, 50 test instances.
- What the test numbers support:
  - imitation (SFT) gives the format and some correct repairs;
  - RL from scratch finds the safe do-nothing answer;
  - adding RL after SFT did not give a measurable gain at this scale.
- Settings where an LLM could add value beyond the solver: instances too large to solve optimally in time,
  constraints stated in plain language, explanations, or using the solver as a tool.
- Untested idea: whether larger LLMs carry latent optimization ability (see DESIGN.md, open questions).

## Ideas not yet tried

- 8 answers per prompt, so good repairs appear in groups more often.
- A disruption term in the reward (number of activities moved).
- A curriculum that starts with 1–2-move instances.
- The `real` tier: Qwen 1.5B–3B, and a larger test set for tighter intervals.

## Compute

All on free T4s.
- SFT: 12.6 min (3 epochs, 500 examples).
- GRPO: about 22 s per step, 73 min per 200-step run. The two runs went in parallel on Kaggle's two T4s, one
  process per GPU.
- Final evaluation: one T4 run, about 35–45 min including setup and tests.

## Details

- Step reports: `docs/reports/step-6-smoke.md`, `step-7-zeroshot.md`, `step-8-sft.md`, `step-9-grpo.md`,
  `step-10-final.md`.
- Raw test outputs: `docs/reports/final/`.
- Design: `DESIGN.md`.
- Data: `data/intraday-v1/README.md` (frozen splits with sha256).
