# Learnings

What each phase of this project taught, written down when the phase closed, including what didn't work.
Newest first. Every number links to the file it comes from.

---

## Exps 12 to 21: finding what the small model can't do, then teaching it (2026-12-20 to 2026-12-29)

Judged on val v2 (200 schedules, [`data/intraday-v2`](data/intraday-v2/README.md)), except exp 12, which re-analysed
Phase 1's test answers. One training run per model; the later models' test set has not been run.

- **RL's Phase 1 gain was mostly validity** ([exp 12](experiments/12-h1-reward/README.md)): of SFT + RL's reward gain on test
  (+0.084, interval includes 0), +0.060 was validity and +0.024 improvement.
- **The signal and the ceiling were fine** ([exp 13](experiments/13-passk-h2-h3/README.md)): 64% of groups of 4 answers already
  held an improving and a non-improving answer; with 64 tries 99% of schedules got improved, but the optimum only on
  54%.
- **The model read the schedule but couldn't find the right slot's gap** ([exp 14](experiments/14-skill-check/README.md)): reading
  92% and 94%; finding the gap 27%. Writing the numbers into the prompt hurt: pass@64 optimal 0.540 → 0.470
  ([exp 15](experiments/15-prompt-details/README.md)). Short working steps were mostly false and did not help
  ([exp 17](experiments/17-working-steps/README.md): improved 23.3% against 32.6%).
- **A curriculum taught which break to move** ([exp 19](experiments/19-layers/README.md)): right break 88.1% against 55.9%, improved
  +4.7 points over training on the full task only, but valid only 49.5%. GRPO on it raised improved .331 → .471, which
  only tied the old SFT + RL ([exp 18](experiments/18-grpo-curriculum/README.md)).
- **More data helped both formats and both still climb at 8,000 schedules** ([exp 20](experiments/20-more-data/README.md)); the
  curriculum beat the older format by +12.4 points improved.
- **GRPO on the 8,000-schedule curriculum model gave the best model** ([exp 21](experiments/21-grpo-8000/README.md)): first answer
  optimal on 50.5% of the 200 schedules (first SFT + RL: 13.5%), coverage recovered 60% (29%); hillclimb 96%. RL's
  effect varied between runs: for the first answer it made the older format worse at 4,000 schedules (coverage 44 →
  25%).

**Lesson.** Diagnose the missing skill first (exp 14), then teach it directly (exp 19) and give it data (exp 20); RL
on top helps most once the model already finds good moves (exp 21). RL alone mostly teaches the rules.

### Next

Not decided (2026-12-29). The current state is in [`docs/HANDOFF.md`](docs/HANDOFF.md).

---

## Phase 1, tiny tier: intraday schedule repair with SFT and GRPO (2026-12-10)

**Task.** A contact-center schedule has understaffed 15-minute slots. The model moves breaks and lunches that
haven't started (`MOVE <id> <HH:MM>` lines, then `END`) to lower the understaffing cost Σ weight × shortage².
**Reward** (verifiable): the reoptimizer's validator and scorer, with the CP-SAT optimum as 1.0; −1.0 unreadable,
−0.5 breaks a rule, otherwise (before − after) / (before − optimum), worse-than-before capped at −0.4.
**Model:** Qwen2.5-0.5B-Instruct + LoRA (r 16), 500 generated training instances, free Kaggle/Colab T4s.
**Recipes:** SFT only, RL (GRPO) only, SFT + RL.

### Headline

> SFT taught the format and the rules but not the objective. GRPO from the base model collapsed to doing nothing.
> GRPO on top of SFT was **not distinguishable from SFT** on the held-out test set. Every model was far behind a
> simple local search.

This is a diagnostic result, not a success. It is written up because the reasons are the useful part.

### Test set (50 held-out instances, evaluated once, greedy decoding)

| row | parse | valid | mean improvement [95% CI] | % optimal | no-op |
|---|---|---|---|---|---|
| no-op (do nothing) | 1.00 | 1.00 | 0.000 | 0% | 1.00 |
| Qwen 0.5B zero-shot | 0.00 | 0.00 | 0.000 | 0% | 0.00 |
| SFT only | 0.96 | 0.72 | 0.108 [−0.158, 0.329] | 18% | 0.00 |
| RL only | 1.00 | 1.00 | 0.000 | 0% | 1.00 |
| SFT + RL | 1.00 | 0.80 | 0.228 [0.057, 0.396] | 14% | 0.04 |
| hillclimb (local search) | 1.00 | 1.00 | 0.985 | 96% | 0.00 |
| CP-SAT (optimum) | 1.00 | 1.00 | 1.000 | 100% | 0.00 |

Source: [`docs/reports/final/table.md`](docs/reports/final/table.md), [`stats.json`](docs/reports/final/stats.json),
per-task answers in [`tasks.jsonl`](docs/reports/final/tasks.jsonl).

**Shown** (planned paired bootstrap, 1,000 resamples; the interval excludes 0):
- SFT vs zero-shot, valid rate: +0.72 [0.60, 0.82].
- SFT + RL vs RL only, mean improvement: +0.23 [0.06, 0.40].
- SFT + RL vs hillclimb, mean improvement: −0.76 [−0.93, −0.59].
- RL only answered `END` on 50 of 50 tasks.

**Not shown:**
- SFT + RL vs SFT: mean improvement +0.12 [−0.12, +0.41], valid rate +0.08 [−0.06, +0.24]. Post hoc McNemar tests
  ([`post_hoc_analysis.md`](docs/reports/final/post_hoc_analysis.md)) agree on every yes/no outcome: valid 9 vs 5 tasks (p = 0.42), improved 12 vs 7 (p = 0.36), optimal 3 vs 5 (p = 0.73).
- SFT vs zero-shot on mean improvement: +0.11 [−0.16, +0.33].

**Descriptive only** (post hoc, not significant; [`post_hoc_analysis.md`](docs/reports/final/post_hoc_analysis.md), reproducible with `scripts/post_hoc_analysis.py`):

| outcome per task | optimal | better | same | worse | invalid | unparsed | no-op |
|---|---|---|---|---|---|---|---|
| SFT only | 9 | 14 | 7 | 6 | 12 | 2 | 0 |
| SFT + RL | 7 | 21 | 3 | 7 | 10 | 0 | 2 |

- Summed over tasks, the gains are about equal (SFT 16.6, SFT + RL 17.9); the losses differ (−11.2 vs −6.4).
  If RL helped at all, it made bad answers less bad rather than good answers better.
- On the 40 tasks where SFT + RL's answer is valid, it moved more activities than CP-SAT on 18 and fewer on 2.

### What we learned about RL with verifiable rewards

1. **RL from a model that can't do the task finds the safe answer.** RL only learned to answer `END` within 13
   GRPO steps. Unreadable answers score −1.0, so `END` (0.0) is the first answer that beats its group, and a valid
   improving repair essentially never appears by chance. After that, 57–83% of groups had identical rewards: no
   signal left. The trap was predicted in the design and deliberately not patched.
2. **RL amplifies what the model already does.** On top of SFT, the easiest reward to gain was validity, and that
   is what GRPO learned: on val it found a "push breaks later and further apart" shortcut that satisfies the spacing
   rules and ignores where the shortages are. This matches reports for math reasoning that RL mostly raises the
   odds of answers the base model can already produce.
3. **The model learned "don't break rules", not "put people where the shortage is".** The prompt shows every
   short slot. Finding the right move means counting coverage, finding spare staff and predicting how each move
   changes several slots, all silently in one pass. A 0.5B model with no room to reason did the pattern-matching
   part (the rules) and skipped the arithmetic.
4. **Our setup lacked what made RL work for math and code:** a base model that sometimes succeeds, long
   chain-of-thought, larger models or distillation, difficulty-filtered prompts, and 8–64 samples per prompt
   (we used 4).
5. **Read the reward, not the GRPO loss.** The loss stays near 0 by construction (advantages are centred within
   each group).

### What we learned about evaluation

1. **A 10-task val set misled us.** On val, SFT + RL looked like it fixed validity (50% → 90%) and beat SFT. On test,
   the validity gain was 72% → 80% and not significant, and both models dropped sharply (SFT 0.365 → 0.108,
   SFT + RL 0.406 → 0.228). With 10 tasks, one answer moves a rate by 0.10.
2. **50 test tasks can only detect large differences.** SFT and SFT + RL disagreed on whether the answer was optimal
   on only 8 tasks; with 8 disagreements, only a 0–8 split is significant.
3. **An unbounded metric is dominated by a few tasks.** Mean improvement has no lower bound; one answer scored −3.5.
   Report a bounded version, or counts of improved and made-worse tasks, next to it.
4. **The test set was evaluated exactly once**, after consistency checks: each RL row's step-0 evaluation had to
   match its starting model exactly (sft+rl step 0 = SFT only, rl-only step 0 = zero-shot), or the job stopped
   before touching test ([`step0_checks.json`](docs/reports/final/step0_checks.json)). Both matched.
5. **Paired comparisons, labelled honestly.** Same tasks for every row, so differences use a paired bootstrap; the
   comparisons were fixed before the run. Tests added after seeing the numbers are marked post hoc
   ([`post_hoc_optimal.md`](docs/reports/final/post_hoc_optimal.md), [`post_hoc_analysis.md`](docs/reports/final/post_hoc_analysis.md));
   with 28 of them, only p < 0.0018 survives a Bonferroni correction.
6. **A metric can be "significantly better" for a bad reason.** RL only has a 100% valid rate because `END` never
   breaks a rule.
7. **The objective is a choice.** Σ weight × shortage² is not "% of time the requirement is met": on val the CP-SAT
   optimum raises that share only from 59.2% to 64.8%, and a model can lower the cost while lowering the share.

### What we learned about the engineering

- **Tests before code, by a separate writer that hasn't seen the implementation;** expected values only from the
  reoptimizer or worked by hand; never edit a test to make it pass.
- **Gates between steps, checked per instance with exact equality** for scores (tolerance only for divisions).
- **Frozen data with sha256** (`data/intraday-v1/README.md`); no instance in two splits.
- **One pinned GPU per process** on Kaggle's two T4s, so the trainer never splits batches; the two GRPO runs went
  in parallel.
- Compute, all on free T4s: SFT 12.6 min (3 epochs, 500 examples); GRPO about 22 s per step, 73 min per 200 steps.
- **Moving files between Kaggle jobs by hand cost the most time.** The next phase runs everything from one
  notebook, one config, one click.

### What we would do differently

- Size val and test for the difference we want to detect (val 200, test 500) before training anything.
- Measure pass@k (does the model *ever* produce a good repair when sampled 64 times?) before running RL.
- Give the model room to compute: mark spare staff in the prompt, use slot numbers, constrain decoding to valid
  answers, and train on step-by-step traces generated from the solver.

### Next (Phase 1, 2026-12-10)

The redesign and its order are in [`docs/plans/redesign-todo.md`](docs/plans/redesign-todo.md). The pass@k
diagnostic was done as exp 13; what came after is in the section above.

**Scope.** This is a learning project, not a product: CP-SAT solves these instances optimally in under 10
seconds. The questions are about training: what makes RL learn an objective rather than its rules.
