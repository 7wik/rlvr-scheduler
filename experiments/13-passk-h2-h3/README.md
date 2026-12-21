# 13-passk-h2-h3: is the learning signal too small (H2)? Can the model ever do it (H3)?

**Status:** done (Kaggle run 2026-12-21, 2 × T4, about 2.6 h per model; samples in `results/passk/`, not in git).
**Result:** H2 **not supported** (u_4 = 0.64 ≥ 0.5: most groups of 4 already carry improvement signal).
H3 **both** by the rule (val pass@64 = 0.99, pass@1 = 0.309, just over the 0.3 line): improving answers are not
rare, so the model's ceiling is not the limit at the "improved" bar.
SFT+RL raised pass@1 on every bar and left pass@64 flat: RL sharpened what SFT could already do.

## Goal

One sampling run answers two hypotheses (Rethink tab):

- **H2, too little learning signal.** GRPO learns only from reward differences inside a group of answers to the
  same prompt (4 in Phase 1). If most groups hold no better-vs-worse pair, there is little to learn from.
- **H3, ability ceiling.** RL mostly amplifies answers the model already produces sometimes. If the SFT model
  almost never samples an improving repair, there is nothing to amplify.

## Setup

- **Compute:** inference only on Kaggle (two T4s, one pinned GPU per model). No training. Analysis on CPU.
- **Models:** SFT `checkpoint-189`; SFT+RL = SFT merged + GRPO `checkpoint-100` (as in the final table).
  The zero-shot row and a second temperature from `docs/plans/step-11-passk.md` are dropped to save GPU time.
- **Sampling:** n = 64 answers per task, temperature 1.0, top_p 1.0, top_k 0, max_new_tokens 128: the GRPO
  training settings. Every answer scored with the Phase 1 `TieredReward` (`reference: optimum`).
- **Data** (sha256 checked against the data READMEs before sampling):
  - `data/intraday-v1/train.jsonl`, first 100 tasks by id (`train-000`..`train-099`): what training saw. SFT
    trained on all 500 with the answer (3 epochs), so SFT's numbers here are inflated; GRPO saw ~400 prompts once.
  - `data/intraday-v2/val.jsonl`, all 200 tasks: the judging set (D3).
  - Test sets are not touched.
- **GPU budget (2026-12-21, owner):** the 5-task timing check measured about 29 s per task (64 answers),
  4.79 T4-hours projected for both models (~2.4 h wall clock, GPUs in parallel), over the brief's 2-hour
  estimate. Budget raised to 5.5 T4-hours rather than cutting n, tasks or precision, so the committed setup
  and decision rules stay as they are.
- **Batching (2026-12-21, after an out-of-memory stop at train-030):** each task's 64 answers are drawn as 4
  generate calls of 16 with seeds 0, 1, 2, 3 (same prompt and settings), because 64 copies of a long prompt
  overflow a T4. Still 64 independent samples per task; nothing else changes. The first run's 30 tasks per
  model are discarded.
- **Raw samples** stay out of git (`results/passk/`); `summary.json` here holds the numbers.

### Definitions

- **improved**: valid and improvement > 0. Also reported: **valid**, **half** (improvement ≥ 0.5),
  **optimal** (improvement ≥ 1.0).
- Per task, c = number of the 64 answers that succeed; p = c / 64.
- **pass@k** = 1 − C(n−c, k) / C(n, k) (Chen et al. 2021), averaged over tasks, for k = 1, 4, 8, 16, 64.
- **Bins:** never (c = 0), sometimes (0 < c < 64), always (c = 64).
- Group size G counts independent draws, as in GRPO. Per task, averaged over tasks:
  - **any-signal share** s_G = 1 − Σ_v p_v^G, p_v = share of answers with reward v: the share of groups where
    not all answers got the same reward (what GRPO learns from).
  - **improvement-signal share** u_G = 1 − p^G − (1 − p)^G, p = share improved: the share of groups holding at
    least one improving and one non-improving answer.

## Decision rules

Written before any sampling.

### H2 (primary: 100 train tasks, SFT model, "improved")

- **Supported** if mean u_4 < 0.5 **and** u_16 − u_4 ≥ 0.15: most groups of 4 carry no improvement signal, and
  bigger groups would add a lot.
- **Not supported** if mean u_4 ≥ 0.5: most groups already carry improvement signal.
- **Ability-limited** (points to H3) if u_4 < 0.5 and u_16 − u_4 < 0.15: tasks are mostly never or always, so
  bigger groups do not help.
- **Consistency check (reported, not judged):** s_4 on train for SFT should be near the training log's 80–91%
  of groups with signal (step-9 report). A large gap means the sampling does not reproduce training.
- Val v2 numbers are reported alongside, not judged.

### H3 (primary: 200 val v2 tasks, SFT model, "improved"), from `docs/plans/step-11-passk.md` §5

| result | reading | next step |
| --- | --- | --- |
| pass@64 < 0.3 | the model rarely finds an improving repair at all | ability: input, constrained decoding, traces; no RL tweaks |
| pass@64 ≥ 0.6 and pass@1 < 0.3 | good answers exist but are rare | RL levers: G = 8–16, keep "sometimes" tasks, reward weighted to improvement |
| in between | both | input changes first (cheap), then re-measure |

SFT+RL vs SFT (val v2, readings, not a verdict):
- pass@1 up, pass@64 flat → RL sharpened what SFT could already do;
- pass@64 down → RL narrowed the model;
- "valid" up, "improved" flat → the validity shortcut, measured directly.

### Also reported

(Clarified after the tests, before any sampling; the decision rules are unchanged: the H2 gain u_16 − u_4 is
compared with a 1e-9 tolerance, because 0.40 − 0.25 is 0.15000000000000002 in floating point.)

pass@1..64 for all four outcomes, both models, both splits; never/sometimes/always bins; s_G and u_G for
G = 4, 8, 16; best-of-64 mean improvement (best valid answer per task, invalid counted as 0; it can be
below 0 on a task where every answer is valid and makes things worse) vs hillclimb;
failure counts (unparsed, invalid, worse, same, improved). SFT+RL − SFT differences get paired bootstrap 95%
intervals over tasks (`scipy.stats.bootstrap`, D10). No McNemar: pass@k is a rate per task, not one yes/no.

## Observations

Numbers from `summary.json`. 100 train tasks and 200 val v2 tasks per model, with 64 answers each. All 64 answers
came back on every task, and the model names were checked. "Post hoc" marks readings that were not planned
before the run.

**1. H2 (train, SFT): the verdict.**

| share of groups with signal | G = 4 | G = 8 | G = 16 |
| --- | --- | --- | --- |
| u_G, improving vs non-improving | **0.639** | 0.825 | 0.923 |
| s_G, any reward difference | 0.926 | 0.987 | 0.998 |

- u_4 = 0.64 ≥ 0.5, so the verdict is **not supported**. About two groups in three already contain both an
  improving and a non-improving answer.
- Consistency check: s_4 = 0.93 against the training log's 80–91%. It is slightly above the range but close,
  so the sampling roughly reproduces training. (The log was taken during training, while the model drifted
  away from SFT.)
- Post hoc: G = 16 would raise u to 0.92, a gain of 0.28. Bigger groups add signal, but the rule judged the
  starting point (u_4), and that was already above half.
- Val v2 (reported, not judged): u_4 = 0.58, u_16 = 0.88. Same picture.

**2. H3 (val v2, SFT): the verdict.**

| bar | pass@1 | pass@4 | pass@16 | pass@64 | tasks "never" |
| --- | --- | --- | --- | --- | --- |
| valid | 0.566 | 0.883 | 0.991 | 1.000 | 0 |
| improved | **0.309** | 0.646 | 0.899 | **0.990** | 2 |
| half (improvement ≥ 0.5) | 0.199 | 0.476 | 0.765 | 0.925 | 15 |
| optimal | 0.094 | 0.224 | 0.380 | 0.540 | 92 |

- pass@64 = 0.99 ≥ 0.6, but pass@1 = 0.309 is not below 0.3. By the rule that is **both**.
- Post hoc: pass@1 misses the "RL levers" cell by 0.009. The pass@64 side is unambiguous: the SFT model finds
  an improving repair on 198 of 200 tasks within 64 tries. So at the "improved" bar the model's ability is
  not the limit.
- Post hoc: at stricter bars the ceiling shows. Only 54% of tasks ever reach the optimum in 64 tries, and 92
  of 200 never do. The best of 64 answers averages an improvement of 0.84, against 0.97 for hillclimb.

**3. SFT+RL vs SFT (paired bootstrap 95% CIs, val v2).**

| bar | Δ pass@1 | Δ pass@64 |
| --- | --- | --- |
| valid | +0.185 [0.164, 0.206] | 0.000 |
| improved | +0.145 [0.118, 0.170] | −0.015 [−0.035, 0.005] |
| half | +0.096 [0.072, 0.120] | +0.020 [−0.020, 0.060] |
| optimal | +0.034 [0.015, 0.053] | −0.010 [−0.065, 0.045] |

- pass@1 went up on every bar and pass@64 stayed flat. This matches the "RL sharpened what SFT could already
  do" reading. RL added no new ability.
- Validity gained the most (+0.19), but improvement also rose clearly (+0.15). So unlike H1's greedy
  comparison, the gain is not only the validity tier. Post hoc: H1 measured greedy answers, and this run
  samples at temperature 1.0, the setting RL trained at.
- Post hoc: SFT+RL answers are less varied: 41 distinct answers per 64 on average, against 49 for SFT.
  Unparsed answers fell from 1,578 to 583 on val. There were 5 "never improved" tasks against 2, which is
  not enough to call the model narrower.
- Train shows the same pattern: Δ pass@1 improved is +0.165 [0.134, 0.195], and Δ pass@64 is −0.02.

**4. Run notes.**
- The first run ran out of GPU memory at train-030. It was rerun with 4 calls of 16 per task (see Setup).
- In 2 SFT+RL tasks (train-021, train-031), two chunks of 16 came out identical. Those tasks have only 3
  distinct answers in 64, so this is a near-deterministic model, not repeated seeds. On all other tasks the
  chunks differ.

## Conclusion

- **H2 is not supported.** GRPO's groups of 4 did carry learning signal. About 64% of groups had an improving
  and a non-improving answer, and 93% had some reward difference. Lack of signal is not why RL stalled.
  Bigger groups (G = 16) would add more, but they are not the missing piece.
- **H3 is "both" by the rule, on the edge.** Improving answers are common (pass@64 = 0.99), so at the
  "improved" bar the model is not ability-limited. At the optimal bar, 46% of tasks are never solved in 64
  tries. The rule's next step for "both" is: input changes first (cheap), then re-measure.
- **What RL did:** it sharpened. RL raised the one-try rate on every bar (pass@1 improved 0.31 → 0.45 on val)
  and found nothing SFT could not already find in 64 tries.
- **Scope:** one SFT checkpoint and one GRPO checkpoint, at the training sampling settings. pass@k at T = 1.0
  is not the greedy evaluation used in Phase 1 and H1.
