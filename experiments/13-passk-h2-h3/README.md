# 13-passk-h2-h3: is the learning signal too small (H2)? Can the model ever do it (H3)?

**Status:** decision rules committed; no samples drawn yet.
**Result:** (pending)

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

(pending)

## Conclusion

(pending)
