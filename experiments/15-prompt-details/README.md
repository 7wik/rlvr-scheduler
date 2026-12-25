# 15-prompt-details: does writing out spare and missing staff help the model find the best move?

**Status:** done (2026-12-24, Kaggle T4, ~1.9 T4-hours).
**Result:** did not help; it made things worse. pass@64 optimal fell from 0.540 to 0.470 (−0.070, CI −0.120 to
−0.020), pass@1 optimal from 0.094 to 0.066. Answers were slightly more often valid, but less often good.

## Goal

Exp 14 showed the 0.5B model reads the staffing numbers (P1 92%) but can't subtract them: asked how many staff
are spare or missing at a slot (P3), it scored 27%, no better than a fixed guess. Exp 15 does that subtraction
for it, in the prompt, and asks whether the SFT model then finds the optimal repair more often. Stage 1 of
`docs/plans/next-experiments.md` (Brief 2). One change only: the prompt.

## Setup

- **The change:** each slot in the queue lines gets its gap after the numbers: `17:30 3/2 -1` (one missing),
  `15:15 3/4 +1` (one spare), nothing when exactly staffed. The `*` short marker is dropped (`-N` says the same).
  The header line explains the signs. Example (val-160, billing):
  ```
  before: 17:00 1/2 17:15 1/2 17:30 3/2* 17:45 4/1*
  after:  17:00 1/2 +1 17:15 1/2 +1 17:30 3/2 -1 17:45 4/1 -3
  ```
  The gap is computed from the question (required, and `_productive`, the scorer's own count), never from the
  CP-SAT answer. It is in both training and sampling prompts. The codec file is unchanged: the notebook swaps
  the queue-line function for this process only.
- **Everything else as exp 13's `sft`:** same 500 v1 train tasks and CP-SAT targets; same SFT recipe (3 epochs,
  lr 2e-4, warmup 0.1, LoRA r 16 / alpha 32 / dropout 0.05 all-linear, batch 2 × accum 4, seed 0, per-epoch
  check on the 10 v1 val tasks), and epoch 3 (`checkpoint-189`) is always used. Only `max_length` rises,
  2304 → 2560, because prompts are up to 11% longer (longest train example ~2,240 tokens, estimated; the run
  measures it and never truncates). Sampling as exp 13: 64 answers per task (4 calls of 16, seeds 0–3),
  T = 1.0, top_p 1.0, 128 new tokens, all 200 val v2 tasks.
- **Data:** `data/intraday-v1/train.jsonl` and `val.jsonl`, `data/intraday-v2/val.jsonl`, sha256 checked first.
  No test split is read.
- **Baseline:** exp 13's `sft` samples (`results/passk/sft/samples.jsonl`, not in git), same val v2 tasks.
- **Compute:** one T4, ~2 T4-hours (brief); budget 2.5. The notebook times SFT plus 5 sampled tasks, prints the
  projected total and stops if it is over 2.5.
- **Code:** `exp15.ipynb`, run on Kaggle (pair job, GPU 0) with `jupyter nbconvert --execute`. The report
  runs on the Mac with `python -m rlvr_scheduler.passk report ... --compare prompt=sft`.

## Decision rule (written before the run; the shared rule in `docs/plans/next-experiments.md`)

`prompt` − `sft` on val v2, paired by task, bootstrap 95% CIs (`scipy.stats.bootstrap`):

- **Helped:** pass@64 "optimal" goes up and its CI is above 0 (finds best moves it couldn't before).
- **Sharpened only:** not helped, but pass@1 "optimal" goes up with its CI above 0. Does not count as helped.
- **Did not help:** neither.

Also reported: valid, improved and half at k = 1, 4, 16, 64, and the optimal share among valid answers
(`sft`: 16.5%).

**Limits:** one training seed, so a small gain could be training luck. It tests one detail (the gap), not
every way of showing the counts. (Added after the run: the change also removed the `*` short marker, so two
things changed; see Observations.)

## Results (val v2, 200 tasks × 64 answers)

| outcome | sft k=1 | prompt k=1 | sft k=64 | prompt k=64 |
|---|---|---|---|---|
| valid | 0.566 | 0.589 | 1.000 | 1.000 |
| improved | 0.309 | 0.269 | 0.990 | 0.975 |
| half | 0.199 | 0.157 | 0.925 | 0.880 |
| optimal | 0.094 | 0.066 | 0.540 | 0.470 |

`prompt − sft`, paired by task, bootstrap 95% CI:

| | mean | 95% CI |
|---|---|---|
| pass@1 valid | +0.024 | +0.013 to +0.034 |
| pass@1 improved | −0.040 | −0.053 to −0.027 |
| pass@1 optimal | −0.028 | −0.038 to −0.018 |
| pass@64 improved | −0.015 | −0.035 to +0.005 |
| pass@64 half | −0.045 | −0.085 to −0.005 |
| pass@64 optimal | **−0.070** | **−0.120 to −0.020** |
| u_4 (improvement signal for GRPO) | −0.026 | −0.045 to −0.006 |

Optimal share among valid answers: `sft` 16.6%, `prompt` 11.2%. All 12,800 answers: improved 3,441 (sft 3,957),
worse 2,344 (sft 1,655), same 1,758, invalid 3,811, unparsed 1,446.

Run: SFT 0.23 h (epoch 3 = `checkpoint-189` used, as planned), sampling ~29 s per task; one recovered GPU
memory warning during sampling (the memory setting was applied too late; fixed in the notebook afterwards, does
not change results). `summary.json` has everything; it also repeats exp 13's H2/H3 verdicts for `sft`, which
belong to exp 13.

## Observations

- **Valid went up, quality went down.** Slightly more answers are valid (+2.4 points at k=1), but fewer improve
  the schedule, and more make it worse (2,344 vs 1,655 of 12,800). The model finds the optimum on 14 fewer
  tasks out of 200 even with 64 tries.
- **Showing the number did not make the model use it.** Exp 14 showed it can't compute the gap; exp 15 shows that
  giving the gap doesn't, by itself, teach it to move staff toward the `-N` slots. Why is not checked. Possible
  reasons: the prompt is longer and noisier (most slots now carry a `+N`), and 500 examples may be too few to
  learn how the new numbers relate to the answer.
- One training seed: the drop could partly be training luck, but the CI on pass@64 optimal excludes 0.
- **Two things changed, not one.** The run added the gap (`+N` / `-N`) AND removed the `*` short marker. So it
  shows that numbers instead of `*` hurt, not that the numbers themselves are useless. Keeping `*` and adding the
  gap was not tested.

## Conclusion

Did not help (it hurt), with one limit: the run swapped the `*` marker for the gap, so it tested "gap instead
of `*`", not "gap added". By the plan's guide ("After stage 1"): exp 15 did not help, and exp 14's weakest skill
is counting (P3, then P4), which points to **exp 17, working steps** (let the model write out its reasoning
before the answer). The owner picks stage 2.
