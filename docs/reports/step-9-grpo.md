# Step 9 report: GRPO (tiny tier, Kaggle T4)

Code at `9d632e6` (training); notebook merge fix in `b6a5b0d`. Qwen2.5-0.5B-Instruct @ 7ae5576, fresh LoRA
(r 16, alpha 32, dropout 0.05, all-linear), TRL `GRPOTrainer` with `loss_type="grpo"`, group size 4, KL β 0.04,
lr 1e-5 (constant), temperature 1.0, 4 prompts × 4 answers = 16 answers per step, 200 steps, completion cap
128 tokens (stop at `END`), fp32 weights + fp16 mixed precision, seed 0. Train: `data/intraday-v1/train.jsonl`
(500 tasks). Evaluated on val (10 tasks), greedy. Test was not touched.

Runs on Kaggle (GPU T4 x2): every run is its own process with exactly one visible GPU. Job 2 ran rl-only on
GPU 0 and sft+rl on GPU 1 at the same time.

## Tests

`pytest -q` passed on Kaggle (job 1, T4), including `tests/test_grpo_colab.py` with the tiny model. Locally
300 passed, 3 skipped (torch tests skip on the Mac).

## Job 1 (SFT) on Kaggle reproduces Colab

Kept `checkpoint-189` (epoch 3). The val table is identical to the Colab run, and epochs 2–3 match exactly;
epoch 1 differs (GPU nondeterminism). Training took 12.6 min (189 steps); the whole job took 25.5 min with setup
and tests.

## GRPO sanity gate (DESIGN): passed

`configs/grpo_sanity_kaggle.yaml`: sft+rl on one training instance (`train-000`), 25 steps, job 2's per-step
settings.

| | first 10 steps | last 10 steps |
|---|---|---|
| train reward | −0.262 | **+0.049** |
| parse rate (sampled) | ~0.83 | ~0.96 |
| valid rate (sampled) | ~0.48 | ~0.79 |

- No zero-advantage groups at any step. KL rose slowly to about 0.06.
- **Step-0 check:** the step-0 val eval (mean reward 0.11454…, improvement 0.3645, parse 1.0, valid 0.5) equals
  job 1's sft-only row exactly. So merging the SFT adapter and adding a fresh LoRA works.
- Timing: 22.1 s per step (an upper bound). It projected job 2 at about 1.7 h.

## Job 2: val table (merged by hand; the notebook's merge cell failed, see Notes)

| row | parse | valid | mean impr | % optimal | no-op | mean moved | mean agents |
|---|---|---|---|---|---|---|---|
| noop | 1.00 | 1.00 | 0.000 | 0% | 1.00 | 0.00 | 0.00 |
| qwen-0.5b-zeroshot | 0.00 | 0.00 | 0.000 | 0% | 0.00 | – | – |
| sft-only | 1.00 | 0.50 | 0.365 | 10% | 0.00 | 4.00 | 2.00 |
| **rl-only** | 1.00 | 1.00 | **0.000** | 0% | **1.00** | 0.00 | 0.00 |
| **sft+rl** | 1.00 | **0.90** | **0.406** | 10% | 0.00 | 4.67 | 2.44 |
| hillclimb | 1.00 | 1.00 | 0.981 | 80% | 0.00 | 3.00 | 2.00 |
| cpsat | 1.00 | 1.00 | 1.000 | 100% | 0.00 | 3.20 | 2.00 |

- `train_runtime`: rl-only 4,193 s and sft+rl 4,377 s, about 22 s per step. Both rows in parallel took
  **75 min** (projection: 1.7 h).
- With 10 val tasks, one answer moves a rate by 0.10. The validity change (0.5 → 0.9) is real; the
  improvement change (+0.04) is within noise.
  *(Note 2026-12-29: the validity gain was not confirmed on the 50 test instances: 0.72 → 0.80, McNemar p = 0.42, [`final/post_hoc_optimal.md`](final/post_hoc_optimal.md).)*

## rl-only: the no-op trap (DESIGN's predicted risk), reported as a finding

From the training log:
- Within **13 steps** the sampled answers shrank from about 32 tokens to 1 token (`END`), and the train reward
  rose from −0.94 to 0.0.
- After that, 57–83% of groups had identical rewards (nothing to learn from).
- KL drifted to 1.1–2.0, about 20× sft+rl's.
- Later steps show occasional longer attempts (7–8 tokens on average), scored below `END` and pushed back.

Why: the base model can't write the format (zero-shot parse 0%). The first well-formed answer it finds is
`END` (0.0), far above a group of −1.0s, and a valid improving repair essentially never appears by chance.
Per DESIGN, the reward was not patched for this run. **Without the SFT warm start, RL learns the format but
only the safe answer.**

## sft+rl: what GRPO changed, and where it falls short of CP-SAT

Training curves (20-step means of the sampled answers):

| steps | 1–20 | 21–80 | 81–100 | 101–160 | 161–200 |
|---|---|---|---|---|---|
| train reward | −0.14 | ~0.02 | 0.20 | 0.21–0.24 | 0.15–0.16 |
| mean answer length (tokens) | 33 | 25–33 | 35 | 36–38 | 42–44 |

- Zero-advantage groups stayed at 9–20%, KL stayed small (0.01 → 0.08), and entropy fell from 0.27 to 0.14
  (less exploration).
- The reward jumps around step 80–100, then slips late as answers get longer (more moves).
- The GRPO loss stays near 0 by construction (advantages are centred in each group), so it is not a progress
  signal; the reward is.

Per val task. "Reward" is (before − after) / (before − optimum) for valid answers; "moved" is the number of
MOVE lines.

| task | before → optimum | sft-only reward (moved) | sft+rl reward (moved) | CP-SAT moved |
|---|---|---|---|---|
| val-000 | 164 → 152 | +0.83 (2) | +0.50 (1) | 2 |
| val-001 | 73 → 68 | +0.60 (2) | **−0.20** (2), worse: 74 | 2 |
| val-002 | 42 → 39 | +0.67 (5) | +0.67 (5) | 1 |
| val-003 | 66 → 54 | invalid | **+0.58** (5) | 5 |
| val-004 | 64 → 53 | +0.55 (8) | **−0.45** (8), worse: 69 | 5 |
| val-005 | 105 → 76 | invalid | **+0.76** (9) | 6 |
| val-006 | 22.5 → 21 | +1.00 (3) | +1.00 (3) | 1 |
| val-007 | 192 → 168 | invalid | invalid (P5 spacing) | 4 |
| val-008 | 68 → 56 | invalid | **+0.33** (6) | 4 |
| val-009 | 246 → 230 | invalid | **+0.88** (7) | 2 |

(val-004: raw −0.45; the reward caps it at −0.40. The table's mean uses the raw value.)

1. **GRPO taught validity with a simple trick: push activities later.** Second breaks moved to 17:00–18:30,
   lunches later too. Spreading an agent's activities apart satisfies the spacing and break-order rules, so 4
   invalid answers became valid.
   *(Note 2026-12-29: this validity gain was not confirmed on test: 0.72 → 0.80, McNemar p = 0.42, [`final/post_hoc_optimal.md`](final/post_hoc_optimal.md).)*
2. **The trick ignores coverage, so it also made good answers worse.** val-001 went from +0.60 to −0.20
   (worked example below), val-004 from +0.55 to −0.45, and val-000 from +0.83 to +0.50. Gains and losses
   cancel, so improvement barely moved while validity jumped.
3. **It moves too much:** 5, 3 and 7 moves where CP-SAT needs 1, 1 and 2 (val-002, 006, 009).
4. **The gap to CP-SAT** (5.94 points over 10 tasks): the three bad answers (val-001, 004, 007) account for
   61%, and partial repairs on the rest for 39%. Making those three answers `END` would only raise the mean to
   0.47.

**Worked example, val-001.** At 11:15 only agent a0 (tier_2) matters: lunch at 14:30 and second break at 17:15,
both sitting on tier_2 shortages.
- CP-SAT moves lunch to 14:00 and the break to 15:45, both into slots with spare people: 73 → 68.
- sft+rl moves lunch to 14:15 (partial fix) and the break to **17:30**, where tier_2 already needs 3 and has
  1. The shortage goes 2 → 3, and the cost of that slot goes 4 → 9 (+5), while leaving 17:15 saves only 1.
  Net: 73 → 74.

**Summary: RL taught "don't break rules", not "fix the understaffing".** The model doesn't aim moves at the
`*` slots the way CP-SAT does.

Ideas, not run: 8 answers per group; a disruption term in the reward (`MovedCount`, DESIGN's open question);
a curriculum of 1–2-move instances; the `real` tier (1.5B–3B).

## A metric the table hides: share of slots where the requirement is met

The share of staffed (queue, 15-min) slots, from now on with required > 0, where working ≥ required. Invalid
answers count as the published schedule. On val for sft-only: published 59.2%, sft-only 58.9%, CP-SAT optimum
64.8%.
- The squared cost spreads shortages; this metric rewards concentrating them. sft-only improved the cost but
  lowered this share on 3 tasks.
- Even the optimum gains only 5.6 points, because moving breaks can't add staff.
- Not added to the pipeline (the owner's call); noted for the write-up.

## Gate (DESIGN tiny tier)

- GRPO sanity: reward rose on a single instance. ✔
- Both rows trained 200 steps without crashing. ✔
- Train reward and parse rate rise:
  - sft+rl: ✔ (reward −0.14 → ~0.2; sampled parse/valid up; val valid 0.5 → 0.9).
  - rl-only: reward and parse rose, but only by collapsing to `END` (no-op 1.00). Reported as a finding, per
    DESIGN.
- No-op rate tracked in every run. ✔
- Raw completions read next to their breakdowns: all 10 sft+rl val answers checked with the reoptimizer's
  validator and scorer, plus rl-only's (all `END`). The rewards match a hand reading, with no reward hacking. ✔

## Notes

- **Notebook bug (fixed in `b6a5b0d`):** the job 2 merge cell imported `rlvr_scheduler` in the notebook's own
  process. The package was pip-installed after that process started, so the import failed (training had already
  finished in child processes). The fix adds the repo's `src/` to `sys.path` in that cell.
- **The step-0 check for job 2's rows was not printed** (same cell). It ran later, as the first step of the final
  job (step 10), from job 2's saved `grpo_select.json` files, before anything touched the test set. Both pairs
  **MATCH** exactly on mean improvement, parse, valid and no-op rates (`docs/reports/final/step0_checks.json`):
  - sft+rl step 0 = sft-only: 0.36454545… / 1.0 / 0.5 / 0.0;
  - rl-only step 0 = qwen-0.5b-zeroshot: 0.0 / 0.0 / 0.0 / 0.0.
- **Kept checkpoints** (best val mean reward): sft+rl **step 100**, rl-only **step 25**. rl-only's "best" is
  already the collapsed `END` policy (val mean reward 0.0, above step 0's −1.0 from parse failures), so
  `rl_improved: true` there means "learned to stop failing the format", not "learned to repair".
- TRL's `completions/clipped_ratio` (6–25%) counts answers that stopped at the `END` stop string instead of the
  end-of-turn token; none reached the 128-token cap (longest about 109).
- Kaggle infrastructure lessons, fixed along the way:
  - preinstalled torchvision mismatched the pinned torch (uninstalled);
  - two GPUs visible (one per process);
  - datasets now mount at `/kaggle/input/datasets/<user>/<name>/` (found automatically);
  - an idle draft session uses GPU quota.
