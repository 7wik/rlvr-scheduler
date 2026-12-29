# 21-grpo-8000: GRPO on the 2,000, 4,000 and 8,000 models, and a check on 150 more schedules

**Status:** session 1 done (2026-12-28), session 2 running. Decision rule committed before the run. CPU checks passed.
vLLM check passed, so every table uses vLLM.
**Result (session 1, 8,000 models):** GRPO helps C 8,000 (`improved` +6.0 points on the 50, `optimal` doesn't drop);
C 8,000 beats old sft+GRPO and S 8,000 on the 150; C+GRPO beats S+GRPO. Rules 1, 2, 3, 4 and 6 pass; rule 5 waits for
session 2.

## Goal

Exp 20's C 8,000 (curriculum, 8,000 schedules) is the best model on `improved` (56.5% on one try), but 38% of its answers
are invalid. In exp 18, GRPO raised valid from 50% to 72% on the 500-schedule curriculum model. Exp 21 asks whether
GRPO helps at every data size, for the curriculum (C) and the older setup (S), and checks C 8,000 against old
sft+GRPO on 150 more validation schedules. Briefs: [`exp-21-grpo-on-8000-brief.md`](../../docs/plans/exp-21-grpo-on-8000-brief.md)
and the vLLM add-on [`exp-21-vllm-addon.md`](../../docs/plans/exp-21-vllm-addon.md).

## Setup

- **GRPO jobs:** exp 18's run A unchanged (100 steps, lr 1e-5, T 1.0, seed 0, group 4, 4 prompts per step, KL 0.04,
  v1 train's 500 schedules, the tiered reward, checkpoints every 25 steps, exp 18's step-0 check and 5-step timing test
  at the start of each job); checkpoint-100 is tested. Only the start model changes: exp 20's checkpoint, merged into
  the base model, then a fresh LoRA. C: `checkpoint-2194 / 1098 / 549` (8,000 / 4,000 / 2,000), exp 19's format.
  S: `checkpoint-1000 / 500 / 250`, the older format (prompt, then only `MOVE` lines).
- **Answer-token limits:** each model's exp 20 limit, in GRPO training and in testing: C 1,472, S 256. Exp 18 used
  1,152 (and the 500-schedule models keep the limits they were tested with: sft and sft_rl 128, A, B, A+GRPO, B+GRPO 1,152).
- **Sessions** (Kaggle, two T4s, 4 hours of wall time per GPU and session). One worker per GPU takes the next
  unfinished job, writes a `done` file, and starts a job only if its projected time fits in the session; a failed job
  is logged and skipped, not retried. A job that runs over is saved and continues in the next session.
  - Session 1: GRPO on C 8,000, GRPO on S 8,000, then testing groups 1 and 2 (below). The session ends when they are done.
  - Session 2 (after session 1, once Satwik confirms the quota): GRPO on C 4,000, C 2,000, S 4,000, S 2,000, then
    testing groups 2 (the new GRPO models) and 3.
- **Testing engine:** vLLM in its own environment (`uv venv`, vLLM 0.36.0), if it passes the check below. Every model
  is merged into the base model (float32, our code), saved, sampled with HFPolicy's settings written out (n 16, T 1.0,
  top_p 1.0, top_k off, repetition penalty 1.0, stop at `END` and keep it, seed 0, no `generation_config.json`), plus
  one greedy answer per task. Scoring stays in our code. All 200 val tasks: val-050..099 first, then the other 150.
  - Group 1: sft, sft_rl, S 8,000, C 8,000. Group 2: the new GRPO models. Group 3: A, B, A+GRPO, B+GRPO, S and C at
    2,000 and 4,000.
  - The old HF answers are kept, and each resampled model is shown old engine against new.
- **vLLM check** (C 8,000 on val-050..099, already sampled with HF): greedy `improved` and `optimal` within 2 tasks of
  the old greedy (76% and 58%), with the number of equal texts reported; 16 samples: the old `improved` .565, valid .623
  and `optimal` .364 must lie inside the paired 95% interval around the new run. If it fails, every table stays on
  the HF sampling code: then each GRPO job tests on val-050..099 the exp 18 way, and job 2 samples S 8,000 and C 8,000
  on the 150 tasks, with sft and sft_rl's saved answers (their first 16).
- **vLLM check result** (`vllm_check_kaggle.py`, one T4, 5.4 min of script time; scored in the notebook's check 8):
  greedy: all 50 texts equal to HF's (improved 38 vs 38, optimal 29 vs 29, valid 40 vs 40). 16 samples, vLLM against HF:
  valid .639 vs .623 (difference +.016 [−.032, +.065]), improved .584 vs .565 (+.019 [−.035, +.072]), optimal .359 vs
  .364 (−.005 [−.039, +.030]); every HF value lies inside vLLM's interval. Time: load 94 s, greedy 21 s, 800 samples 141 s
  (HF in exp 20: about 65 s per task, so about 54 minutes for the same 800).
- **Code:** `exp21.ipynb`, `vllm_sample.py` (the vLLM process) and `vllm_check_kaggle.py` (the check), reusing exp 18's,
  19's and 20's cells. No `src/` changes.

## Decision rule (written before the run)

Paired by task, 95% intervals. "The 50" = val-050..099, "the 150" = val-000..049 and val-100..199.

1. **GRPO helps C 8,000** if C+GRPO − C on `improved` (the 50) has its interval above 0.
2. **GRPO keeps the skill** if `optimal` doesn't drop: the interval of C+GRPO − C is not entirely below 0. Also shown:
   optimal among valid and moves per answer.
3. **C 8,000 beats old sft+GRPO** if C − sft_rl on `improved` (the 150) has its interval above 0.
4. **Curriculum beats the older setup** is confirmed if C − S on `improved` (the 150) has its interval above 0.
5. **Does GRPO help at every data size?** Per setup, after − before on `improved`, valid and `optimal` at 500, 2,000,
   4,000 and 8,000, with intervals. Description only, no pass mark.
6. **Which full recipe is better:** (C+GRPO) − (S+GRPO) on `improved` (the 50), interval on one side of 0. Else a tie.

One table with every model (sft, old sft+GRPO, A, B, A+GRPO, B+GRPO, S and C at each stage, with and without GRPO):
exp 20's columns plus right break, right place, moves per answer and the split by solver moves (1, 2, 3+). The 50 and
the 150 are reported separately.

**Limits:** one seed; GRPO's 500 training schedules are v1's; val-100 to val-199 also supplied exp 19/20's decide check
questions (never trained on); the 50 test tasks have been used in several comparisons; vLLM samples in float16, HF in
float32 (the check above measures the effect).

## Results

### Session 1 (GRPO on C 8,000 and S 8,000; testing groups 1 and 2)

All 8 jobs done, none failed. Time on one T4: GRPO C 8,000 2.24 h, GRPO S 8,000 0.65 h; testing (vLLM, 200 tasks × 16
samples + greedy) 0.20 h per C model, 0.04–0.08 h per S / sft model. Numbers from `results/exp21/test-*/`
(not committed); 16 samples per task, 95% intervals by resampling tasks (exp 19's `ci` / `ci_diff`, scipy bootstrap);
greedy = one answer per task. C 8,000 on the 50 gives .637 / .583 / .357 here against .639 / .584 / .359 in the vLLM
check: same settings, a second vLLM run is not bit-identical.

**The 50** (val-050..099)

| Model | valid | improved | optimal | optimal among valid | greedy improved | greedy optimal |
|---|---|---|---|---|---|---|
| sft | .579 [.505, .654] | .290 [.225, .356] | .086 [.040, .142] | .149 | 27/50 | 10/50 |
| sft_rl (old sft+GRPO) | .767 [.696, .833] | .454 [.364, .544] | .126 [.059, .206] | .164 | 29/50 | 8/50 |
| S 8,000 | .662 [.599, .725] | .399 [.329, .470] | .150 [.083, .228] | .226 | 26/50 | 8/50 |
| S 8,000 + GRPO | .681 [.614, .748] | .450 [.377, .524] | .186 [.113, .271] | .273 | 29/50 | 12/50 |
| C 8,000 | .637 [.560, .713] | .583 [.506, .656] | .357 [.260, .459] | .561 | 38/50 | 29/50 |
| **C 8,000 + GRPO** | **.700** [.619, .775] | **.642** [.562, .719] | **.394** [.290, .500] | .562 | **43/50** | **30/50** |

**The 150** (val-000..049 and val-100..199)

| Model | valid | improved | optimal | optimal among valid | greedy improved | greedy optimal |
|---|---|---|---|---|---|---|
| sft | .557 [.513, .603] | .297 [.260, .336] | .088 [.062, .116] | .158 | 72/150 | 20/150 |
| sft_rl (old sft+GRPO) | .748 [.707, .786] | .451 [.404, .500] | .137 [.101, .177] | .183 | 82/150 | 19/150 |
| S 8,000 | .698 [.663, .733] | .461 [.419, .504] | .158 [.119, .199] | .226 | 90/150 | 39/150 |
| S 8,000 + GRPO | .753 [.721, .785] | .540 [.498, .582] | .191 [.150, .235] | .253 | 106/150 | 49/150 |
| C 8,000 | .661 [.615, .706] | .565 [.520, .610] | .320 [.268, .371] | .484 | 104/150 | 70/150 |
| **C 8,000 + GRPO** | .739 [.695, .782] | **.655** [.609, .699] | **.343** [.286, .399] | .464 | **114/150** | **71/150** |

**Decision rule** (paired differences, 16 samples, 95% intervals)

| Rule | Comparison | measure | tasks | difference [95%] | Verdict |
|---|---|---|---|---|---|
| 1 | C+GRPO − C (8,000) | improved | 50 | +.060 [+.026, +.095] | pass: GRPO helps C 8,000 |
| 2 | C+GRPO − C (8,000) | optimal | 50 | +.036 [+.009, +.066] | pass: skill kept (it even rises) |
| 3 | C 8,000 − sft_rl | improved | 150 | +.114 [+.057, +.170] | pass: C 8,000 beats old sft+GRPO |
| 4 | C 8,000 − S 8,000 | improved | 150 | +.105 [+.063, +.147] | pass: curriculum beats the older setup |
| 5 | after − before, 8,000 only | see below | | | description (500, 2,000, 4,000 in session 2) |
| 6 | (C+GRPO) − (S+GRPO), 8,000 | improved | 50 | +.192 [+.105, +.280] | C+GRPO is the better recipe |

Rule 5 at 8,000 (GRPO after − before):

| Setup | tasks | valid | improved | optimal |
|---|---|---|---|---|
| C | 50 | +.062 [+.031, +.094] | +.060 [+.026, +.095] | +.036 [+.009, +.066] |
| S | 50 | +.019 [−.017, +.055] | +.051 [+.006, +.095] | +.036 [+.018, +.056] |
| C | 150 | +.078 [+.061, +.097] | +.089 [+.070, +.109] | +.023 [+.008, +.039] |
| S | 150 | +.055 [+.037, +.075] | +.079 [+.060, +.099] | +.033 [+.022, +.045] |

Also: C 8,000 + GRPO − sft_rl on `improved` (the 150): +.203 [+.145, +.260].

Still to come in the full report: moves per answer, right break / right place, the split by solver moves, old engine
against new for each resampled model, and session 2's models.

## Observations

(pending)

## Conclusion

(pending)
