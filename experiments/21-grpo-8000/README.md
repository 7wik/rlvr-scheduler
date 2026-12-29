# 21-grpo-8000: GRPO on the 2,000, 4,000 and 8,000 models, and a check on 150 more schedules

**Status:** done (2026-12-29). Decision rule committed before the run; both sessions ran unattended; all 24 jobs
finished, none failed.
**Result:** GRPO helps at every data size, for both setups. The best model is **C 8,000 + GRPO**: `improved` .655 and
`optimal` .343 on the 150 new tasks, against old sft+GRPO's .451 and .137. Rules 1, 2, 3, 4 and 6 pass.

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

Two Kaggle sessions (two T4s each): session 1, 3.7 h of wall time; session 2, 3.9 h. GPU time per job: GRPO C 1.9–2.2 h,
S 0.6–0.7 h; testing (vLLM, 200 tasks × 16 samples + one greedy answer) 8–14 min per C model, 3–5 min per S model. About
11 GPU hours in all. Code: the notebook's cell 5 (report); numbers in `summary.json`, raw answers in `results/exp21/`
(not committed); plot `plot.png`.

All numbers: vLLM, 16 samples per task, 95% intervals by resampling tasks (exp 19's `ci` / `ci_diff`, scipy bootstrap,
paired by task). Greedy = one answer per task. Right break / right place = exp 19's `short_slot` / `spare_slot` (share of
moves that put a break in a short slot / only in spare slots). C 8,000 on the 50 gives .637 / .583 / .357 here against
.639 / .584 / .359 in the vLLM check: same settings, but a second vLLM run is not bit-identical.

**The 50**

| Model | valid | improved | optimal | optimal among valid | right break | right place | moves per answer | greedy improved | greedy optimal | improved by solver moves 1 / 2 / 3+ |
|---|---|---|---|---|---|---|---|---|---|---|
| sft | .579 [.505, .654] | .290 [.225, .356] | .086 [.040, .142] | .149 | .559 | .497 | 2.09 | .540 | .200 | .360 / .299 / .237 |
| sft_rl (old sft+GRPO) | .767 [.696, .833] | .454 [.364, .544] | .126 [.059, .206] | .164 | .556 | .517 | 2.58 | .580 | .160 | .456 / .514 / .430 |
| A | .469 [.383, .555] | .296 [.226, .368] | .116 [.066, .172] | .248 | .907 | .373 | 1.96 | .460 | .140 | .456 / .271 / .193 |
| A+GRPO | .690 [.616, .761] | .436 [.361, .511] | .128 [.068, .195] | .185 | .953 | .363 | 1.53 | .500 | .140 | .493 / .444 / .393 |
| B | .497 [.421, .575] | .295 [.236, .356] | .111 [.066, .164] | .224 | .762 | .394 | 1.84 | .400 | .100 | .404 / .312 / .211 |
| B+GRPO | .871 [.819, .916] | .454 [.365, .542] | .122 [.056, .204] | .141 | .868 | .328 | 1.15 | .500 | .100 | .441 / .458 / .461 |
| S 2,000 | .497 [.429, .568] | .284 [.219, .351] | .098 [.054, .150] | .196 | .575 | .492 | 1.82 | .560 | .220 | .357 / .347 / .208 |
| S 2,000 + GRPO | .730 [.671, .786] | .395 [.321, .469] | .107 [.056, .170] | .147 | .555 | .523 | 2.08 | .560 | .140 | .393 / .444 / .378 |
| S 4,000 | .670 [.614, .725] | .384 [.321, .448] | .124 [.071, .182] | .185 | .562 | .578 | 1.88 | .660 | .260 | .434 / .417 / .336 |
| S 4,000 + GRPO | .815 [.770, .858] | .431 [.359, .504] | .130 [.068, .201] | .160 | .560 | .641 | 1.42 | .580 | .120 | .423 / .486 / .417 |
| S 8,000 | .662 [.599, .725] | .399 [.329, .470] | .150 [.083, .228] | .226 | .578 | .693 | 1.85 | .520 | .160 | .419 / .465 / .359 |
| S 8,000 + GRPO | .681 [.614, .748] | .450 [.377, .524] | .186 [.113, .271] | .273 | .589 | .693 | 2.10 | .580 | .240 | .515 / .458 / .401 |
| C 2,000 | .515 [.431, .601] | .435 [.354, .518] | .258 [.174, .349] | .500 | .836 | .620 | 1.87 | .600 | .420 | .680 / .479 / .245 |
| C 2,000 + GRPO | .716 [.641, .786] | .600 [.525, .674] | .284 [.188, .388] | .396 | .884 | .639 | 1.93 | .660 | .340 | .732 / .569 / .518 |
| C 4,000 | .532 [.451, .615] | .468 [.389, .547] | .290 [.198, .386] | .545 | .915 | .701 | 1.92 | .660 | .500 | .699 / .472 / .302 |
| C 4,000 + GRPO | .595 [.512, .677] | .525 [.445, .606] | .319 [.219, .420] | .536 | .931 | .709 | 1.96 | .680 | .500 | .739 / .542 / .367 |
| C 8,000 | .637 [.560, .713] | .583 [.506, .656] | .357 [.260, .459] | .561 | .922 | .703 | 2.13 | .760 | .580 | .801 / .556 / .438 |
| **C 8,000 + GRPO** | .700 [.619, .775] | .642 [.562, .719] | .394 [.290, .500] | .562 | .958 | .735 | 2.04 | .860 | .600 | .842 / .646 / .500 |

**The 150**

| Model | valid | improved | optimal | optimal among valid | right break | right place | moves per answer | greedy improved | greedy optimal | improved by solver moves 1 / 2 / 3+ |
|---|---|---|---|---|---|---|---|---|---|---|
| sft | .557 [.513, .603] | .297 [.260, .336] | .088 [.062, .116] | .158 | .580 | .530 | 2.10 | .480 | .133 | .319 / .311 / .272 |
| sft_rl (old sft+GRPO) | .748 [.707, .786] | .451 [.404, .500] | .137 [.101, .177] | .183 | .556 | .541 | 2.51 | .547 | .127 | .425 / .456 / .467 |
| A | .525 [.477, .575] | .308 [.270, .346] | .115 [.088, .145] | .220 | .889 | .425 | 1.99 | .453 | .140 | .382 / .345 / .226 |
| A+GRPO | .739 [.699, .777] | .422 [.381, .464] | .117 [.083, .155] | .158 | .911 | .405 | 1.50 | .533 | .127 | .458 / .415 / .402 |
| B | .510 [.464, .557] | .273 [.238, .308] | .087 [.063, .113] | .170 | .742 | .418 | 1.87 | .360 | .100 | .326 / .301 / .213 |
| B+GRPO | .867 [.837, .895] | .439 [.387, .490] | .107 [.067, .150] | .123 | .864 | .402 | 1.14 | .433 | .113 | .463 / .445 / .418 |
| S 2,000 | .556 [.516, .598] | .308 [.272, .345] | .088 [.065, .114] | .158 | .587 | .519 | 2.00 | .513 | .180 | .319 / .314 / .296 |
| S 2,000 + GRPO | .760 [.725, .793] | .432 [.390, .474] | .110 [.081, .140] | .144 | .581 | .559 | 2.12 | .587 | .173 | .382 / .450 / .456 |
| S 4,000 | .685 [.651, .718] | .388 [.349, .427] | .113 [.083, .145] | .165 | .581 | .584 | 1.89 | .667 | .260 | .378 / .411 / .379 |
| S 4,000 + GRPO | .824 [.797, .851] | .448 [.401, .495] | .124 [.087, .163] | .151 | .589 | .639 | 1.46 | .613 | .167 | .435 / .463 / .446 |
| S 8,000 | .698 [.663, .733] | .461 [.419, .504] | .158 [.119, .199] | .226 | .602 | .737 | 1.88 | .600 | .260 | .493 / .429 / .460 |
| S 8,000 + GRPO | .753 [.721, .785] | .540 [.498, .582] | .191 [.150, .235] | .253 | .603 | .747 | 2.12 | .707 | .327 | .537 / .520 / .556 |
| C 2,000 | .526 [.475, .578] | .405 [.360, .451] | .228 [.185, .273] | .433 | .828 | .652 | 1.99 | .560 | .420 | .610 / .416 / .247 |
| C 2,000 + GRPO | .739 [.698, .779] | .597 [.554, .640] | .274 [.225, .325] | .371 | .893 | .669 | 2.03 | .747 | .400 | .699 / .578 / .536 |
| C 4,000 | .568 [.521, .616] | .484 [.439, .529] | .282 [.233, .333] | .497 | .932 | .726 | 2.05 | .653 | .440 | .658 / .483 / .356 |
| C 4,000 + GRPO | .628 [.581, .674] | .542 [.495, .588] | .310 [.257, .364] | .494 | .933 | .741 | 2.16 | .673 | .467 | .686 / .534 / .441 |
| C 8,000 | .661 [.615, .706] | .565 [.520, .610] | .320 [.268, .371] | .484 | .905 | .731 | 2.20 | .693 | .467 | .719 / .574 / .446 |
| **C 8,000 + GRPO** | .739 [.695, .782] | .655 [.609, .699] | .343 [.286, .399] | .464 | .949 | .753 | 2.12 | .760 | .473 | .781 / .646 / .568 |

**Rule 5: GRPO after − before** (16 samples, paired by task)

| Setup | size (before) | tasks | valid | improved | optimal |
|---|---|---|---|---|---|
| S | 500 (sft) | 50 | +.189 [+.136, +.241] | +.164 [+.111, +.214] | +.040 [+.006, +.076] |
| S | 500 (sft) | 150 | +.190 [+.157, +.222] | +.154 [+.117, +.190] | +.049 [+.025, +.075] |
| S | 2000 (S2000) | 50 | +.232 [+.191, +.275] | +.111 [+.074, +.149] | +.010 [−.010, +.033] |
| S | 2000 (S2000) | 150 | +.203 [+.178, +.228] | +.124 [+.099, +.148] | +.022 [+.008, +.035] |
| S | 4000 (S4000) | 50 | +.145 [+.110, +.181] | +.048 [+.009, +.089] | +.006 [−.016, +.030] |
| S | 4000 (S4000) | 150 | +.139 [+.118, +.160] | +.060 [+.040, +.078] | +.011 [−.002, +.025] |
| S | 8000 (S8000) | 50 | +.019 [−.017, +.055] | +.051 [+.006, +.095] | +.036 [+.018, +.056] |
| S | 8000 (S8000) | 150 | +.055 [+.037, +.075] | +.079 [+.060, +.099] | +.033 [+.022, +.045] |
| C | 500 (A) | 50 | +.221 [+.171, +.274] | +.140 [+.094, +.188] | +.011 [−.006, +.031] |
| C | 500 (A) | 150 | +.213 [+.182, +.245] | +.115 [+.083, +.145] | +.002 [−.015, +.019] |
| C | 500 (B) | 50 | +.374 [+.300, +.445] | +.159 [+.079, +.241] | +.011 [−.035, +.065] |
| C | 500 (B) | 150 | +.356 [+.317, +.395] | +.166 [+.120, +.212] | +.020 [−.010, +.052] |
| C | 2000 (C2000) | 50 | +.201 [+.154, +.250] | +.165 [+.115, +.216] | +.026 [+.000, +.055] |
| C | 2000 (C2000) | 150 | +.213 [+.182, +.243] | +.192 [+.160, +.223] | +.046 [+.027, +.065] |
| C | 4000 (C4000) | 50 | +.062 [+.036, +.090] | +.057 [+.031, +.085] | +.029 [+.010, +.051] |
| C | 4000 (C4000) | 150 | +.060 [+.045, +.074] | +.058 [+.043, +.073] | +.028 [+.017, +.038] |
| C | 8000 (C8000) | 50 | +.062 [+.031, +.094] | +.060 [+.026, +.095] | +.036 [+.009, +.066] |
| C | 8000 (C8000) | 150 | +.078 [+.061, +.097] | +.089 [+.070, +.109] | +.023 [+.008, +.039] |

**Old engine (HF, float32) against new (vLLM, float16)**, the 50, 16 samples each

| Model | valid HF, vLLM − HF | improved HF, vLLM − HF | optimal HF, vLLM − HF |
|---|---|---|---|
| sft | .540, +.039 [−.006, +.085] | .307, −.018 [−.059, +.023] | .086, +.000 [−.020, +.020] |
| sft_rl (old sft+GRPO) | .771, −.004 [−.034, +.030] | .463, −.009 [−.043, +.025] | .135, −.009 [−.038, +.018] |
| A | .495, −.026 [−.066, +.014] | .331, −.035 [−.073, +.000] | .147, −.031 [−.064, −.004] |
| A+GRPO | .715, −.025 [−.059, +.009] | .471, −.035 [−.080, +.010] | .160, −.033 [−.066, −.003] |
| B | .490, +.008 [−.031, +.046] | .284, +.011 [−.024, +.047] | .119, −.007 [−.038, +.018] |
| B+GRPO | .889, −.018 [−.052, +.017] | .479, −.025 [−.057, +.006] | .125, −.003 [−.014, +.008] |
| S 2,000 | .556, −.059 [−.109, −.010] | .321, −.037 [−.079, +.003] | .100, −.003 [−.028, +.021] |
| S 4,000 | .711, −.041 [−.088, +.005] | .389, −.005 [−.040, +.031] | .122, +.001 [−.021, +.024] |
| S 8,000 | .718, −.055 [−.093, −.020] | .441, −.042 [−.084, −.003] | .146, +.004 [−.018, +.026] |
| C 2,000 | .489, +.026 [−.019, +.073] | .390, +.045 [+.005, +.084] | .240, +.018 [−.014, +.048] |
| C 4,000 | .556, −.024 [−.061, +.014] | .490, −.022 [−.065, +.020] | .281, +.009 [−.027, +.042] |
| C 8,000 | .623, +.015 [−.034, +.064] | .565, +.018 [−.035, +.070] | .364, −.006 [−.040, +.028] |

**Decision rule**

| Rule | Comparison | measure | tasks | difference [95%] | Verdict |
|---|---|---|---|---|---|
| 1 | C 8,000 + GRPO − C 8,000 | improved | 50 | +.060 [+.026, +.095] | pass: GRPO helps C 8,000 |
| 2 | C 8,000 + GRPO − C 8,000 | optimal | 50 | +.036 [+.009, +.066] | pass: the skill is kept (optimal rises; optimal among valid .561 → .562, moves per answer 2.13 → 2.04) |
| 3 | C 8,000 − sft_rl | improved | 150 | +.114 [+.057, +.170] | pass: C 8,000 beats old sft+GRPO |
| 4 | C 8,000 − S 8,000 | improved | 150 | +.105 [+.063, +.147] | pass: the curriculum beats the older setup |
| 5 | after − before, every size | see the table above | | | GRPO raises `improved` at every size, both setups (every interval above 0), for one sampled try; not for the greedy answer (below) |
| 6 | (C 8,000 + GRPO) − (S 8,000 + GRPO) | improved | 50 | +.192 [+.105, +.280] | C + GRPO is the better recipe |

![improved against training schedules](plot.png)

**Greedy answer, all 200 val tasks** (added 2026-12-29, go-public brief; notebook cell 6, from the raw answers in
`results/exp21/`). Best answer = the greedy answer's score equals CP-SAT's. Coverage recovered = (mean cost before −
mean cost after) / (mean cost before − mean CP-SAT cost); an invalid answer leaves the schedule unchanged.

| Model | Best answer, before → after GRPO | Coverage recovered, before → after GRPO |
| --- | --- | --- |
| sft (500; after = old sft+GRPO) | 15.0 → 13.5% | 31 → 29% |
| S 2,000 | 19.0 → 16.5% | 34 → 40% |
| S 4,000 | 26.0 → 15.5% | 44 → 25% |
| S 8,000 | 23.5 → 30.5% | 43 → 56% |
| A (curriculum, 500) | 14.0 → 13.0% | 23 → 23% |
| B (full task only, 500) | 10.0 → 11.0% | 13 → 5% |
| C 2,000 | 42.0 → 38.5% | 41 → 54% |
| C 4,000 | 45.5 → 47.5% | 53 → 54% |
| C 8,000 | 49.5 → 50.5% | 54 → 60% |
| Hillclimb (local search) | 88.5% | 96% |
| CP-SAT | 100% | 100% |

So rule 5 ("GRPO helps at every size") holds for one sampled try (the 16-sample rates above), not for the greedy answer:
with the greedy answer S 4,000 got worse after GRPO (coverage 44 → 25%) and C 4,000 did not change (53 → 54%).

**Training note:** the S 4,000 GRPO run logged NaN gradient norms at steps 60 and 97 (`trainer_state.json`); no other
GRPO run did. The run finished and its checkpoint-100 was tested as planned.

## Observations

1. **At the smaller sizes GRPO mostly cuts invalid answers.** At 500 and 2,000 schedules the gain in `valid` (+.19 to
   +.37) is bigger than the gain in `improved`, `optimal` moves little (+.00 to +.05), and `optimal among valid` falls for
   every new GRPO run (for example C 2,000: .433 → .371 on the 150; A: .220 → .158); only exp 13's old sft+GRPO rises
   (.158 → .183). GRPO there mostly turns broken answers into safe, small improvements. At 4,000 and 8,000 the `valid` gain
   is smaller (+.02 to +.15) and `optimal` rises with its interval above 0 for C 4,000, C 8,000 and S 8,000 (+.02 to +.04);
   `optimal among valid` stays about the same for C, falls for S 4,000 (.165 → .151 on the 150) and rises for S 8,000
   (.226 → .253).
2. **The gain mostly shrinks as SFT data grows.** `improved` after − before on the 150: +.15 (500), +.12 (2,000), +.06
   (4,000), +.08 (8,000). For C: +.12 / +.17 (A / B at 500), +.19 (2,000), +.06 (4,000), +.09 (8,000).
3. **GRPO is worth about 4× the data on `improved`, not on `optimal`.** C 2,000 + GRPO (.597 on the 150) is above C 8,000
   without GRPO (.565), but its `optimal` is lower (.274 against .320). S 2,000 + GRPO (.432) is close to S 8,000 (.461).
4. **C 4,000 + GRPO is below C 2,000 + GRPO** (.542 against .597 on the 150; .525 against .600 on the 50). C 4,000 gained
   only +.06 from GRPO. One seed per run, so this may be noise in the GRPO run rather than something about 4,000; it doesn't
   change the ranking at 8,000.
5. **GRPO helps most on the hard tasks.** On tasks whose CP-SAT answer needs 3 or more moves, `improved` rises from .247 to
   .536 (C 2,000) and .446 to .568 (C 8,000) on the 150; on 1-move tasks from .610 to .699 and .719 to .781.
6. **The format effects from exp 20 hold.** C puts breaks in the right length of slot far more often than S (right break
   .74–.96 for the C-format models against .55–.60 for S); right place rises with data for both.
7. **vLLM against HF on the 50:** 30 of 36 differences have intervals that include 0, and most are within ±.04. Six do not:
   `optimal` for A (−.031) and A+GRPO (−.033), `valid` for S 2,000 (−.059) and S 8,000 (−.055), `improved` for S 8,000
   (−.042) and C 2,000 (+.045). S's `valid` is lower under vLLM for all three sizes, so vLLM (float16) is not identical to HF
   (float32), by up to about 5 points. Every comparison above uses vLLM on both sides; numbers from exp 18–20 (HF) should
   not be compared with these without that margin.

## Conclusion

The full recipe — the curriculum format, 8,000 training schedules, then GRPO — gives the best model so far: on the 150 new
validation tasks it improves the schedule 65.5% of the time on one try and finds the optimum 34.3% of the time, against
45.1% and 13.7% for the old sft+GRPO model. GRPO helps at every data size for both setups (rule 5), and it keeps the
skill at 8,000 (rule 2), but at smaller sizes it mostly buys validity rather than better answers. One in four answers of
the best model is still invalid. Limits: one seed per run; the 50 have been used in several comparisons, so the 150 are
the cleaner check; vLLM in float16 moves some numbers by a few points against HF.
