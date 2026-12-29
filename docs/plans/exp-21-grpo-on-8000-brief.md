# Experiment 21 brief: GRPO on the 2,000, 4,000 and 8,000 models, and a check on 150 more schedules

Written 2026-12-28. **Updated 12:30: Satwik also wants GRPO at 2,000 and 4,000,
so that every point has a "before GRPO" and an "after GRPO".** Two Kaggle sessions, so the blog's main results don't wait:

| Session | GPU 0 | GPU 1 |
|---|---|---|
| **1 (first, for the blog)** | job 1: GRPO on C 8,000 | job 3: GRPO on S 8,000, then job 2: the 150-task check |
| **2 (at the same time if Kaggle allows, else after)** | job 4: GRPO on C 4,000, then S 4,000 | job 5: GRPO on C 2,000, then S 2,000 |

Nothing new to design: the GRPO jobs reuse exp 18, the check reuses exp 20's sampling. Satwik wants session 1's results this afternoon, for a blog post tonight.

## Why

- Exp 20's curriculum model with 8,000 schedules (C 8,000) is the best so far on `improved`: 56.5% on one try. But 38% of
  its answers are invalid. When its answer is valid, it improves the schedule 91% of the time and is optimal 58%.
- In exp 18, GRPO raised valid from 50% to 72% on the 500-schedule curriculum model. It also made it move less (2.0 to 1.6
  moves per answer) and optimal among valid fell from 30% to 22%.
- C 8,000 against old sft+GRPO on `improved` is +10.2 points, interval -0.4 to 21: just short on 50 tasks.

## Job 1 (GPU 0): GRPO on C 8,000

- Start: `results/exp20/C/trainer/checkpoint-2194`, merged into the base model, then a fresh LoRA, as in exp 18.
- **Everything else exactly as exp 18's run A:** 100 steps, lr 1e-5, T 1.0, seed 0, v1 train (500 tasks), the tiered reward,
  same group size, token limits and stop rules. The only change is the start model. Same step-0 check, rollout log and
  checkpoints every 25 steps; checkpoint-100 is the one tested.
- Test: val-050 to val-099, 16 answers, T 1.0, seed 0, plus one greedy answer per task.

## Job 2 (GPU 1): confirm on 150 other validation schedules

- No training. C checkpoint-2194 and S checkpoint-1000 on **val-000 to val-049 and val-100 to val-199**, 16 answers, T 1.0,
  seed 0, plus one greedy answer per task. Order on GPU 1: S's 150 tasks (minutes), job 3, then C's 150 tasks (about 2 h).
- `sft` and `sft_rl`: their first 16 saved answers per task from `results/passk/`. No new sampling.
- Report these 150 on their own, not mixed with the 50.

## Job 3 (GPU 1): GRPO on S 8,000

- Same as job 1, from `results/exp20/S/trainer/checkpoint-1000`, in the older format with 128 answer tokens. 100 steps, tested
  on the same 50 tasks. About 40 minutes (22 s per step in Phase 1).
- Without it, the table would compare curriculum + GRPO only with an older setup that never got GRPO at this data size.

## Jobs 4 and 5 (session 2): GRPO at 2,000 and 4,000

- Same loop and settings as jobs 1 and 3; only the start checkpoint changes: C `checkpoint-1098` (4,000) and `checkpoint-549`
  (2,000); S `checkpoint-500` (4,000) and `checkpoint-250` (2,000). Always 100 GRPO steps on the same 500 v1 schedules.
- Write the notebook as **one loop over a list of (start checkpoint, format)**, picked by a `SESSION` variable; each run in its
  own process and folder, skipped if already finished, so a session can be restarted.
- The points at 500 exist: old sft+GRPO and A+GRPO, both also tested at GRPO step 100.

## Decision rule (commit before the run)

Paired by task, 95% intervals.

1. **GRPO helps C 8,000** if C+GRPO - C on `improved` (the 50 tasks) has its interval above 0.
2. **GRPO keeps the skill** if `optimal` doesn't drop: the interval of C+GRPO - C is not entirely below 0. Also show optimal
   among valid and moves per answer.
3. **C 8,000 beats old sft+GRPO** if C - sft_rl on `improved` (the 150 tasks) has its interval above 0.
4. **Curriculum beats the older setup** is confirmed if C - S on `improved` (the 150 tasks) has its interval above 0.

One table with every model so far (sft, old sft+GRPO, A, B, A+GRPO, B+GRPO, S and C at each stage, S 8,000+GRPO, C 8,000+GRPO), exp 20's
columns plus right break, right place, moves per answer, and the split by solver moves (1, 2, 3 or more).

5. **Does GRPO help at every data size?** Per setup, after - before on `improved`, valid and `optimal` at 500, 2,000, 4,000
   and 8,000, with intervals. Description only, no pass mark: it shows whether GRPO adds less once there is more data.
6. **Which full recipe is better:** (C+GRPO) - (S+GRPO) on `improved` (the 50 tasks), interval on one side of 0. Else a tie.

## Budget

- **4 hours wall time per GPU and session.** Session 2: about 3.5 h per GPU. All together about 13 to 14 GPU hours if both
  GPUs count, 16 at most. **Ask Satwik for the remaining quota before the first run**; if it is under 16 h, run
  session 1 first and size session 2 to what is left (C before S).
- Session 1: guess 2.5 to 3 h for job 1 (exp 18: about 2.5 h) and about 3 h for
  jobs 2 and 3. Check the quota
  first; two GPUs may count double. Use measured speed for projections, not the first few examples.
- The jobs are separate processes: one failing must not stop the other. Save as you go.
- Job 1 over budget: save and test the last checkpoint reached.

## Order of work

1. Branch `exp/21-grpo-8000` from `exp/20-more-data`. Short plan, then Satwik's OK.
2. Commit this brief and `experiments/21-grpo-8000/README.md` with the rule. One notebook, reusing exp 18's and exp 20's
   cells. No new `src/` modules or tests, no change to `interfaces.py`.
3. CPU checks: all six start checkpoints load and match their stage; the metric code reproduces exp 20's table; sft and sft_rl on the 150
   tasks load with 16 answers each; the 150 don't overlap the 50, v1 train or v3. Print them and **stop**; Satwik starts it.
4. Afterwards: `results/exp21/`, table, report, `summary.json`, HANDOFF, PR. Plot: exp 20's plot with solid lines before GRPO and
   dashed lines after, for `improved` and `optimal`. No test split is read.

Limits for the README: one seed; GRPO's 500 training schedules are v1's; val-100 to val-199 also supplied exp 19/20's decide
check questions (never trained on).
