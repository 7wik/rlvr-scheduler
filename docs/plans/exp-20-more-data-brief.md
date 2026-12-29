# Experiment 20 brief: does more training data help? (overnight version)

Written 2026-12-27, evening; replaces every earlier version of this file. Satwik wants the result for a blog post by the
end of Monday, Dec 28. So: **only the two formats we already have, only more data, nothing new to design.** Listing the
options before choosing (run C of the earlier version) is postponed to its own experiment.

## Question

We trained on 500 schedules. What is the pattern at 2,000, 4,000 and 8,000, for the older setup and for the curriculum?

## Two runs, side by side

| Run | GPU | Setup | Start | New training data, per schedule |
|---|---|---|---|---|
| **S** | 0 | older setup: prompt, then only `MOVE` lines and `END` | base model, fresh LoRA | 1 full example |
| **C** | 1 | curriculum, exp 19's format unchanged | `results/exp19/A/layer3/adapter` | 1 decide question + 1 full example |

The points at 500 schedules already exist: `sft` for S and exp 19's `A` for C. Stages: **2,000, 4,000, 8,000**
(nested: each stage adds new schedules to the ones before). Both runs see the same schedules in the same order. 20,000 and 50,000 come later, only with Satwik's OK.

## Data (CPU, on the Mac)

- New folder `data/intraday-v3/`; **v1 and v2 stay untouched.** `train-a.jsonl` (2,000) and `train-b.jsonl` (6,000), seeds
  upwards from 100000, ids `train3-00000` on. Same generator, CP-SAT settings, filters, record format and fingerprint
  check against every earlier split as `scripts/make_dataset_v2.py`. Test splits are read only for that check.
- **Skip hillclimb** (up to 60 s per schedule, not needed for training): set `hillclimb_score` to null.
- **Run several processes at once**, each on its own block of seeds, then merge in seed order and keep the first 8,000 that
  pass, so the result doesn't depend on which process was faster. Keep the Mac awake (`caffeinate -i`).
- Append each record as it is made, so a stopped build continues. Time the first 100 and print the projection. **Over
  2 hours on the Mac: run the same script in a Kaggle notebook with the accelerator off (no GPU hours used), and attach its
  output to the GPU notebook. Still over 2 hours there: build 4,000 in total and use 1,000, 2,000 and 4,000 as the stages.** Tell Satwik before going on.
- Data files are not committed (`.gitignore`). Commit the script and a short README (sha256, seeds, counts, moves
  histogram; no per-schedule table). Upload as a private Kaggle dataset.

## Training

- Exp 19's recipe: lr 2e-4, batch 1 x 8, LoRA r16 / alpha 32 / dropout 0.05 / all-linear, fp16, seed 0, one pass over the
  data. **Constant learning rate after one warmup**, so stages are comparable (the 500 points used the old schedule: say
  so). Each stage continues the last one's adapter and optimizer state.
- S: the answer is CP-SAT's solution as in Phase 1. C: exp 19's `q_decide` (one random eligible activity per schedule)
  and full examples, built by exp 19's cells. Stage 1: 2,000 decide, then 2,000 full. Later stages: the new
  schedules' decide and full examples shuffled together. In all, add 10% review questions from layers 1 to 3.
- Set token limits from an exact count, so nothing is cut off.

## Test after each stage

Val-050 to val-099, 16 answers, T 1.0, seed 0, the sampling code of exps 18 and 19. One table with **every model so far**
(sft, old sft+GRPO, A, B, A+GRPO, B+GRPO, S and C at each stage; note that Phase 1's GRPO-only model answered `END` on every
schedule):

1. valid, improved, made worse, half, optimal at one try and within 16; optimal among valid.
2. Right break (off a short slot), right place (only spare slots), moves per answer.
3. The same, split by the number of solver moves: 1, 2, 3 or more.
4. C only: exp 19's 164 decide questions after each stage.
5. **Training schedules too:** the first 50 of `train-a.jsonl`, 4 answers each, same metrics, own table. Training low and
   validation low: still learning. Training high and validation low: memorizing. Also log the training loss.
6. **One greedy answer per validation schedule** (no randomness, batched), same metrics, own column. Extra information, not
   the main measure: the earlier models have no greedy answers on these 50 yet, so mark them as missing.

**Validation and test sets do not change.** Nothing from val v2 is trained on. Phase 1's test set (v1) was used once and
stays closed. Test v2 is not built; it is for the final model only.

Plus **one plot for the blog**: `improved` and right place against 500, 2,000, 4,000 and 8,000 schedules, for S and C, with
old sft+GRPO and CP-SAT as lines, and 95% intervals.

## CPU checks, printed for Satwik before the GPU run

1. sha256 of all data; no v3 schedule in an earlier split; counts, moves histogram, build time.
2. Every S and C target gets reward exactly 1.0. The decide answers are the best single move.
3. One full example per format for the same schedule, and one decide example.
4. Longest prompt and answer in tokens.
5. The metric code still reproduces exp 18's table.

## GPU budget

- Guess from exps 17 to 19: S about 1.5 to 2 h; C about 5.5 to 6 h. **Budget: 7 hours wall time per GPU.**
- Check the remaining Kaggle quota first; two GPUs may count double. If the quota is short, run C and S one after the
  other on what is left, S first.
- First, time 100 training examples and 2 sampled tasks per run and print the projection. Over budget: finish the
  stages that fit, save, and stop.
- **S and C are separate processes: one failing must not stop the other.** Save adapter, optimizer state, checks and
  samples after each stage, so earlier stages are usable even if a later one fails. Print a one-line summary after each stage.

## Decision rule (commit before the run)

Main measure: `improved`, one try, paired by task, 95% intervals.

1. **More data helps a setup** if 8,000 beats its 500 point (`sft` or `A`) with the interval above 0. It is **still
   climbing** if 4,000 to 8,000 gains at least 3 points.
2. **One setup is better** if the difference between C and S at 8,000 has its interval on one side of 0. Else a tie.
3. **SFT with more data beats SFT + RL with little data** if S or C at 8,000 beats old sft+GRPO (.463) with the interval
   above 0.

Next: setups still climbing go to 20,000 (Satwik's OK first). If nothing climbs, the limit is the model or the format, not
the data.

Limits for the README: one training seed; 50 tasks, used in several comparisons already; C trains on more examples per
schedule than S and starts from about 7,000 skill examples; the 500 points used a different learning rate schedule.

## Order of work

1. Branch `exp/20-more-data`, from main if the exp 18 PR is merged, otherwise from `exp/18-grpo-curriculum`.
2. Show Satwik a short plan and wait for the OK. **The data build may start as soon as the plan is approved**, while the
   notebook is written.
3. Commit this brief and `experiments/20-more-data/README.md` with the decision rule before any run.
4. One notebook, `experiments/20-more-data/exp20.ipynb`, reusing exp 19's and exp 18's cells. No new `src/` modules or
   tests, no change to `interfaces.py`.
5. Print the CPU checks. **Stop.** After Satwik's OK, upload the data and push; Satwik starts the run tonight.
6. In the morning: copy results to `results/exp20/`, then the table, the plot, the report, `summary.json`, HANDOFF, PR.
