# Next experiments: why does the model miss the best move, and what fixes it?

Written 2026-12-22 from the H1-H4 discussion. Redone 2026-12-23 and agreed by Satwik: only stage 1 is committed, its results pick one
follow-up, and RL is the final check on whichever fix works.
GPU times are rough estimates from Phase 1 and exp 13; the 5-task timing check gives the real number.

## What we know

| hypothesis: why did RL add so little? | outcome |
|---|---|
| H1 reward favors validity | weakly supported (gain 0.084, of which validity 0.060; the 95% CI includes 0) |
| H2 too little signal in groups of 4 | not supported (64% of groups carry improvement signal; the bar was 50%) |
| H3 ability ceiling | "both": an improving answer within 64 tries on 99% of val v2 tasks, an optimal one on only 54% |
| H4 test too small | yes, by calculation (about 15% power at 50 tasks for the gap we saw) |
| H5 no room to think, or too little data | not tested |

RL made good answers more frequent (one-try improved 31% -> 45%) but did not let the model solve more tasks optimally
(54% -> 53% within 64 tries). So the open question is why the model misses the best move.

## The plan

| stage | run | question | GPU | retraining? |
|---|---|---|---|---|
| **1. Diagnose + first fix** (committed) | exp 14, skill check (GPU 0) | which small skill fails? | ~2 T4-h | small LoRA per skill |
| | exp 15, worked-out details (GPU 1) | does doing the sums for the model help? | ~2 T4-h | SFT |
| **2. One follow-up** (only if exp 15 did not help) | exp 16, short samples | do simple examples teach better than more full-size ones? | ~4.5 T4-h | SFT, twice |
| | or exp 17, working steps (picked 2026-12-24; small run first, [brief](exp-17-and-19-brief.md)) | does room to think help? | ≤ 1.5 T4-h | SFT |
| | then exp 19, skills in layers ([brief](exp-19-layers-brief.md), 2026-12-25; exp 17 pointed here) | does teaching look up, calculate, track, decide first beat learning the full task directly? | A ≤ 5, B ≤ 2.5 T4-h | curriculum SFT, no RL |
| **3. Final check** (only once a fix helped) | exp 18, RL on the fixed model | does RL now add more than it did in Phase 1? | ~3 T4-h | GRPO |

Exps 16 and 17 are the two halves of H5 (data, room to think). A fix followed by exp 18 is the full test: did removing
that limit make RL useful?

### After stage 1: what to run next

A guide, not an automatic rule: exp 14 reports all six skills and the owner picks (2026-12-23).

| exp 15 (shared rule below) | exp 14 | next |
|---|---|---|
| helped | anything | exp 18 on the exp 15 model |
| did not help, or sharpened only | P2 (overlaps) is the first missing skill | repeat exp 15 with that detail instead: the movable activities covering each short slot |
| did not help, or sharpened only | P5 or P6 (choosing) is the first missing skill | exp 16 |
| did not help, or sharpened only | P3 or P4 is the first missing skill, or none is | exp 17 |
| anything | P1 is missing | stop: the skill-check setup is suspect |

### After stage 2

- **It helped:** run exp 18 on that model.
- **It did not:** try the other of exps 16 and 17 if the GPU budget allows, otherwise stop and write up the result. The next
  question is then a bigger model (D4).

Every fix is compared with the same baseline: exp 13's `sft`, today's prompt, 500 v1 tasks. One change per experiment.

### Running on Kaggle

- Stage 1 uses both T4s at once, one experiment each. Exp 16 also uses both (one run each).
- One pinned GPU per process, and separate output folders. Each experiment has its own branch (use git worktrees) and PR.
- Shared code comes first, in its own small PR (Brief 0b), because exps 14 and 15 both need it.
- Check the remaining weekly GPU quota before each stage. Stop after each stage and read the results.

---

## Rules for every brief (paste at the top of each one)

> Read CLAUDE.md, docs/HANDOFF.md and docs/plans/next-experiments.md first. Plan mode: show me a short plan and wait
> for my approval. Work on a new branch and open a PR; I merge.
> - From exp 15 on (owner, 2026-12-23): the experiment is one notebook in `experiments/NN-name/` that imports the
>   existing reward, codec and sampling code. No new `src/` modules and no new tests, unless shared code changes
>   (then tests first, by a test-writer; never edit a test to make it pass). Show me about 10 example inputs and
>   outputs before the GPU run instead.
> - Create `experiments/NN-name/README.md` with goal, setup and decision rule, and commit it BEFORE any run.
> - Do not change `interfaces.py`. Do not edit or regenerate `data/intraday-v1/` or `data/intraday-v2/`; check sha256 first.
> - Never read, sample or score a test split.
> - Before a GPU run: 5-task timing check, print the projected total, stop and ask if it is over the brief's budget.
> - Judge on val v2 (200 tasks). Differences get paired bootstrap 95% CIs over tasks (`scipy.stats.bootstrap`).
> - Finish with observations, conclusion and `summary.json`, update "Next actions" in docs/HANDOFF.md, then stop.
>   Do not start the next experiment.

### Shared decision rule for experiments 15, 16 and 17

Same sampling as exp 13: 64 answers per task, T = 1.0, all 200 val v2 tasks. Compare with exp 13's `sft`.
Keep the SFT recipe the same and always use epoch 3, so checkpoint choice adds no difference.

- **Helped:** pass@64 "optimal" goes up and its 95% CI is above 0. The model finds best moves it couldn't find before.
- **Sharpened only:** pass@64 does not pass, but pass@1 "optimal" goes up with its CI above 0. Doesn't count as helped.
- **Did not help:** neither.

Also report valid, improved and half at k = 1, 4, 16, 64, and the optimal share among valid answers (SFT now: 16.5%).
Limit to state in each README: one training seed, so a small gain could be training luck.

---

## Brief 0: save the plan (docs only)

> Save the attached file as `docs/plans/next-experiments.md` (replace an older copy if there is one). In `docs/plans/redesign-todo.md`, add a line at the top of
> sections 2, 3 and 5 pointing to it (exp 14 = section 2 probes, exp 15 = section 3, exp 17 = section 5), and add
> exp 16 (short samples) as a new item. In `docs/HANDOFF.md`, make "Next actions" point to stage 1 (exps 14 and 15) as next. One small PR.

---

## Brief 0b: shared code for stage 1 (CPU only)

> Two small additions, one PR, nothing else:
> - `passk report` compares any two named models (today only `sft` and `sft+rl`). With those two names, its output must
>   stay the same as `experiments/13-passk-h2-h3/summary.json` (check against my local `results/passk/` samples).
> - A Kaggle job in `notebooks/kaggle_run.ipynb` that runs two independent commands at the same time, one per T4, each
>   from its own branch clone and with its own output folder. If one fails, the other keeps running and its outputs are
>   saved. Existing jobs stay unchanged.

---

## Brief 1: exp 14, which skill fails? (~2 T4-hours, budget 2.5; stage 1, GPU 0)

> Create `experiments/14-skill-check/`. Question: which step of finding a good move can the 0.5B model not learn?
>
> **Skills.** Each question uses the current prompt (rules, queues, agents) with the final answer instruction replaced:
> - P1 list the short slots of a queue (nearly free: they carry `*`; checks the setup works)
> - P2 which movable activities overlap a given slot
> - P3 how many people are spare or missing at a given slot
> - P4 after a given move, the new required/working numbers at the slots it touches
> - P5 given one activity, choose its best new start time
> - P6 name an activity that has at least one improving single move
>
> Examples from `val-160` (needed/working; one queue; final wording and answer format are for your plan):
>
> ```
> 16:00 1/4   16:15 1/2   16:30 3/4   17:15 1/2   17:30 3/2*   17:45 4/1*
> a0_b2 at 16:15, a1_b2 at 17:45, a2_b2 at 16:15   (15 min each)
>
> P1 which slots are short?                              -> 17:30 17:45
> P2 which breaks cover 16:15?                           -> a0_b2 a2_b2
> P3 spare or missing at 17:45?                          -> -3
> P4 a1_b2 moves to 17:15: 17:15 and 17:45 become?       -> 17:15 1/1, 17:45 4/2
> P5 best new start for a1_b2?                           -> 17:15 (equally good times also count)
> P6 which activity is worth moving?                     -> a1_b2
> ```
>
> **Answers come from the reoptimizer's own code** (validator, scorer, the codec's `_productive`), never from new logic.
> Grade P5 by score, not text: right if it scores as well as the best single move of that activity. Only ask P5 where a
> strictly improving move exists. Grade P6 the same way: any activity with an improving move is right.
>
> **Why a small training step:** our SFT model only knows how to write MOVE lines, so it could fail a question just
> because the format is new. So for each skill, train a fresh LoRA on base Qwen2.5-0.5B with the Phase 1 SFT recipe, on
> 500 questions (one per v1 train task). Test greedily on 200 questions (one per val v2 task). Six short runs, one after another on GPU 0.
> Also report a simple baseline per skill (e.g. always the most common answer, or a random legal choice).
>
> **Decision rule (changed 2026-12-23, owner: not a gating experiment):** run and report all six skills side by side.
> Per skill: *missing* if accuracy is under 80%, *not learned at all* if also within 10 points of the simple baseline.
> P1 under 80% is flagged "setup suspect" but does not stop the experiment. The owner picks stage 2 from all six
> results; the table "After stage 1" in this file is a guide.
>
> State this limit: passing means the skill is learnable alone with 500 examples, not that the SFT model uses it.
> Code: one script, `src/rlvr_scheduler/skillcheck.py` (written before the lighter rule; kept as it is), no test suite.
> The generator and grader are checked on CPU before any GPU run by showing 10 example questions and answers per skill.

---

## Brief 2: exp 15, add worked-out details to the data (~2 T4-hours, budget 2.5; stage 1, GPU 1)

> Create `experiments/15-prompt-details/`. Add ONE worked-out detail to the prompt: spare and missing staff per slot. It runs
> alongside exp 14, so this is a bet on skill P3. The tasks and the correct answers stay the same. The format is:
>
> ```
> now: 17:00 1/2    17:15 1/2    17:30 3/2*   17:45 4/1*
> new: 17:00 1/2 +1 17:15 1/2 +1 17:30 3/2 -1 17:45 4/1 -3
> ```
> (nothing after the numbers when required = working; explain + and - in the queue header line)
>
> - Add the detail in the experiment's notebook, by wrapping the codec's prompt, so the codec itself is unchanged.
>   (If it has to become a codec option instead, that is a shared-code change: the default stays byte-identical to
>   today's prompt and a test pins it.)
> - The detail is computed from the question only, never from the CP-SAT answer, and appears in training and evaluation.
> - The prompt gets longer: measure tokens and raise `max_length` if needed (2304 now; longest example 2,018). Never truncate.
> - Retrain SFT on the same 500 v1 train tasks with the same recipe, then sample val v2.
> - The baseline is exp 13's `sft` samples (`results/passk/`, not in git). If the file is missing, stop and ask me.
> - Decision rule: the shared one in this file.

---

## Brief 3: exp 16, add short samples (~4.5 T4-hours, budget 5; stage 2 option, both GPUs)

> Create `experiments/16-short-samples/`. Question: do short, simple schedules teach the best move better than the same
> number of extra full-size ones? Use today's prompt.
>
> - Generate two new frozen training files in a new folder, `data/intraday-extra/`, with README and sha256:
>   - `short.jsonl`: 1,000 tasks with 2-3 agents, 1 queue, and an optimal answer of 1-2 moves
>   - `full.jsonl`: 1,000 tasks from the unchanged v1 generator (4-6 agents)
>   Shape of a short task (hand-made; cost 4 -> 0):
>   ```
>   12:00 2/2   12:15 1/2   12:30 2/0*   12:45 2/2   13:00 1/2      a0_b1 at 12:30, a1_b1 at 12:30
>   -> MOVE a0_b1 12:15 / MOVE a1_b1 13:00 / END
>   ```
>   Use the v1 filters, CP-SAT settings and record format, and new seed ranges that nothing else uses. Check
>   fingerprints against every v1 and v2 split, test included: zero overlap. CPU only, on the Mac: time 20 tasks first.
> - Two SFT runs, one per T4, same recipe: **A** = 500 v1 train + 1,000 short, **B** = 500 v1 train + 1,000 full-size.
> - Sample both on val v2, which stays full-size.
> - Decision rule: apply the shared rule to A vs `sft`, to B vs `sft`, and to A vs B. "Short
>   samples help" needs A to beat B. If both beat `sft` but A does not beat B, the reason is more data (and
>   more training steps), not short samples.

---

## Brief 4: exp 17, working steps, H5 (stage 2 option; timing check decides; ask me before the full run)

**Replaced by [`exp-17-and-19-brief.md`](exp-17-and-19-brief.md) (2026-12-24):** exp 17 small run first, then exp 19.
The text below is kept for the record.

> Create `experiments/17-working-steps/`. Question (H5): does the model find better moves if it writes short steps first?
>
> - Generate the steps in code from the CP-SAT answer, one line per move, then the usual answer. Example:
>
> ```
> 17:45 short 3 | a1_b2 is there | 17:15 spare 1 | a1_b2 -> 17:15
> ANSWER
> MOVE a1_b2 17:15
> END
> ```
> - Update the numbers after each move, so every line is true at that point. A test checks each line with the scorer
>   and checks that the steps lead to exactly the CP-SAT answer. CP-SAT moves can depend on each other, so some may not
>   help on their own: show me 10 real examples, including awkward ones, before training.
> - Only the part after `ANSWER` is parsed and scored. Today's strict parser must behave exactly as before by default.
> - Raise `max_new_tokens` to fit the longest training answer plus some margin, and report the share of cut-off answers.
> - Sampling will cost more because answers are longer. If the timing check says it is too expensive, use 16 answers
>   per task and replace pass@64 with pass@16 in the rule (exp 13's `sft` pass@16 optimal: 0.38). Decide this before
>   sampling and commit it.
> - Also report how often the written steps are true, and how often a wrong step comes with a bad answer.
> - Use today's prompt and the 500 v1 train tasks. Decision rule: the shared one in this file.

---

## Brief 5: exp 18, final check: RL on the fixed model (~3 T4-hours, stage 3)

Replaced by [`exp-18-grpo-curriculum-brief.md`](exp-18-grpo-curriculum-brief.md) (2026-12-25): GRPO on exp 19's A
and B models. Kept for the record.

> Create `experiments/18-grpo-after-fix/`. Run only after a fix passed the shared rule. Question: with better moves in the samples, does RL now improve the moves and not
> only validity? Run GRPO on the fixed SFT model with the Phase 1 settings and the same reward (4 answers per prompt, 200
> steps). Merge the SFT LoRA first, then start a fresh one. Change nothing else.
>
> - Save every rollout: step, prompt id, answer, reward breakdown (needed for H1's skipped part 3).
> - Sample SFT+RL on val v2 and compare with its own SFT model.
> - Repeat the H1 reward split (validity part vs improvement part) on these samples and on the saved rollouts.
> - Also report RL's gain here next to its Phase 1 gain (exp 13: pass@1 optimal +0.034, pass@64 optimal -0.010).
> - Decision rule: "RL improves moves" if pass@1 "optimal" goes up with its CI above 0 AND more than half of the reward
>   gain is in the improvement part. If mostly validity again, the next change is the reward or a bigger group.
> - If exp 17 won, answers are longer: rerun the timing check and ask me before training.
