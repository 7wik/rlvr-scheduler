# Tasks for Claude Code: exp 17 (working steps, small run), then exp 19 (training in stages)

Written 2026-12-24. Replaces Brief 4 in `docs/plans/next-experiments.md`. Exp 19 is new and depends on exp 17.

**Order:** Task 0 → Task 1 → stop and show me the result → the table under Task 1 says what comes next.

## Rules for every task

- Read CLAUDE.md, docs/HANDOFF.md and docs/plans/next-experiments.md first. Plan mode: show me a short plan and wait for my OK.
- New branch from the latest main, after I have merged exps 14 and 15. Open a PR; I merge.
- One notebook per experiment in `experiments/NN-name/`, importing the existing reward, codec and sampling code. No new
  `src/` modules. If shared code has to change, stop and ask.
- Commit the README (goal, setup, decision rule) BEFORE any GPU run.
- Never read a test split. Don't edit `data/intraday-v1/` or `data/intraday-v2/`; check sha256 first.
- Print progress during the Kaggle run (`nbconvert --execute` hid it in exp 15).
- Finish with observations, conclusion, `summary.json` and "Next actions" in docs/HANDOFF.md. Save the raw answers to
  `results/`. Then stop.

---

## Task 0: save this plan and correct exp 15 (docs only, no GPU)

1. Save this file as `docs/plans/exp-17-and-19-brief.md`. In `next-experiments.md`, point Brief 4 to it and add exp 19 to the list.
2. In exp 15's README, HANDOFF.md and the conclusion, add this limit: the run changed two things, because it added the gap
   AND removed the `*` short marker. So it shows that "numbers instead of `*`" hurt, not that the numbers themselves are useless.

---

## Task 1: exp 17, working steps, small run (1.5 GPU-hours at most)

**Question:** if the model writes short reasoning steps first, does it choose moves better?

**Why:** today's SFT model writes valid-looking moves but barely chooses. Post hoc, on all val v2 answers that parse:

| | random moves | sft | CP-SAT |
|---|---|---|---|
| takes a break off a short slot | 56% | 58% | 95% |
| puts it only on slots with spare staff | 43% | 51% | 93% |

### Training data

- Input: today's prompt with the `*`, plus one changed line: the answer instruction asks for the steps, then `ANSWER`, then the moves.
- Output: one step line per CP-SAT move, then `ANSWER`, then exactly what `codec.render` gives today:

```
17:45 short 3 | a1_b2 is there | 17:15 spare 1 | a1_b2 -> 17:15
ANSWER
MOVE a1_b2 17:15
END
```

- Step format: `<slot the activity leaves> <state> | <id> is there | <each new slot> <state> | <id> -> <new start>`
  - State is `short N`, `spare N` or `exact`, for that agent's queue.
  - If the activity leaves several slots (lunch), name the shortest-staffed one; earliest on ties.
  - List every newly covered slot, e.g. `13:00 spare 1, 13:15 spare 2`. Skip slots it already covered.
- **Order of the steps:** repeatedly take the remaining CP-SAT move that leaves the lowest cost (ties: smallest id). Numbers are
  updated after each move, so every line is true when it is written.
- **Awkward moves:** some CP-SAT moves don't lower the cost on their own. I checked v1 train with this order: 38 of 1,344
  moves, in 37 of 500 tasks. Keep those tasks and write the true state, even if it is `exact`. Don't drop or invent anything.
- Numbers come from the reoptimizer's `_productive`, never from new counting logic.

### CPU checks before any GPU run

- For all 500 train tasks: applying the steps in order gives exactly `score_opt`, and every state is true at that point.
- The text after `ANSWER` is identical to today's SFT target.
- Longest answer in tokens. Set `max_new_tokens` above it (guess: 512). Nothing may be truncated.
- Show me 10 full examples, including 2 awkward ones and 2 with a lunch.

### Training and sampling

- Same SFT recipe as exp 13's `sft`: 500 v1 train tasks, 3 epochs, epoch 3 kept, seed 0. Raise `max_length` if needed.
- Sample the first 50 val v2 tasks by id (`val-000` to `val-049`), 16 answers each, T = 1.0, seed 0. Longer answers need more
  memory, so try 2 chunks of 8.
- Only the text after `ANSWER` goes to the existing strict parser. No `ANSWER` line counts as a parse error. The trainer's
  per-epoch check needs the same split.
- Timing check on 5 tasks first. Stop and ask me if the projected total is over 1.5 GPU-hours.

### What to report

Baseline: the first 16 answers per task in `results/passk/sft/samples.jsonl` for the same 50 tasks. No new sampling needed.

1. **Short-slot rate:** share of final moves that take an activity off at least one short slot.
2. **Spare-slot rate:** share of final moves whose newly covered slots all had spare staff.
   Both use answers that parse, judged on the schedule before any move.
3. Share valid, improved and optimal on one try.
4. **Step truth**, per part: is the slot's state right, is the activity really there, is the target's state right? Judge each
   line after applying the earlier written steps. Also: do the final moves match the steps?
5. Share of answers cut off or without `ANSWER`.
6. Five good and five bad answers in the README.

**Check your metric code first.** On the baseline it must give: 1,731 moves, short-slot rate 60.0%, spare-slot rate 51.2%,
valid 56.9%, improved 32.6%, optimal 8.3%. If it doesn't, stop.

Give 95% intervals by resampling tasks, not single moves. The baseline's short-slot interval is about 52% to 68%.

### Decision rule (commit before the run)

| result | next |
|---|---|
| **Works:** short-slot rate ≥ 75% AND improved is not below the baseline's 32.6% | ask me about the full run (200 tasks × 64 answers) |
| **Not "works", and some step part is true less than 80% of the time** | Task 2 (exp 19), teaching those parts |
| **Not "works", but every step part is true at least 80% of the time** | stop. Reading isn't the problem; we discuss how it compares moves |

Limits to state: one training seed, and 50 tasks only show large changes. This run can't tell whether pass@64 optimal improved.

**Stop here and show me the result, whichever row applies.**

---

## Task 2: exp 19, training in stages (only if Task 1 points here AND I say go)

**Replaced by [`exp-19-layers-brief.md`](exp-19-layers-brief.md) (2026-12-25).** Kept for the record.

**Question:** if the model first learns the small skills it got wrong in exp 17, do the working steps become true, and do the moves
get better?

### Level 1: small skills

- Teach only the skills behind the step parts that were under 80%:

| wrong part in exp 17 | skill (exp 14) |
|---|---|
| slot state, short or spare | P3 (and P1 if it misses short slots) |
| which activity is there | P2 |
| states after an earlier move | P4 |

- Data: 2,000 questions per skill from the 500 v1 train schedules (several per schedule, different slots and activities, no
  duplicates). These need no solver. Reuse exp 14's question wording and answer keys.
- For P3, write the sum out, because the bare number was not learned in exp 14: `4/1 -> 1 - 4 = -3`. Grade the final number.
- One LoRA on Qwen2.5-0.5B-Instruct, all chosen skills mixed, same recipe.
- **Gate:** test on exp 14's 200 val v2 questions per skill. Each taught skill must reach 80%. If one doesn't, stop and show me:
  level 2 would be built on something the model hasn't learned.

### Level 2: solving

- Merge the level 1 LoRA into the weights, then start a fresh LoRA.
- Train on exp 17's 500 working-step examples plus 125 level 1 questions (20% of the mix), so it doesn't forget level 1.
- Same recipe, sampling, 50 tasks and report as exp 17. Also repeat the level 1 test afterwards to see what it forgot.

### Decision rule (commit before the run)

- **Works:** same bar as exp 17 (short-slot rate ≥ 75%, improved not below 32.6%). Ask me about the full run.
- **Steps became true but the moves did not improve:** the small skills were not the limit. Stop and discuss.
- **Steps still wrong:** level 1 did not carry over to the full task. Stop and discuss.

Compare with exp 17 (same steps, no level 1) and with `sft`. Limit to state: level 1 also adds training steps, so a gain could
partly come from more training.

**Budget:** time level 1 on a few steps first, print the projected total for both levels, and ask me if it is over 3 GPU-hours.

---

## Not now

- Rerun of exp 15 with the star and the gap in brackets: `17:45 4/1* (-3)`. About 2 GPU-hours. Only if I ask.
- RL (exp 18): only after a full run shows that a fix helped.
