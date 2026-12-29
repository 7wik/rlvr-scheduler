# Task for Claude Code: exp 19, teach the skills in layers

Written 2026-12-25. Replaces Task 2 in `docs/plans/exp-17-and-19-brief.md`. The rules at the top of that file still apply
(plan first, one notebook, README with the decision rule committed before any GPU run, no test splits, no shared code changes).

**Question:** if we teach looking up, calculating, tracking and deciding one after the other, does the model choose better moves
than when it learns the full task directly?

## Why

Exp 17's written steps were mostly false: "short" was written for 98% of slots, true or not. Post hoc, from the raw exp 14 answers:

- **P3** (state of one named slot): even short / spare / exact is right only 41% of the time. It isn't reading the right slot.
- **P4** (writes the time, then the numbers): the "required" number was copied right on 139 of 139 slots (single-queue tasks).

So the model copies well but can't look a slot up silently. Two changes follow: **copy the numbers before judging them**, and
**teach the skills in layers**. A control run (B) tells the two apart.

## Task 0: docs (in the same PR as the README)

- Link this file from `next-experiments.md` and `docs/HANDOFF.md`; mark Task 2 of the old brief as replaced.
- In HANDOFF, correct "counting is the weak link": exp 14's P3 answers point to looking up the slot. Whether the model can do the
  sum is still unknown.

## The new answer format (full task)

```
a0_b2 16:15 1/2 spare 1
a1_b2 17:45 4/1 short 3
a2_b2 16:15 1/2 spare 1
STEPS
a1_b2 | 17:45 4/1 short 3 | 17:15 1/2 spare 1 | a1_b2 -> 17:15 | now 17:45 4/2, 17:15 1/1
ANSWER
MOVE a1_b2 17:15
END
```

- **Scan:** one line per movable activity, by id: the slots it covers, their required/productive numbers, then the state. Many of these
  are not short, so writing "short" by habit no longer works.
- **Steps:** one line per CP-SAT move, in exp 17's order: slots it leaves | slots it newly covers | the move | the new numbers.
  Numbers include the earlier moves. A lunch lists all its slots, e.g. `11:15 5/4 short 1, 11:30 1/4 spare 3`.
- The prompt is today's, with only the last line changed. Only the text after `ANSWER` goes to the strict parser, as in exp 17.
- The longest v1 train answer is about 1,470 characters, probably around 900 tokens. Count exact tokens on Kaggle and set
  `max_new_tokens` and `max_length` from that. Never truncate. If training runs out of memory, use batch 1 x accumulation 8.

## The layers (run A)

One LoRA on Qwen2.5-0.5B-Instruct, trained further at each layer.

| layer | skill | question | answer |
|---|---|---|---|
| 1 | Look up | numbers at 17:45, 16:00 and 17:15 in billing? | `17:45 4/1, 16:00 1/4, 17:15 1/2` |
| 2 | Calculate | state of those slots? | `17:45 4/1 short 3, 16:00 1/4 spare 3, 17:15 1/2 spare 1` |
| 3 | Track a change | a1_b2 moves to 17:15: what changes? | `17:45 4/1, 17:15 1/2 \| now 17:45 4/2, 17:15 1/1` |
| 4 | Decide | best new time for a1_b2? | its step line, as in the full format |
| 5 | Full task | today's task | the full format above |

- **Data, layers 1-4:** up to 2,000 different questions each, from the 500 v1 train schedules, 1 pass. Layer 5: the 500 full tasks,
  3 passes, same recipe as exp 17.
- **Layer 2 must be balanced:** about a third each of short, spare and exact slots.
- Layer 1: mix in questions that name an activity ("which slots does a1_b2 cover, and their numbers?"). The scan needs that.
- Layer 4: use only activities with a strictly improving valid single move. If there are fewer than 2,000, use what exists.
- **Review:** from layer 2 on, add 20% questions from the earlier layers, so it doesn't forget them.
- Same learning rate and LoRA settings as before. Restart the optimizer and warmup at each layer.
- All numbers and answers come from the reoptimizer (`_productive`, `score`, validator) and exp 14's helpers. No new counting logic.

**Check after each layer:** 200 questions of that layer, from `val-100` to `val-199` (2 per task), answered greedily.

- Layers 1-3 need at least 80%. Below that, train once more on 2,000 new questions. If it is still below, save everything and stop:
  the next layer needs this skill.
- Layer 4 is reported but does not stop the run (exp 14's P5 scored 47%). Any time as good as the best one counts.
- After layer 5, repeat all four checks to see what was forgotten.

## Control (run B), on the other GPU at the same time

Layer 5 only: the same 500 full tasks, format and recipe, with no layers 1-4. Without it we couldn't tell whether a gain comes from
the layers or from copying first.

## Test

`val-050` to `val-099` (not used in exp 17), 16 answers each, T = 1.0, seed 0, chunks of 8. For both A and B.

Baseline: the first 16 answers of `results/passk/sft/samples.jsonl` on the same 50 tasks. The metric code must give 1,765 moves,
short-slot 55.9%, spare-slot 48.2%, valid 54.0%, improved 30.7%, optimal 8.6%. If not, stop.

Report for sft, A and B, with 95% intervals by resampling tasks:

1. Short-slot rate, spare-slot rate, and valid / improved / optimal on one try.
2. Which skill breaks in the full task, on scan and step lines:
   - **look up:** are the copied numbers right?
   - **calculate:** does the state fit the numbers it wrote, even if those are wrong?
   - **track:** are the `now` numbers right?
   - **decide:** share of moved activities that its own scan calls short.
   For each state also report how often it is written and how often it is true, to catch "short" by habit.
3. A minus B on improved and on short-slot rate, paired by task.
4. Broken lines, cut-off answers, and five good and five bad answers.

## CPU checks before any GPU run

- All 500 full answers: every line is true, the steps reach `score_opt`, and the text after `ANSWER` equals today's target.
- Every layer's answers score 100% with their own grader. Hand-written wrong answers fail, including a wrong slot and `25:70`.
- Show me 5 questions with answers per layer, and 3 full answers including a lunch. Wait for my OK.

## Decision rule (commit before the run)

"Works" = short-slot rate at least 75% AND improved not below the baseline's 30.7%.

| result | next |
|---|---|
| A works, and A beats B on improved (95% interval above 0) | layers help: ask me about the full run (200 tasks x 64 answers) |
| A works, but does not clearly beat B | copying first may be enough: ask me which model gets the full run |
| only B works | the layers did not help: ask me about the full run for B |
| neither works, some of look up / calculate / track is under 80% in the full task | that skill does not carry over: stop and discuss |
| neither works, those three are at least 80% | deciding is the gap: stop and discuss (RL on choosing, or a bigger model) |

Limits to state: one training seed; 50 tasks show only large changes; A also gets more training than B, so a gain could partly come
from that.

## Compute

Rough guess: A about 2.5 GPU-hours, B about 1, at the same time on the two T4s. Print the projected total after layer 1 and after 5
sampled tasks. Stop and ask me above 5 (A) or 2.5 (B) (raised from 3.5 and 1.5 by the owner, 2026-12-25, before the run). Save the adapter after every layer, so a stopped run can continue.
