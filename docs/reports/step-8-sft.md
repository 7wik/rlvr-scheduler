# Step 8 report: SFT (tiny tier, Colab T4)

Run: `python -m rlvr_scheduler.run configs/tiny_colab.yaml` from `notebooks/colab_run.ipynb`, code at `97e48cb`.
Qwen2.5-0.5B-Instruct @ 7ae5576, LoRA r=16 / alpha 32 / dropout 0.05 / all-linear, lr 2e-4, warmup 0.1,
batch 2 × grad accum 4 (effective 8), max_length 2304, seed 0, 3 epochs, fp32 weights + fp16 mixed precision.
Train: `data/intraday-v1/train.jsonl` (500 tasks, sha256 76806d12…a509018, matches the README).
Evaluated on val (10 tasks). Test was not touched.

## Tests on Colab

`pytest -q`: **285 passed**, 1 warning (5 min 9 s). This was the first run of `tests/test_sft_colab.py`: only LoRA
weights train, base weights unchanged, one checkpoint per epoch, per-epoch metrics and kept epoch, resume
(earlier entries kept), changed config on resume raises, over-long example raises, loss covers exactly the
target plus one eos, adapter reloads.

The warning: PEFT disables torchao-quantized-model support (Colab has torchao 0.10.0, PEFT wants > 0.16.0).
We don't quantize; harmless, no version change.

## Data lengths (Qwen tokenizer)

500 examples. Longest prompt 1,932 tokens, longest target 110, longest total 2,018. The first attempt at
`max_length` 1536 stopped at the no-truncation guard (train example 20: 1,637 tokens), as designed; raised to 2304
(plan decision 12) and kept fixed (decision 13).

## Per-epoch val metrics

| epoch | checkpoint | mean reward | mean improvement | parse | valid | no-op |
|---|---|---|---|---|---|---|
| 1 | checkpoint-63 | −0.138 | −0.215 | 0.90 | 0.80 | 0.00 |
| 2 | checkpoint-126 | −0.040 | 0.192 | 1.00 | 0.40 | 0.00 |
| **3 (kept)** | **checkpoint-189** | **0.115** | **0.365** | **1.00** | **0.50** | **0.00** |

- 63 optimizer steps per epoch (500 / 8, rounded up).
- Epoch 1 is valid more often but makes schedules worse (small rule-keeping moves that add understaffing).
  Epoch 3 attempts real repairs and breaks spacing rules more often. Selecting on mean reward, not valid rate,
  picks the useful one.
- Still improving at epoch 3. Not acted on: with 10 val tasks one answer moves the mean by ~0.1.
- Check: epoch 3's mean reward recomputed from the 8.5 completions (5 × −0.5 + 0.833 + 0.6 + 0.667 + 0.545 + 1.0,
  over 10) = 0.1145, so the table's sft-only row is the kept checkpoint.

## Val table

| row | n | parse | valid | mean impr | % optimal | no-op | mean moved | mean agents |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| noop | 10 | 1.00 | 1.00 | 0.000 | 0% | 1.00 | 0.00 | 0.00 |
| qwen-0.5b-zeroshot | 10 | 0.00 | 0.00 | 0.000 | 0% | 0.00 | – | – |
| sft-only | 10 | 1.00 | 0.50 | 0.365 | 10% | 0.00 | 4.00 | 2.00 |
| hillclimb | 10 | 1.00 | 1.00 | 0.981 | 80% | 0.00 | 3.00 | 2.00 |
| cpsat | 10 | 1.00 | 1.00 | 1.000 | 100% | 0.00 | 3.20 | 2.00 |

- Format solved: parse 0% → 100%; only movable ids; no answer hit the 128-token cap.
- The 5 valid answers average 73% of the possible improvement. val-006 is optimal with a different answer
  from CP-SAT's (3 moves vs 1), graded 1.0 by score.
- No no-op answers.
- Invalid answers (validator run locally on the exact completions): 9 violations, all about an agent's own
  activities fitting together. P5 (30 min spacing) ×5, P3 (lunch window) ×2, P4 (one break before / one after
  lunch) ×2. None about coverage, shift edges or fixed events. Some break against an activity the model did
  not move (val-007).
- Moves more than needed: 4.0 on average vs CP-SAT's 3.2; up to 10 where CP-SAT used 6.

## DESIGN's SFT check: 5 training instances, kept checkpoint

| task | model | CP-SAT | total | what the validator / scorer says |
|---|---|---|---|---|
| train-000 | 5 moves | 4 moves | −0.5 | invalid: a3's second break moved into a3's (unmoved) lunch (P4, P5) |
| train-001 | `MOVE a0_b2 14:15` | `MOVE a3_b1 15:00` | −0.2 | valid, score 33 → 34 (worse) |
| train-002 | 6 moves | 4 moves | −0.5 | invalid: a2's lunch at 12:00, window 13:00–16:00 (P3); would have scored 80 = optimum |
| train-003 | 3 moves | 1 move | 0.0 | valid, score unchanged 31 (not a no-op: it moved three breaks) |
| train-004 | `MOVE a5_b1 15:30` | `MOVE a5_b1 15:00` | +0.286 | valid, 82 → 78 (optimum 68) |

**Parse rate 5/5.** Every answer is in CP-SAT's form: sorted MOVE lines on the 15-minute grid, movable ids
only, then END. The content does not copy CP-SAT's answers, even on training data (1 of 5 positive), so the
model has not memorized the training set; it has learned the format and a rough sense of where to move things.

## Gate

DESIGN's SFT check (parse rate near 100% on training instances, outputs in CP-SAT's form): **5/5 parse**.
Val parse 1.00, no-op 0.00, mean improvement 0.365 (zero-shot 0.000).

## For step 9 (GRPO)

- Start sft+rl from `checkpoint-189` (adapter=), merge into the base, fresh LoRA (owner's note in the plan).
- Every SFT answer parses, so the RL signal is −0.5 (invalid) vs 0.0–1.0 (valid), pointing at the P3/P4/P5
  mistakes that SFT cannot teach (it only ever sees valid answers).
- Watch the no-op rate: once invalid answers are punished, `END` (0.0) beats −0.5.

## Notes

- 8.4 still printed the `torch_dtype` and `num_return_sequences` deprecation warnings, which `97e48cb` removed.
  Most likely the notebook's Python kernel still had the old `hf.py` loaded from cell 8.1 (run before the pull);
  8.2 runs in a fresh process. Harmless here (same decoding settings); restart the runtime at the next session.
- The "generation flags not valid: temperature, top_p, top_k" note is transformers seeing sampling defaults
  while decoding greedily; greedy is what runs.
