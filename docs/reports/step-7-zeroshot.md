# Report: step 7, HFPolicy + zero-shot row

Date: 2026-12-08. Run on Google Colab (Tesla T4, CUDA) with `notebooks/colab_run.ipynb`:
`pytest -q` (including the 17 HF tests, skipped on the Mac) passed, then
`python -m rlvr_scheduler.run configs/zeroshot_colab.yaml` (device `cuda`, dtype `float16`).
Results as reported by the owner from the Colab output.

## Environment (now pinned in `pyproject.toml`, `train` extras)

| package | version |
| --- | --- |
| torch | 2.14.1+cu130 (pinned as `torch==2.14.1`) |
| transformers | 5.24.1 |
| peft | 0.22.0 |
| trl | 1.19.0 |
| accelerate | 1.16.0 |
| model | `Qwen/Qwen2.5-0.5B-Instruct` @ `7ae557604adf67be50417f59c2c2f167def9a775` |

Decoding: greedy, `max_new_tokens=128`, stop at `END`, explicit `GenerationConfig` (no repetition penalty,
none of the model's own sampling defaults).

## Results (10 smoke fixtures)

| row | n | parse | valid | mean improvement | % optimal | no-op |
| --- | --- | --- | --- | --- | --- | --- |
| noop | 10 | 1.00 | 1.00 | 0.000 | 0% | 1.00 |
| **qwen-0.5b-zeroshot** | 10 | **0.10** | **0.10** | **0.000** | 0% | **0.10** |
| hillclimb | 10 | 1.00 | 1.00 | 0.915 | 70% | 0.00 |
| cpsat | 10 | 1.00 | 1.00 | 1.000 | 100% | 0.00 |

The noop, hillclimb and cpsat rows are the deterministic smoke baselines on the same fixtures (step 6 report).
The zero-shot row's disruption columns are 0 moved / 0 agents: its only valid answer is a no-op.
The smoke checks (no-op = 0, 0 ≤ hillclimb ≤ 1, cpsat = 1.0, nothing above 1.0) passed.

## What the zero-shot model got wrong

9 of 10 answers fail to parse (reward −1.0 each); the 10th is a valid no-op (reward 0.0).

| error | count | what happened |
| --- | --- | --- |
| `not_movable` | 4 | moved an activity that is fixed or has already started |
| `unknown_id` | 2 | used agent ids like `a0` instead of activity ids like `a0_b1` |
| `missing_end` | 2 | cut off at the 128-token cap while listing every agent, before writing `END` |
| `bad_line` | 1 | a line not in the `MOVE <id> <HH:MM>` shape |

## Reading it

- **This is the honest baseline DESIGN predicted** ("likely mostly parse errors or invalid"). The model knows
  roughly what a schedule edit is, but not the format: which ids are movable, activity vs agent ids, and
  answering with only the moves.
- **The errors are format errors, not optimization errors.** No answer parsed and then failed `validate()`.
  That is what SFT on CP-SAT's rendered answers should fix first.
- **The 128-token cap:** both cut-off answers were listing every agent, which a correct answer never needs
  (CP-SAT moves 2.8 activities on average here, about 8 tokens per line). Keep the cap; SFT teaches the short
  form. Before SFT, check that the longest CP-SAT answer in the training split fits well inside 128 tokens.
- **No reward hacking:** the only non-negative reward is a genuine no-op scored 0.0.
- **No-op trap to watch:** the one valid answer was a no-op, the trap DESIGN warns about. Track no-op rate
  through SFT and GRPO.

## Gate

- Zero-shot table printed on Colab, smoke checks PASS, full `pytest -q` (with the HF tests) passed on Colab.
- Locally (Mac, no torch): `pytest -q` 226 passed, 1 skipped (the HF test file); `configs/smoke.yaml` exits 0.
