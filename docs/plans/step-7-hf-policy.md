# Plan: step 7, `HFPolicy` + the zero-shot row

Status: **approved with changes: everything torch-related runs on Colab** (see "Owner decisions")

## What it does

`HFPolicy` answers prompts with a Hugging Face causal LM (Qwen2.5-0.5B-Instruct first). It is the policy every
training run starts from and the one the trained rows are evaluated with. This step also adds the first
milestone of the `tiny` tier: **the base model's zero-shot row** in the results table (DESIGN, "By Dec 10").
No training yet: SFT and GRPO are the next steps.

## Files

- `src/rlvr_scheduler/policies/hf.py`: `HFPolicy`.
- `src/rlvr_scheduler/registry.py`: add `"qwen-0.5b"` and `"qwen-1.5b"` (DESIGN's names).
- `configs/zeroshot.yaml`: smoke rows plus a `qwen-0.5b-zeroshot` row.
- `tests/test_hf_policy.py` (test-writer first). The placeholder `test_llm_ignores_questions` moves here from
  `tests/test_policies.py` and becomes a real test.
- `pyproject.toml`: pin versions in the existing `train` extras.
- `docs/reports/step-7-zeroshot.md`: the gate results and all 10 completions next to their breakdowns.

## `HFPolicy`

```python
HFPolicy(model="Qwen/Qwen2.5-0.5B-Instruct", device="cpu", dtype="float32",
         max_new_tokens=128, do_sample=False, temperature=1.0, top_p=1.0, seed=0, batch_size=4)
```

- **Prompt formatting, one function:** `format_prompt(prompt)` wraps the codec's prompt with the tokenizer's
  chat template as a single user message (`add_generation_prompt=True`). SFT and GRPO will call the same
  function, so training and evaluation always see identical text. No custom system message: Qwen's template
  adds its default one. This wrapping is part of the prompt, so it is frozen from now on (a change means
  retraining, like the cost line).
- **Questions are ignored:** `generate(prompts, n, questions)` never reads `questions`. The model answers from
  the prompt alone, exactly as at deployment.
- **Decoding:** greedy by default (`do_sample=False`) so evaluation is deterministic. `n > 1` requires
  `do_sample=True` (GRPO's groups), else `ValueError` (greedy would repeat one answer n times and fake a
  group). Sampling is seeded (`torch.manual_seed(seed)` per call), so the same call gives the same answers.
- **Length:** at most `max_new_tokens=128` new tokens (DESIGN: completion ≤ ~128), and generation stops at
  the first `END` line (`stop_strings=["END"]`) to save time. The returned text is only the new tokens,
  decoded without special tokens.
- **Batching** with left padding, `batch_size` prompts at a time, inside the policy (step 5 decision: the
  evaluator makes one call; GPU memory is the policy's business).
- **`device` / `dtype` come from the config** (CLAUDE.md), e.g. `cpu`/`float32` on the Mac, `cuda`/`float16`
  on a T4 (no bf16 there).
- **Loading:** weights load in the constructor. LoRA adapters and checkpoints are added at the SFT step, where
  they are first needed (so `peft` isn't needed yet).
- **Registry:** `"qwen-0.5b"` and `"qwen-1.5b"` are `HFPolicy` with the model id preset
  (`functools.partial`), so `policy: {name: qwen-0.5b}` works as in DESIGN, and settings like `device` pass
  through. `name` is the registry name.

## The zero-shot config

```yaml
# configs/zeroshot.yaml: smoke instances, one untrained LLM row next to the baselines.
device: cpu
dtype: float32
output_dir: results/zeroshot
source:  {name: intraday, cache_dir: results/cache, splits: {smoke: {path: tests/fixtures/tiny_tasks.jsonl}}}
eval_split: smoke
codec:   {name: edit, task: intraday}
reward:  {name: tiered, reference: optimum}
eval:    {name: basic, reference: optimum}
rows:
  - {name: noop,               policy: {name: noop}}
  - {name: qwen-0.5b-zeroshot, policy: {name: qwen-0.5b, device: cpu, dtype: float32}}
  - {name: hillclimb,          policy: {name: solver, solver: hillclimb}}
  - {name: cpsat,              policy: {name: solver, solver: cpsat}}
checks: smoke
```

(`device`/`dtype` are repeated in the row for now; making `run.py` pass the top-level values to policies that
take them is a small follow-up I'd do at the SFT step, when trainers need them too.)

## Tests (the test-writer writes them without seeing the code)

Unit tests use a **tiny random-weight Qwen2 model** from the Hub (a few MB, e.g.
`trl-internal-testing/tiny-Qwen2ForCausalLM-2.5`; the test-writer confirms the exact id). It produces gibberish,
but shapes, determinism and formatting are all testable in seconds. The whole file is skipped when `torch` /
`transformers` aren't installed (`pytest.importorskip`), so `pytest -q` still works without the `train` extras.

1. **Shape:** one list of exactly n strings per prompt (n = 1 greedy; n = 3 with sampling).
2. **Ignores questions** (the old placeholder): greedy outputs are identical for `questions=None`, the real
   questions, and the questions shuffled.
3. **Greedy is deterministic:** the same prompts twice give identical text.
4. **Sampling is seeded:** same seed → identical; `n = 3` sampled; `n > 1` with greedy raises `ValueError`.
5. **One formatting function:** `format_prompt(p)` equals the tokenizer's
   `apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)`.
6. **Only new text:** a completion never contains the prompt or special tokens like `<|im_end|>`.
7. **Length cap:** each completion is at most `max_new_tokens` tokens when re-tokenized (test with a small cap).
8. **Batching doesn't change answers:** greedy outputs with `batch_size=1` and `batch_size=4` are equal.
9. **Registry:** `build("policy", {"name": "qwen-0.5b", "model": <tiny id>})` gives an `HFPolicy` named
   `qwen-0.5b`, and the preset id for `qwen-0.5b` is `Qwen/Qwen2.5-0.5B-Instruct`.
10. **Through the evaluator:** the tiny model on the fixtures runs end to end; every breakdown is a valid
    tier value (−1.0, −0.5 or in [−0.4, 1.0]) and nothing is above 1.0.

## Gate (proposed)

- `python -m rlvr_scheduler.run configs/zeroshot.yaml` on the Mac prints the table with the zero-shot row, and
  all smoke checks still PASS (they also cover "nothing above 1.0" for the new row).
- **No target for the zero-shot numbers**: DESIGN expects "mostly parse errors or invalid". The point is an
  honest baseline.
- I read all 10 zero-shot completions next to their breakdowns and put them in the report, with the error
  codes that dominate (DESIGN: "read raw completions… no reward hacking"). I also measure the prompt length in
  tokens (DESIGN budget: ≤ ~1k).
- `pytest -q` passes in full.

## Order of work

Owner approves the install → install → test-writer → owner approves the tests → implementation sub-agent
(edits `policies/hf.py`, the registry entries, `configs/zeroshot.yaml`, the `pyproject.toml` pins) → main
session runs the gate, writes the report → commit `step 7: HFPolicy + zero-shot row - gate passed`, then push.

## Owner decisions (supersede the open questions above where they differ)

1. **Nothing torch-related is installed on the Mac** (no free disk). `torch`/`transformers` stay out of the
   `rlvr` env; the HF tests are skipped locally via `pytest.importorskip` and run on Colab.
2. **`hf.py` imports `torch`/`transformers` inside the constructor, not at module level**, so the registry (and
   every local test and the smoke run) still imports without them.
3. **Version pins come from Colab.** `pyproject.toml`'s `train` extras get a placeholder; the owner reports the
   versions after the first Colab run and they are pinned then.
4. **Model revision pin kept:** `HFPolicy(..., revision=...)`; the `qwen-0.5b` preset pins
   `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`, and the tests pin the tiny model
   `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5` at `edca82771e1fad8f0b7ce110ffe770c682043fec`
   (both looked up on the Hub on 2026-12-08). Same weights every run, so baselines stay comparable.
5. **`configs/zeroshot_colab.yaml`**: the same rows as `zeroshot.yaml`, with `device: cuda`, `dtype: float16`
   and `output_dir: /content/drive/MyDrive/rlvr/results/zeroshot`. `configs/zeroshot.yaml` (CPU) stays for
   anyone with the disk space.
6. **`notebooks/colab_run.ipynb`**: mount Drive → clone the repo → `pip install -e '.[train,dev]'` → print the
   torch / transformers versions and the Qwen revision → `pytest -q` (including the HF tests) →
   `python -m rlvr_scheduler.run configs/zeroshot_colab.yaml`. The repo is private, so the clone uses a GitHub
   token stored in Colab's Secrets panel (`GITHUB_TOKEN`), never written into the notebook.
7. **The gate moves to Colab:** the step 7 commit is made now, marked "gate pending"; the zero-shot report
   (`docs/reports/step-7-zeroshot.md`) is written from the Colab run's output.
8. **Decoding is fully explicit** (found while reviewing the implementation): Qwen's pinned
   `generation_config.json` sets `repetition_penalty=1.1`, `top_k=20`, `temperature=0.7`, `top_p=0.8`.
   `HFPolicy` builds its own `GenerationConfig` from scratch (`repetition_penalty=1.0`; when sampling, our
   `temperature`/`top_p` and `top_k=0`), taking only the end-of-sequence tokens from the model. Otherwise greedy
   would not be plain argmax, and the penalty would push the model away from repeating `MOVE` on each line.
