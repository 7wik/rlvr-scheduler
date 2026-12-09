"""Tests for step 7, `HFPolicy` (spec: docs/plans/step-7-hf-policy.md, "HFPolicy", "Tests" 1-10, "Owner decisions").

Written before the implementation. torch / transformers are not installed on the Mac (owner decision 1), so the
whole file is skipped there and runs on Colab.

Every test uses a tiny random-weight Qwen2 model pinned to one revision (owner decision 4). It writes gibberish,
so no test checks *what* it says: only shapes, determinism, formatting, length, and that the evaluator's reward
stays inside its tiers. Expected values come from the transformers tokenizer itself (`apply_chat_template`,
`all_special_tokens`, generated-id counts), from the spec's rules, or from the reward's tier definition (DESIGN).
"""
from __future__ import annotations

import math
import random

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from conftest import load_tiny_records, record_to_task  # noqa: E402
from rlvr_scheduler.codecs.edit_codec import EditCodec  # noqa: E402
from rlvr_scheduler.evaluators.basic import BasicEvaluator  # noqa: E402
from rlvr_scheduler.policies.hf import QWEN_05B, HFPolicy  # noqa: E402
from rlvr_scheduler.registry import build  # noqa: E402
from rlvr_scheduler.rewards.tiered import TieredReward  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TINY_REV = "edca82771e1fad8f0b7ce110ffe770c682043fec"

# Three fixtures of clearly different prompt lengths (1096, 1330, 2318 chars), so batches need left padding.
PROMPT_IDS = ("hand-01", "tiny-00", "tiny-06")


def make_policy(**overrides) -> HFPolicy:
    kwargs = dict(model=TINY, revision=TINY_REV, device="cpu", dtype="float32", max_new_tokens=16,
                  do_sample=False, temperature=1.0, top_p=1.0, seed=0, batch_size=4)
    kwargs.update(overrides)
    return HFPolicy(**kwargs)


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def all_tasks():
    return [record_to_task(r) for r in load_tiny_records()]


@pytest.fixture(scope="module")
def few_tasks(all_tasks):
    by_id = {t.id: t for t in all_tasks}
    return [by_id[i] for i in PROMPT_IDS]


@pytest.fixture(scope="module")
def prompts(few_tasks):
    codec = EditCodec()
    return [codec.encode(t.question) for t in few_tasks]


@pytest.fixture(scope="module")
def greedy():
    """One greedy tiny policy (max_new_tokens 16, batch_size 4) shared by the module, loaded once."""
    return make_policy()


@pytest.fixture(scope="module")
def greedy_out(greedy, prompts):
    """Greedy answers to `prompts` with questions=None, computed once."""
    return greedy.generate(prompts, n=1)


# ---------------------------------------------------------------- 1. shape
def test_shape_greedy_n1(greedy_out, prompts):
    """Policy contract: generate returns one list per prompt with exactly n strings, so n=1 gives len(prompts) lists of 1 str."""
    assert isinstance(greedy_out, list)
    assert len(greedy_out) == len(prompts)
    for row in greedy_out:
        assert isinstance(row, list)
        assert len(row) == 1
        assert all(isinstance(s, str) for s in row)


def test_shape_sampled_n3(prompts):
    """Policy contract: n=3 with sampling gives one list of exactly 3 strings per prompt."""
    p = make_policy(do_sample=True, seed=0)
    out = p.generate(prompts, n=3)
    assert len(out) == len(prompts)
    for row in out:
        assert len(row) == 3
        assert all(isinstance(s, str) for s in row)


# ---------------------------------------------------------------- 2. ignores questions (was test_policies.py #11)
def test_llm_ignores_questions(greedy, greedy_out, prompts, few_tasks):
    """Spec: generate never reads `questions`, so greedy answers with None, the real questions, or shuffled questions are identical."""
    questions = [t.question for t in few_tasks]
    shuffled = list(questions)
    random.Random(0).shuffle(shuffled)
    assert shuffled != questions  # the shuffle really reorders them
    assert greedy.generate(prompts, n=1, questions=questions) == greedy_out
    assert greedy.generate(prompts, n=1, questions=shuffled) == greedy_out


# ---------------------------------------------------------------- 3. greedy is deterministic
def test_greedy_is_deterministic(greedy, greedy_out, prompts):
    """Greedy decoding picks the argmax token every step, so the same prompts twice give identical text."""
    assert greedy.generate(prompts, n=1) == greedy_out


# ---------------------------------------------------------------- 4. sampling is seeded
def test_sampling_same_seed_identical(prompts):
    """Spec: sampling calls torch.manual_seed(seed) per call, so two policies with the same seed give identical samples."""
    a = make_policy(do_sample=True, seed=123).generate(prompts, n=3)
    b = make_policy(do_sample=True, seed=123).generate(prompts, n=3)
    assert a == b


def test_sampling_same_call_twice_identical(prompts):
    """Spec: the seed is reset per call, so the same policy asked twice gives the same samples."""
    p = make_policy(do_sample=True, seed=7)
    assert p.generate(prompts, n=3) == p.generate(prompts, n=3)


def test_greedy_with_n_above_1_raises(greedy, prompts):
    """Spec: n > 1 requires do_sample=True, because greedy would repeat one answer and fake a GRPO group; else ValueError."""
    with pytest.raises(ValueError):
        greedy.generate(prompts, n=2)


# ---------------------------------------------------------------- 5. one formatting function
def test_format_prompt_is_chat_template(greedy, prompts):
    """Spec: format_prompt wraps the codec prompt as one user message with the tokenizer's chat template and add_generation_prompt=True."""
    for p in prompts:
        expected = greedy.tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        assert greedy.format_prompt(p) == expected


# ---------------------------------------------------------------- 6. only new text
def test_completion_is_only_new_text(greedy, greedy_out, prompts):
    """Spec: the returned text is only the new tokens decoded without special tokens, so it holds neither the prompt nor any special token."""
    specials = set(greedy.tokenizer.all_special_tokens) | {"<|im_end|>", "<|im_start|>", "<|endoftext|>"}
    for prompt, row in zip(prompts, greedy_out):
        formatted = greedy.format_prompt(prompt)
        for text in row:
            assert prompt not in text
            assert formatted not in text
            for tok in specials:
                assert tok not in text, f"special token {tok!r} in completion {text!r}"


# ---------------------------------------------------------------- 7. length cap
def _check_counts(p: HFPolicy, out: list[list[str]], cap: int) -> None:
    """last_num_tokens must mirror the shape of `out` (one list per prompt, n ints), each count in [0, cap]."""
    counts = p.last_num_tokens
    assert isinstance(counts, list)
    assert len(counts) == len(out)
    for crow, orow in zip(counts, out):
        assert isinstance(crow, list)
        assert len(crow) == len(orow)
        for c in crow:
            assert isinstance(c, int)
            assert 0 <= c <= cap, f"{c} generated tokens outside [0, {cap}]"


def test_length_cap(prompts):
    """Spec: at most max_new_tokens new ids are generated, so with cap 8 every count in last_num_tokens is in [0, 8]; counting the generated ids directly avoids the lossy decode/re-encode round trip."""
    cap = 8
    p = make_policy(max_new_tokens=cap)
    out = p.generate(prompts, n=1)
    _check_counts(p, out, cap)


def test_length_cap_sampled(prompts):
    """Same cap rule under sampling (GRPO's mode): every count for the n=2 samples is in [0, 8]; counting the generated ids directly avoids the lossy decode/re-encode round trip."""
    cap = 8
    p = make_policy(max_new_tokens=cap, do_sample=True, seed=0)
    out = p.generate(prompts, n=2)
    _check_counts(p, out, cap)


# ---------------------------------------------------------------- 8. batching doesn't change answers
def test_batching_does_not_change_answers(greedy_out, prompts):
    """Spec: batching uses left padding with an attention mask, so greedy answers with batch_size=1 equal those with batch_size=4."""
    one = make_policy(batch_size=1).generate(prompts, n=1)
    assert one == greedy_out


def test_batching_partial_last_batch(prompts):
    """With batch_size=2 and 3 prompts the last batch holds one prompt; answers and their order must still match batch_size=1."""
    two = make_policy(batch_size=2).generate(prompts, n=1)
    one = make_policy(batch_size=1).generate(prompts, n=1)
    assert two == one


# ---------------------------------------------------------------- 9. registry
def test_qwen_05b_preset():
    """Owner decision 4: the qwen-0.5b preset pins Qwen/Qwen2.5-0.5B-Instruct at revision 7ae5576...a775."""
    assert QWEN_05B == ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")


def test_registry_qwen_05b_builds_hfpolicy():
    """Spec: "qwen-0.5b" is HFPolicy with the model preset (overridable), and a policy's name is its registry name."""
    p = build("policy", {"name": "qwen-0.5b", "model": TINY, "revision": TINY_REV,
                         "device": "cpu", "dtype": "float32", "max_new_tokens": 4})
    assert isinstance(p, HFPolicy)
    assert p.name == "qwen-0.5b"


def test_registry_qwen_15b_builds_hfpolicy():
    """Spec: "qwen-1.5b" is also registered as an HFPolicy preset, named after its registry name."""
    p = build("policy", {"name": "qwen-1.5b", "model": TINY, "revision": TINY_REV,
                         "device": "cpu", "dtype": "float32", "max_new_tokens": 4})
    assert isinstance(p, HFPolicy)
    assert p.name == "qwen-1.5b"


# ---------------------------------------------------------------- 10. through the evaluator
def test_through_evaluator_tiers(all_tasks):
    """DESIGN's tiered reward is -1.0 (bad parse), -0.5 (invalid) or clipped to [-0.4, 1.0] (valid), so every total is one of those and none exceeds 1.0."""
    codec = EditCodec()
    policy = make_policy(max_new_tokens=32)
    res = BasicEvaluator(codec, TieredReward(codec)).run(policy, all_tasks)
    assert set(res.breakdowns) == {t.id for t in all_tasks}
    assert set(res.completions) == {t.id for t in all_tasks}
    for tid, b in res.breakdowns.items():
        t = b.total
        ok = math.isclose(t, -1.0) or math.isclose(t, -0.5) or (-0.4 - 1e-9 <= t <= 1.0 + 1e-9)
        assert ok, f"{tid}: total {t} is not a valid tier value"
        assert t <= 1.0 + 1e-9
    assert res.metrics.n == len(all_tasks)
