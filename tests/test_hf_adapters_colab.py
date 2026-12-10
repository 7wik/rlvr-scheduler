"""Tests for step 10, `HFPolicy(adapter=<path or list of paths>)` (spec: docs/plans/step-10-final.md, "Code changes").

Written before the implementation. torch / transformers / peft are not installed on the Mac, so this whole module
skips there and runs on Colab / Kaggle (CPU is enough).

Contract: with a list, every adapter except the last is loaded and merged into the weights in order; the last stays
a PEFT adapter. A single path behaves as today. `self.adapter` stores what was given.

Every reference is built by peft itself on the tiny random-weight Qwen2 model pinned in step 7 (cpu, float32):
- adapter A: get_peft_model on the base, lora_B perturbed, saved;
- adapter B: get_peft_model on (base + A merged by merge_and_unload), lora_B perturbed, saved;
- reference for [A, B]: PeftModel.from_pretrained(merge_and_unload(base + A), B).
The perturbations make each adapter change the logits, which every test checks, so a policy that ignored an adapter
would fail.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from rlvr_scheduler.policies.hf import HFPolicy  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TINY_REV = "edca82771e1fad8f0b7ce110ffe770c682043fec"
PROBE = "MOVE a0_b1 11:00\nEND"
ATOL = 1e-5
CHANGED = 1e-3       # an adapter "really changes" the logits when the max abs difference exceeds this


def make_policy(**overrides) -> HFPolicy:
    kwargs = dict(model=TINY, revision=TINY_REV, device="cpu", dtype="float32", max_new_tokens=8,
                  do_sample=False, temperature=1.0, top_p=1.0, seed=0, batch_size=4)
    kwargs.update(overrides)
    return HFPolicy(**kwargs)


def fresh_base():
    m = transformers.AutoModelForCausalLM.from_pretrained(TINY, revision=TINY_REV, torch_dtype=torch.float32)
    m.eval()
    return m


def logits_of(model, ids):
    model.eval()
    with torch.no_grad():
        return model(input_ids=ids.to(next(model.parameters()).device)).logits.float().cpu()


def max_diff(x, y) -> float:
    return (x - y).abs().max().item()


def make_adapter(model, path, seed: int) -> None:
    """Wrap `model` in a fresh LoRA (peft get_peft_model), set lora_B to random values and save it to `path`."""
    lora = peft.get_peft_model(model, peft.LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0,
                                                      target_modules="all-linear", task_type="CAUSAL_LM"))
    torch.manual_seed(seed)
    with torch.no_grad():
        for n, p in lora.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.5)
    lora.save_pretrained(str(path))


@pytest.fixture(scope="module")
def refs(tmp_path_factory):
    """Adapters A and B saved to disk, plus peft's reference logits on PROBE for base, base+A and (base+A merged)+B."""
    root = tmp_path_factory.mktemp("adapters")
    path_a, path_b = root / "A", root / "B"
    tok = transformers.AutoTokenizer.from_pretrained(TINY, revision=TINY_REV)
    ids = tok(PROBE, return_tensors="pt").input_ids

    make_adapter(fresh_base(), path_a, seed=0)
    merged_for_b = peft.PeftModel.from_pretrained(fresh_base(), str(path_a)).merge_and_unload()
    make_adapter(merged_for_b, path_b, seed=1)

    base_logits = logits_of(fresh_base(), ids)
    a_logits = logits_of(peft.PeftModel.from_pretrained(fresh_base(), str(path_a)), ids)
    merged_a = peft.PeftModel.from_pretrained(fresh_base(), str(path_a)).merge_and_unload()
    merged_a_logits = logits_of(merged_a, ids)
    ab_logits = logits_of(peft.PeftModel.from_pretrained(merged_a, str(path_b)), ids)

    # Guards: each adapter must really move the logits, or the equality tests below would prove nothing.
    assert max_diff(a_logits, base_logits) > CHANGED, "adapter A is a no-op"
    assert max_diff(ab_logits, merged_a_logits) > CHANGED, "adapter B is a no-op"
    assert max_diff(ab_logits, base_logits) > CHANGED
    # Merging A must not change what A computes (peft's own merge, float32).
    assert max_diff(merged_a_logits, a_logits) < ATOL
    return dict(a=str(path_a), b=str(path_b), ids=ids, base=base_logits, a_logits=a_logits, ab=ab_logits)


def test_list_of_two_equals_merge_then_peft(refs):
    """The contract says [A, B] merges A into the weights and keeps B as a PEFT adapter, which is exactly peft's PeftModel.from_pretrained(merge_and_unload(base + A), B); B (and A) really change the logits."""
    pol = make_policy(adapter=[refs["a"], refs["b"]])
    got = logits_of(pol.model, refs["ids"])
    torch.testing.assert_close(got, refs["ab"], atol=ATOL, rtol=ATOL)
    assert max_diff(got, refs["a_logits"]) > CHANGED, "B had no effect"
    assert max_diff(got, refs["base"]) > CHANGED, "adapters had no effect"


def test_list_of_two_keeps_last_as_peft_adapter(refs):
    """The contract says the last adapter stays a PEFT adapter, so disabling it leaves base + A merged, whose logits equal peft's base + A."""
    pol = make_policy(adapter=[refs["a"], refs["b"]])
    model = pol.model
    assert hasattr(model, "disable_adapter"), "the last adapter is not a PEFT adapter"
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        off = model(input_ids=refs["ids"].to(next(model.parameters()).device)).logits.float().cpu()
    torch.testing.assert_close(off, refs["a_logits"], atol=ATOL, rtol=ATOL)


def test_single_path_unchanged(refs):
    """A single path behaves as before step 10: the policy equals peft's base + A, which differs from the base."""
    pol = make_policy(adapter=refs["a"])
    got = logits_of(pol.model, refs["ids"])
    torch.testing.assert_close(got, refs["a_logits"], atol=ATOL, rtol=ATOL)
    assert max_diff(got, refs["base"]) > CHANGED, "adapter A had no effect"


def test_list_of_one_equals_single_path(refs):
    """With [A] there is nothing to merge before the last adapter, so it must equal HFPolicy(adapter=A), i.e. base + A, not the base."""
    one = logits_of(make_policy(adapter=[refs["a"]]).model, refs["ids"])
    single = logits_of(make_policy(adapter=refs["a"]).model, refs["ids"])
    torch.testing.assert_close(one, single, atol=ATOL, rtol=ATOL)
    torch.testing.assert_close(one, refs["a_logits"], atol=ATOL, rtol=ATOL)
    assert max_diff(one, refs["base"]) > CHANGED


def test_no_adapter_is_base(refs):
    """Without an adapter the policy is the plain base model, so its logits equal the base reference (and differ from base + A)."""
    got = logits_of(make_policy().model, refs["ids"])
    torch.testing.assert_close(got, refs["base"], atol=ATOL, rtol=ATOL)
    assert max_diff(got, refs["a_logits"]) > CHANGED


def test_adapter_attribute_stores_what_was_given(refs):
    """The contract says self.adapter stores what was given: the string for a path, the list for a list, None for none."""
    assert make_policy(adapter=refs["a"]).adapter == refs["a"]
    assert make_policy(adapter=[refs["a"]]).adapter == [refs["a"]]
    assert make_policy(adapter=[refs["a"], refs["b"]]).adapter == [refs["a"], refs["b"]]
    assert make_policy().adapter is None


def test_list_of_two_generates(refs):
    """The Policy contract still holds with two adapters: greedy generate returns one list of one str per prompt, and is deterministic."""
    pol = make_policy(adapter=[refs["a"], refs["b"]])
    out1 = pol.generate([PROBE, PROBE + "\n"], n=1)
    out2 = pol.generate([PROBE, PROBE + "\n"], n=1)
    assert len(out1) == 2 and all(len(r) == 1 and isinstance(r[0], str) for r in out1)
    assert out1 == out2
