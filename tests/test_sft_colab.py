"""Tests for step 8, SFT warm start: the torch half (spec: docs/plans/step-8-sft.md, "TRLSFT", "Tests" 6-10).

Written before the implementation. torch / transformers / peft / trl are not installed on the Mac, so this whole
module skips there and runs on Colab. Tests 1-5 and 11 are in tests/test_sft.py.

Every test uses the tiny random-weight Qwen2 model pinned in step 7, on CPU in float32, trained for a few steps
on 4 fixture tasks (val = 2 other fixture tasks). It writes gibberish, so no test checks what it says: only which
weights moved, what was written to output_dir, which positions carry loss, and that greedy outputs agree.
Expected values come from the spec's rules, from HF Trainer's standard checkpoint files (`checkpoint-<step>`,
`trainer_state.json`), from the tokenizer itself, from `select_epoch` (hand-tested in tests/test_sft.py), and from
the owner's decisions 10-11 (layout `<output_dir>/<row>/sft`, `sft_metrics.json`, `train_config.json`, safe resume).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
trl = pytest.importorskip("trl")
peft = pytest.importorskip("peft")

from conftest import load_tiny_records, record_to_task  # noqa: E402
from rlvr_scheduler.codecs.edit_codec import EditCodec  # noqa: E402
from rlvr_scheduler.policies.hf import HFPolicy  # noqa: E402
from rlvr_scheduler.rewards.tiered import TieredReward  # noqa: E402
from rlvr_scheduler.sources.intraday import IntradaySource  # noqa: E402
from rlvr_scheduler.trainers.sft import TRLSFT, build_sft_examples, select_epoch  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TINY_REV = "edca82771e1fad8f0b7ce110ffe770c682043fec"

# Short-completion fixtures for training, two others for val. 4 tasks / batch 2 / accum 1 = 2 steps per epoch.
TRAIN_IDS = ("hand-01", "tiny-00", "tiny-05", "tiny-07")
VAL_IDS = ("tiny-03", "tiny-04")
METRIC_KEYS = ("mean_reward", "mean_improvement", "parse_rate", "valid_rate", "noop_rate")
ROW = "sft-only"
# Trainer settings used everywhere (LoRA values are the spec defaults, written out so train_config.json can be checked).
TRAINER_KWARGS = dict(lora_r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                      epochs=2, lr=1e-3, warmup_ratio=0.0, batch_size=2, grad_accum=1, max_length=4096, seed=0)


def make_policy(**overrides) -> HFPolicy:
    kwargs = dict(model=TINY, revision=TINY_REV, device="cpu", dtype="float32", max_new_tokens=16,
                  do_sample=False, temperature=1.0, top_p=1.0, seed=0, batch_size=4)
    kwargs.update(overrides)
    return HFPolicy(**kwargs)


def make_trainer(out: Path | None, **overrides) -> TRLSFT:
    kwargs = dict(TRAINER_KWARGS, output_dir=None if out is None else str(out))
    kwargs.update(overrides)
    return TRLSFT(EditCodec(), **kwargs)


def checkpoints(out: Path) -> list[Path]:
    """HF Trainer's checkpoint folders `checkpoint-<global step>`, sorted by step."""
    found = [p for p in out.rglob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()]
    return sorted(found, key=lambda p: int(p.name.split("-")[-1]))


def read_sft_metrics(folder: Path, epochs: int) -> tuple[list[dict], int, Path]:
    """Owner decision 10: `sft_metrics.json` in the trainer's folder holds {"epochs": [...], "kept_epoch": k,
    "kept_checkpoint": <path>}. Returns the per-epoch list (one dict per epoch, the five metric keys each), the
    kept epoch and the kept checkpoint path (a relative path is read against the folder)."""
    f = folder / "sft_metrics.json"
    assert f.is_file(), f"missing {f}"
    data = json.loads(f.read_text())
    assert {"epochs", "kept_epoch", "kept_checkpoint"} <= set(data), sorted(data)
    per_epoch, kept = data["epochs"], data["kept_epoch"]
    assert isinstance(per_epoch, list) and len(per_epoch) == epochs
    for d in per_epoch:
        missing = [k for k in METRIC_KEYS if k not in d]
        assert not missing, f"epoch entry lacks {missing}"
    assert isinstance(kept, int) and not isinstance(kept, bool) and 1 <= kept <= epochs
    ck = Path(data["kept_checkpoint"])
    if not ck.is_absolute():
        ck = folder / ck
    return per_epoch, kept, ck


def strip_peft_name(name: str) -> str:
    """Map a peft-wrapped parameter name back to the base model's name."""
    if name.startswith("base_model.model."):
        name = name[len("base_model.model."):]
    return name.replace(".base_layer", "")


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def tasks_by_id():
    return {t.id: t for t in (record_to_task(r) for r in load_tiny_records())}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """train.jsonl / val.jsonl written from the fixtures (their bytes are hashed in test_train_config_saved)."""
    d = tmp_path_factory.mktemp("sft_data")
    recs = {r["id"]: r for r in load_tiny_records()}
    for split, ids in (("train", TRAIN_IDS), ("val", VAL_IDS)):
        (d / f"{split}.jsonl").write_text("".join(json.dumps(recs[i]) + "\n" for i in ids))
    return d


@pytest.fixture(scope="module")
def source(data_dir):
    d = data_dir
    return IntradaySource({"train": {"path": str(d / "train.jsonl")}, "val": {"path": str(d / "val.jsonl")}},
                          cache_dir=str(d / "cache"))


@pytest.fixture(scope="module")
def reward():
    return TieredReward(EditCodec())


@pytest.fixture(scope="module")
def val_prompts(tasks_by_id):
    codec = EditCodec()
    return [codec.encode(tasks_by_id[i].question) for i in VAL_IDS]


@pytest.fixture(scope="module")
def sft_run(tmp_path_factory, source, reward):
    """One shared 2-epoch run. A spy on SFTTrainer.compute_loss records the batches the loss sees and which
    parameters had requires_grad, without changing what the trainer does.

    The trainer gets output_dir=None and run.py's cfg ({"output_dir": run dir, "row": row name}), so by owner
    decision 10 its files go to <run dir>/<row>/sft; `folder` is that path."""
    out = tmp_path_factory.mktemp("sft_run")
    folder = out / ROW / "sft"
    policy = make_policy()
    before = {n: p.detach().clone() for n, p in policy.model.named_parameters()}
    batches: list[dict] = []
    trainable: set[str] = set()
    orig = trl.SFTTrainer.compute_loss

    def spy(self, model, inputs, *args, **kwargs):
        batches.append({k: v.detach().cpu().clone() for k, v in inputs.items() if torch.is_tensor(v)})
        trainable.update(n for n, p in model.named_parameters() if p.requires_grad)
        return orig(self, model, inputs, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trl.SFTTrainer, "compute_loss", spy)
        returned = make_trainer(None, epochs=2).train(policy, source, reward, {"output_dir": str(out), "row": ROW})
    examples = build_sft_examples(source.load("train"), EditCodec(), policy.format_prompt)
    return dict(out=out, folder=folder, before=before, returned=returned, batches=batches, trainable=trainable,
                examples=examples, epochs=2, trainer_kwargs=dict(TRAINER_KWARGS, epochs=2))


# ---------------------------------------------------------------- 6. returns a trained HFPolicy
def test_returns_hfpolicy_that_generates(sft_run, val_prompts):
    """Spec: train returns an HFPolicy with the best adapter loaded, so generate follows the Policy contract (one list of one str per prompt)."""
    p = sft_run["returned"]
    assert isinstance(p, HFPolicy)
    out = p.generate(val_prompts, n=1)
    assert len(out) == len(val_prompts)
    assert all(len(row) == 1 and isinstance(row[0], str) for row in out)


def test_only_lora_params_trainable(sft_run):
    """Spec: LoRA on a frozen base, so every parameter with requires_grad during training is a LoRA parameter (and some are)."""
    trainable = sft_run["trainable"]
    assert sft_run["batches"], "compute_loss never ran: did training use trl.SFTTrainer?"
    assert trainable, "no trainable parameters seen during training"
    assert all("lora_" in n for n in trainable), sorted(n for n in trainable if "lora_" not in n)


def test_base_weights_unchanged_and_lora_trained(sft_run):
    """LoRA leaves base weights frozen, so each base tensor equals its pre-training copy; lora_B starts at zero, so a nonzero lora_B proves training moved the adapter."""
    model = sft_run["returned"].model
    params = dict(model.named_parameters())
    lora = {n: p for n, p in params.items() if "lora_" in n}
    assert lora, "returned policy has no LoRA parameters loaded"
    base = {strip_peft_name(n): p for n, p in params.items() if "lora_" not in n}
    before = sft_run["before"]
    missing = set(before) - set(base)
    assert not missing, f"base parameters not found after training: {sorted(missing)[:5]}"
    for n, t in before.items():
        assert torch.equal(base[n].detach().cpu(), t.cpu()), f"base weight changed: {n}"
    assert any("lora_B" in n and p.detach().abs().sum() > 0 for n, p in lora.items())


# ---------------------------------------------------------------- 7. checkpoints and resume
def test_checkpoint_per_epoch(sft_run):
    """Owner decision 10: one checkpoint per epoch, none deleted, in <output_dir>/<row>/sft, so a 2-epoch run leaves exactly 2 checkpoint folders there and none elsewhere."""
    assert sft_run["folder"].is_dir(), f"expected the trainer's folder at {sft_run['folder']}"
    assert len(checkpoints(sft_run["folder"])) == sft_run["epochs"]
    assert checkpoints(sft_run["out"]) == checkpoints(sft_run["folder"])


def test_epoch_metrics_saved_and_kept_epoch_follows_rule(sft_run):
    """Owner decisions 9-10: sft_metrics.json holds one entry per epoch (5 metric keys), kept_epoch is what select_epoch picks, and kept_checkpoint is that epoch's checkpoint."""
    per_epoch, kept, kept_ck = read_sft_metrics(sft_run["folder"], sft_run["epochs"])
    for d in per_epoch:
        assert -1.0 <= d["mean_reward"] <= 1.0          # reward tiers: -1.0 floor, 1.0 ceiling
        for k in ("parse_rate", "valid_rate", "noop_rate"):
            assert 0.0 <= d[k] <= 1.0
        assert d["valid_rate"] <= d["parse_rate"]       # valid means parsed AND no violations
    assert kept == select_epoch(per_epoch)
    assert kept_ck.resolve() == checkpoints(sft_run["folder"])[kept - 1].resolve()   # one checkpoint per epoch


def test_train_config_saved(sft_run, data_dir):
    """Owner decision 11: train_config.json next to the checkpoints records the trainer's own hyperparameters, the model id and revision, and the train file's path and sha256 (= hashlib.sha256 of the bytes we wrote)."""
    f = sft_run["folder"] / "train_config.json"
    assert f.is_file(), f"missing {f}"
    cfg = json.loads(f.read_text())
    for key, value in sft_run["trainer_kwargs"].items():
        assert key in cfg, f"train_config.json lacks {key!r}"
        expected = pytest.approx(value) if isinstance(value, float) else value
        assert cfg[key] == expected, f"{key}: saved {cfg[key]!r}, trainer built with {value!r}"
    # The spec does not name the path / sha / model keys, so look for the values among the top-level entries.
    train_file = data_dir / "train.jsonl"
    sha = hashlib.sha256(train_file.read_bytes()).hexdigest()
    values = [v for v in cfg.values() if isinstance(v, str)]
    assert sha in values, "train file sha256 not recorded"
    assert any(Path(v).resolve() == train_file.resolve() for v in values if v.endswith(".jsonl")), \
        "train file path not recorded"
    assert TINY in values, "base model id not recorded"
    assert TINY_REV in values, "base model revision not recorded"

def test_resume_continues_from_checkpoint(tmp_path, source, reward):
    """Spec + owner decisions 10-11: a second train call on the same output_dir with only a larger epochs resumes, so epoch 1's checkpoint is left untouched, the run ends at global_step = 2 x the epoch-1 step, and sft_metrics.json keeps epoch 1's entry.

    Robustness: a restart from step 0 would also end at 2 x s1 but would re-save checkpoint-s1, so the check is that
    no file in checkpoint-s1 was rewritten (same mtime_ns and bytes), plus HF's trainer_state.json global_step."""
    make_trainer(tmp_path, epochs=1).train(make_policy(), source, reward, {"output_dir": str(tmp_path)})
    (ck1,) = checkpoints(tmp_path)
    s1 = int(ck1.name.split("-")[-1])
    (epoch1_entry,), _, _ = read_sft_metrics(tmp_path, 1)
    snap = {f: (f.stat().st_mtime_ns, f.read_bytes()) for f in ck1.rglob("*") if f.is_file()}
    assert snap

    make_trainer(tmp_path, epochs=2).train(make_policy(), source, reward, {"output_dir": str(tmp_path)})
    cks = checkpoints(tmp_path)
    assert ck1 in cks, "epoch-1 checkpoint disappeared"
    for f, (mtime, data) in snap.items():
        assert f.stat().st_mtime_ns == mtime and f.read_bytes() == data, f"rewritten on resume: {f}"
    last = cks[-1]
    assert int(last.name.split("-")[-1]) == 2 * s1
    state = json.loads((last / "trainer_state.json").read_text())
    assert state["global_step"] == 2 * s1
    per_epoch, _, _ = read_sft_metrics(tmp_path, 2)
    assert per_epoch[0] == epoch1_entry, "resume rewrote or dropped epoch 1's metrics entry"


def test_resume_with_changed_config_raises(tmp_path, source, reward):
    """Owner decision 11: resuming into a folder whose train_config.json has a different lr must raise ValueError naming "lr", and must not add checkpoints."""
    make_trainer(tmp_path, epochs=1).train(make_policy(), source, reward, {"output_dir": str(tmp_path)})
    before = checkpoints(tmp_path)
    assert len(before) == 1
    with pytest.raises(ValueError, match="lr"):
        make_trainer(tmp_path, epochs=1, lr=TRAINER_KWARGS["lr"] / 2).train(
            make_policy(), source, reward, {"output_dir": str(tmp_path)})
    assert checkpoints(tmp_path) == before


# ---------------------------------------------------------------- 8. no truncation
def test_example_longer_than_max_length_raises(tmp_path, source, reward):
    """Spec: no truncation; every fixture prompt is ~1k+ characters, far over 16 tokens, so max_length=16 must raise ValueError."""
    with pytest.raises(ValueError):
        make_trainer(tmp_path, epochs=1, max_length=16).train(make_policy(), source, reward,
                                                              {"output_dir": str(tmp_path)})


# ---------------------------------------------------------------- 9. completion-only loss
def test_completion_only_loss(sft_run):
    """Spec: loss on the completion only, so in each batch row the loss-carrying ids decode to exactly completion + eos and the whole row decodes to prompt + completion + eos."""
    tok = sft_run["returned"].tokenizer
    eos = tok.eos_token
    full = {ex["prompt"] + ex["completion"] + eos for ex in sft_run["examples"]}
    targets = {ex["completion"] + eos for ex in sft_run["examples"]}
    rows = 0
    for b in sft_run["batches"]:
        ids = b["input_ids"]
        attn = b["attention_mask"].bool() if "attention_mask" in b else torch.ones_like(ids, dtype=torch.bool)
        if "labels" in b:                               # what the loss actually reads (-100 = no loss)
            loss_pos = b["labels"] != -100
        else:
            loss_pos = b["completion_mask"].bool() & attn
        for i in range(ids.shape[0]):
            rows += 1
            dec = lambda m: tok.decode(ids[i][m], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            assert dec(attn[i]) in full, "a row is not prompt + completion + eos"
            assert dec(loss_pos[i]) in targets, f"loss positions decode to {dec(loss_pos[i])!r}"
            if "labels" in b:
                assert torch.equal(b["labels"][i][loss_pos[i]], ids[i][loss_pos[i]])
    assert rows >= len(sft_run["examples"])            # at least one full epoch of rows was seen


# ---------------------------------------------------------------- 10. adapter loading
def test_adapter_reload_reproduces_greedy(sft_run, val_prompts):
    """Greedy decoding is deterministic, so loading sft_metrics.json's kept_checkpoint with HFPolicy(adapter=...) must give the returned policy's exact outputs."""
    _, _, kept_ck = read_sft_metrics(sft_run["folder"], sft_run["epochs"])
    reloaded = make_policy(adapter=str(kept_ck))
    assert reloaded.generate(val_prompts, n=1) == sft_run["returned"].generate(val_prompts, n=1)
