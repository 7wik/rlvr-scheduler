"""Tests for step 9, GRPO trainer: the torch half (spec: docs/plans/step-9-grpo.md, "TRLGRPO", "API fixed for the
test-writer and implementer", "Tests" Colab).

Written before the implementation. torch / transformers / peft / trl are not installed on the Mac, so this whole
module skips there and runs on Colab (CPU is enough).

Every run uses the tiny random-weight Qwen2 model pinned in step 7, on CPU in float32, with very small settings
(G=2, 2 prompts per step, 8 completion tokens, train_tasks=2 out of a 3-task train file, val = 2 other tasks).

The random model writes gibberish, so its answers would all be -1.0 and every group would have zero advantage
(nothing to learn, nothing to check). The main run therefore FORCES the sampled text with a logits processor added
to `GenerationMixin.generate` (generation itself still runs normally, including any stop strings): completions
alternate, by global row index, between the tokens of "END\\nMOVE" (+ eos) and "hello" (+ eos). TRL puts a group's
G copies of a prompt next to each other, so with G=2 every group is one "END\\nMOVE" and one "hello":
- cut at END, "END\\nMOVE" becomes "END": a no-op, reward (sb-sb)/(sb-so) = 0.0;
- "hello" has no END line: a parse error, reward -1.0 (DESIGN's tiers).
So each step's expected metrics are worked out by hand: reward -0.5, parse 0.5, valid 0.5, no-op 0.5,
zero-advantage share 0.0, and the nonzero advantages make the LoRA actually move. The forcing also applies to the
val evals (2 rows each, so the global parity is kept): every eval, including step 0, is one "END" (0.0) and one
"hello" (-1.0), so every eval ties at mean_reward -0.5 / mean_improvement 0.0 and step 0 is kept.

Owner decision on the tests (choice 3 changed): a val eval also runs at step 0, before any GRPO update, with the
fresh no-op adapter saved as `checkpoint-0` (save_pretrained, not an HF Trainer checkpoint), and
grpo_select.json records "rl_improved" = kept_step > 0. The two consistency tests at the end (step-0 eval equals
the sft-only / zero-shot row) run WITHOUT forcing, on the real greedy outputs.

Other expected values come from the spec's rules (file names and keys, selection rule, resume rule, merge before
GRPO), from HF Trainer's standard checkpoint files (`checkpoint-<step>`, `trainer_state.json`), from hashlib, and
from peft's own merge_and_unload on a hand-made adapter.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
trl = pytest.importorskip("trl")
peft = pytest.importorskip("peft")

from conftest import load_tiny_records  # noqa: E402
from rlvr_scheduler.codecs.edit_codec import EditCodec  # noqa: E402
from rlvr_scheduler.evaluators.basic import BasicEvaluator  # noqa: E402
from rlvr_scheduler.interfaces import Reward  # noqa: E402
from rlvr_scheduler.policies.hf import HFPolicy  # noqa: E402
from rlvr_scheduler.rewards.tiered import TieredReward  # noqa: E402
from rlvr_scheduler.sources.intraday import IntradaySource  # noqa: E402
from rlvr_scheduler.trainers.grpo import TRLGRPO  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TINY_REV = "edca82771e1fad8f0b7ce110ffe770c682043fec"

TRAIN_IDS = ("hand-01", "tiny-00", "tiny-05")     # train_tasks=2 keeps hand-01 and tiny-00
KEPT_TRAIN_IDS = {"hand-01", "tiny-00"}
VAL_IDS = ("tiny-03", "tiny-04")
ROW = "rl-only"
GROUP, PROMPTS = 2, 2
PER_STEP = GROUP * PROMPTS                        # spec: one optimizer step = prompts_per_step x G completions
TRAINER_KWARGS = dict(lora_r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                      group_size=GROUP, kl_beta=0.04, lr=1e-3, max_steps=2, prompts_per_step=PROMPTS,
                      temperature=1.0, max_completion_length=8, eval_every=1, train_tasks=2, seed=0)
CONFIG_KEYS = ("train_path", "train_sha256", "lora_r", "lora_alpha", "lora_dropout", "target_modules",
               "group_size", "kl_beta", "lr", "max_steps", "prompts_per_step", "temperature",
               "max_completion_length", "eval_every", "train_tasks", "seed", "model", "revision", "start_adapter")
METRIC_LINE_KEYS = ("step", "reward", "parse_rate", "valid_rate", "noop_rate", "zero_adv_share", "kl",
                    "completion_length")
EVAL_KEYS = ("step", "checkpoint", "mean_reward", "mean_improvement", "parse_rate", "valid_rate", "noop_rate")


def make_policy(**overrides) -> HFPolicy:
    kwargs = dict(model=TINY, revision=TINY_REV, device="cpu", dtype="float32", max_new_tokens=8,
                  do_sample=False, temperature=1.0, top_p=1.0, seed=0, batch_size=4)
    kwargs.update(overrides)
    return HFPolicy(**kwargs)


def make_trainer(out: Path | None, **overrides) -> TRLGRPO:
    kwargs = dict(TRAINER_KWARGS, output_dir=None if out is None else str(out))
    kwargs.update(overrides)
    return TRLGRPO(EditCodec(), **kwargs)


def checkpoints(out: Path) -> list[Path]:
    """Checkpoint folders `checkpoint-<step>`, sorted by step."""
    found = [p for p in out.rglob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()]
    return sorted(found, key=lambda p: int(p.name.split("-")[-1]))


def step_of(p: Path) -> int:
    return int(p.name.split("-")[-1])


def resolve(folder: Path, p: str) -> Path:
    q = Path(p)
    return (q if q.is_absolute() else folder / q).resolve()


def read_metrics(folder: Path) -> list[dict]:
    f = folder / "grpo_metrics.jsonl"
    assert f.is_file(), f"missing {f}"
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()]


def read_select(folder: Path) -> dict:
    f = folder / "grpo_select.json"
    assert f.is_file(), f"missing {f}"
    data = json.loads(f.read_text())
    assert {"evals", "kept_step", "kept_checkpoint", "rl_improved"} <= set(data), sorted(data)
    return data


def best_step(evals: list[dict]) -> int:
    """Spec selection rule, applied by hand: highest mean_reward, then highest mean_improvement, then the earlier step."""
    return min(evals, key=lambda e: (-e["mean_reward"], -e["mean_improvement"], e["step"]))["step"]


def adapter_tensors(ck: Path) -> dict[str, "torch.Tensor"]:
    """The LoRA tensors saved in a checkpoint folder (peft's save_pretrained writes adapter_model.safetensors)."""
    from safetensors.torch import load_file
    files = sorted(ck.rglob("adapter_model.safetensors"))
    assert files, f"no adapter_model.safetensors under {ck}"
    return load_file(str(files[0]))


def snapshot(folder: Path) -> dict[Path, tuple[int, bytes]]:
    return {f: (f.stat().st_mtime_ns, f.read_bytes()) for f in folder.rglob("*") if f.is_file()}


def strip_peft_name(name: str) -> str:
    if name.startswith("base_model.model."):
        name = name[len("base_model.model."):]
    return name.replace(".base_layer", "")


class SpyReward(Reward):
    """Delegates to TieredReward and records (task id, text, breakdown) for every call, in call order."""

    def __init__(self):
        self.inner = TieredReward(EditCodec(), reference="optimum")
        self.calls: list[tuple[str, str, object]] = []

    def __call__(self, task, text):
        bd = self.inner(task, text)
        self.calls.append((task.id, text, bd))
        return bd

    def train_calls(self):
        """Calls made for training tasks (val eval calls use VAL_IDS, which never overlap TRAIN_IDS)."""
        return [c for c in self.calls if c[0] in TRAIN_IDS]


class forced_generation:
    """Context manager: every `GenerationMixin.generate` call gets an extra logits processor that leaves exactly
    one finite logit per row, so row r (global row index across all calls) produces `seqs[r % 2]` and then eos.
    Generation still runs inside transformers, so stop strings / stopping criteria behave as usual."""

    def __init__(self, tokenizer, texts=("END\nMOVE", "hello")):
        self.seqs = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
        self.eos = tokenizer.eos_token_id
        self.count = 0
        self.mp = pytest.MonkeyPatch()

    def __enter__(self):
        orig = transformers.GenerationMixin.generate
        outer = self

        class Force(transformers.LogitsProcessor):
            def __init__(self, prompt_len):
                self.prompt_len = prompt_len
                self.kinds = None

            def __call__(self, input_ids, scores):
                if self.kinds is None:            # first step: assign kinds by global row index
                    n = scores.shape[0]
                    self.kinds = [(outer.count + i) % 2 for i in range(n)]
                    outer.count += n
                step = input_ids.shape[1] - self.prompt_len
                out = torch.full_like(scores, float("-inf"))
                for i, k in enumerate(self.kinds):
                    seq = outer.seqs[k]
                    out[i, seq[step] if step < len(seq) else outer.eos] = 0.0
                return out

        def generate(model_self, *args, **kwargs):
            ids = kwargs.get("input_ids", kwargs.get("inputs", args[0] if args else None))
            procs = kwargs.get("logits_processor") or transformers.LogitsProcessorList()
            procs = transformers.LogitsProcessorList(list(procs) + [Force(ids.shape[1])])
            kwargs["logits_processor"] = procs
            return orig(model_self, *args, **kwargs)

        self.mp.setattr(transformers.GenerationMixin, "generate", generate)
        return self

    def __exit__(self, *exc):
        self.mp.undo()
        return False


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("grpo_data")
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
def run(tmp_path_factory, source):
    """One shared 2-step forced run with output_dir=None and run.py's cfg, so by the spec its files go to
    <cfg output_dir>/<row>/grpo. A spy on GRPOTrainer.compute_loss records which parameters had requires_grad."""
    out = tmp_path_factory.mktemp("grpo_run")
    folder = out / ROW / "grpo"
    policy = make_policy()
    before = {n: p.detach().clone() for n, p in policy.model.named_parameters()}
    reward = SpyReward()
    trainable: set[str] = set()
    loss_calls = []
    orig = trl.GRPOTrainer.compute_loss

    def spy(self, model, inputs, *args, **kwargs):
        loss_calls.append(1)
        trainable.update(n for n, p in model.named_parameters() if p.requires_grad)
        return orig(self, model, inputs, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp, forced_generation(policy.tokenizer):
        mp.setattr(trl.GRPOTrainer, "compute_loss", spy)
        returned = make_trainer(None).train(policy, source, reward, {"output_dir": str(out), "row": ROW})
    return dict(out=out, folder=folder, before=before, returned=returned, reward=reward,
                trainable=trainable, loss_calls=loss_calls)


# ---------------------------------------------------------------- returns a trained HFPolicy, LoRA only
def test_returns_hfpolicy_that_generates(run, source):
    """Spec: train returns an HFPolicy, so generate follows the Policy contract (one list of one str per prompt)."""
    p = run["returned"]
    assert isinstance(p, HFPolicy)
    codec = EditCodec()
    prompts = [codec.encode(t.question) for t in source.load("val")]
    out = p.generate(prompts, n=1)
    assert len(out) == len(prompts) and all(len(r) == 1 and isinstance(r[0], str) for r in out)


def test_only_lora_params_trainable(run):
    """Spec: a fresh LoRA on a frozen base, so every parameter with requires_grad during the loss is a LoRA parameter (and some are)."""
    assert run["loss_calls"], "compute_loss never ran: did training use trl.GRPOTrainer?"
    assert run["trainable"], "no trainable parameters seen during training"
    assert all("lora_" in n for n in run["trainable"]), sorted(n for n in run["trainable"] if "lora_" not in n)


def test_base_weights_unchanged(run):
    """LoRA keeps base weights frozen, so each base tensor of the returned model equals its pre-training copy (and the returned model carries LoRA parameters)."""
    params = dict(run["returned"].model.named_parameters())
    lora = {n: p for n, p in params.items() if "lora_" in n}
    assert lora, "returned policy has no LoRA parameters loaded"
    base = {strip_peft_name(n): p for n, p in params.items() if "lora_" not in n}
    missing = set(run["before"]) - set(base)
    assert not missing, f"base parameters not found after training: {sorted(missing)[:5]}"
    for n, t in run["before"].items():
        assert torch.equal(base[n].detach().cpu(), t.cpu()), f"base weight changed: {n}"


def test_checkpoint0_is_noop_and_lora_moves(run):
    """peft initialises lora_B to 0, so checkpoint-0 (the fresh adapter) has every lora_B == 0; every forced group has rewards [0, -1] (nonzero advantage), so checkpoint-2 has some nonzero lora_B."""
    by_step = {step_of(p): p for p in checkpoints(run["folder"])}
    t0 = adapter_tensors(by_step[0])
    b0 = {n: t for n, t in t0.items() if "lora_B" in n}
    assert b0, "checkpoint-0 holds no lora_B tensors"
    assert all(torch.count_nonzero(t) == 0 for t in b0.values()), "fresh adapter is not a no-op"
    t2 = adapter_tensors(by_step[2])
    assert any("lora_B" in n and torch.count_nonzero(t) > 0 for n, t in t2.items()), "LoRA did not move"


# ---------------------------------------------------------------- reward sees the eval text
def test_reward_receives_completions_cut_at_end(run):
    """Spec: generation stops at END and the reward sees exactly HFPolicy's text, so the forced "END\\nMOVE" arrives as "END" (nothing after END), and "hello" arrives without END."""
    calls = run["reward"].train_calls()
    assert calls, "the reward was never called on a training task"
    for _, text, _ in calls:
        if "END" in text:
            assert text.split("END", 1)[1].strip() == "", f"text after END reached the reward: {text!r}"
    texts = [c[1].strip() for c in calls]
    assert texts == ["END", "hello"] * (len(texts) // 2), texts


def test_reward_calls_count_and_tasks(run):
    """Spec: one optimizer step = prompts_per_step x G completions and train_tasks=2 keeps the first two train tasks, so 2 steps make 2 x 4 reward calls, all on hand-01 / tiny-00."""
    calls = run["reward"].train_calls()
    assert len(calls) == TRAINER_KWARGS["max_steps"] * PER_STEP
    assert {c[0] for c in calls} == KEPT_TRAIN_IDS


def test_reward_totals_follow_tiers(run):
    """DESIGN's tiers: "END" is a no-op, (sb-sb)/(sb-so) = 0.0; "hello" has no END line, a parse error, -1.0."""
    totals = [c[2].total for c in run["reward"].train_calls()]
    assert totals == [0.0, -1.0] * (len(totals) // 2)


# ---------------------------------------------------------------- files
def test_folder_and_checkpoints(run):
    """Spec + owner decision: files go to <cfg output_dir>/<row>/grpo, with checkpoint-0 (fresh adapter) plus one checkpoint every eval_every=1 steps, none deleted, so checkpoint-0, -1, -2 there and nowhere else."""
    assert run["folder"].is_dir(), f"expected the trainer's folder at {run['folder']}"
    cks = checkpoints(run["folder"])
    assert [step_of(p) for p in cks] == [0, 1, 2]
    assert checkpoints(run["out"]) == cks


def test_train_config_saved(run, data_dir):
    """Spec: train_config.json holds every listed key; trainer values as built, model/revision of the tiny model, the train file's path and hashlib sha256, start_adapter null (built without adapter)."""
    f = run["folder"] / "train_config.json"
    assert f.is_file(), f"missing {f}"
    cfg = json.loads(f.read_text())
    missing = [k for k in CONFIG_KEYS if k not in cfg]
    assert not missing, f"train_config.json lacks {missing}"
    for key, value in TRAINER_KWARGS.items():
        expected = pytest.approx(value) if isinstance(value, float) else value
        assert cfg[key] == expected, f"{key}: saved {cfg[key]!r}, trainer built with {value!r}"
    train_file = data_dir / "train.jsonl"
    assert cfg["train_sha256"] == hashlib.sha256(train_file.read_bytes()).hexdigest()
    assert Path(cfg["train_path"]).resolve() == train_file.resolve()
    assert cfg["model"] == TINY
    assert cfg["revision"] == TINY_REV
    assert cfg["start_adapter"] is None


def test_metrics_lines(run):
    """Spec: grpo_metrics.jsonl has one line per training step (1, 2; step 0 is not a training step) with the listed keys; rates in [0, 1], kl a finite number (k3 estimator is >= 0), positive completion length."""
    lines = read_metrics(run["folder"])
    assert [ln.get("step") for ln in lines] == [1, 2]
    for ln in lines:
        missing = [k for k in METRIC_LINE_KEYS if k not in ln]
        assert not missing, f"metrics line lacks {missing}"
        for k in ("parse_rate", "valid_rate", "noop_rate", "zero_adv_share"):
            assert 0.0 <= ln[k] <= 1.0, (k, ln[k])
        assert ln["valid_rate"] <= ln["parse_rate"]
        assert -1.0 <= ln["reward"] <= 1.0
        assert math.isfinite(ln["kl"]) and ln["kl"] >= -1e-6
        assert ln["completion_length"] > 0


def test_metrics_match_forced_breakdowns(run):
    """Hand-worked from the forced groups [END -> 0.0, hello -> -1.0] x 2 per step: reward -0.5, parse 2/4, valid 2/4 (a no-op of a valid published schedule is valid), no-op 2/4, no all-equal group -> 0.0."""
    for ln in read_metrics(run["folder"]):
        assert ln["reward"] == pytest.approx(-0.5)
        assert ln["parse_rate"] == pytest.approx(0.5)
        assert ln["valid_rate"] == pytest.approx(0.5)
        assert ln["noop_rate"] == pytest.approx(0.5)
        assert ln["zero_adv_share"] == pytest.approx(0.0)


def test_select_file_and_kept_checkpoint(run):
    """Spec + owner decision: grpo_select.json has one eval per checkpoint (steps 0, 1, 2, listed keys, checkpoint = that step's folder); kept_step / kept_checkpoint follow best mean_reward, then mean_improvement, then earlier, with step 0 a candidate; rl_improved == (kept_step > 0)."""
    folder = run["folder"]
    data = read_select(folder)
    evals = data["evals"]
    assert [e.get("step") for e in evals] == [0, 1, 2]
    by_step = {step_of(p): p.resolve() for p in checkpoints(folder)}
    for e in evals:
        missing = [k for k in EVAL_KEYS if k not in e]
        assert not missing, f"eval entry lacks {missing}"
        assert resolve(folder, e["checkpoint"]) == by_step[e["step"]]
        assert -1.0 <= e["mean_reward"] <= 1.0
        for k in ("parse_rate", "valid_rate", "noop_rate"):
            assert 0.0 <= e[k] <= 1.0
    assert data["kept_step"] == best_step(evals)
    assert resolve(folder, data["kept_checkpoint"]) == by_step[data["kept_step"]]
    assert data["rl_improved"] is (data["kept_step"] > 0)


def test_forced_evals_tie_so_step0_kept(run):
    """Hand-worked: under forcing every val eval (step 0 too) is one "END" (0.0, improvement 0.0) and one "hello" (-1.0, improvement 0), so mean_reward -0.5, mean_improvement 0.0, parse/valid/no-op 0.5 at every step; all tie, the earliest (step 0) is kept and rl_improved is false."""
    data = read_select(run["folder"])
    for e in data["evals"]:
        assert e["mean_reward"] == pytest.approx(-0.5), e
        assert e["mean_improvement"] == pytest.approx(0.0), e
        for k in ("parse_rate", "valid_rate", "noop_rate"):
            assert e[k] == pytest.approx(0.5), (k, e)
    assert data["kept_step"] == 0
    assert data["rl_improved"] is False


def test_rl_improved_rule_hand_cases():
    """Hand cases of the selection rule the Colab files are checked against: step 0 wins ties (rl_improved false); a strictly better later step wins (rl_improved true)."""
    def ev(step, r, i):
        return {"step": step, "mean_reward": r, "mean_improvement": i}
    assert best_step([ev(0, -0.5, 0.0), ev(1, -0.5, 0.0), ev(2, -0.5, 0.0)]) == 0
    assert best_step([ev(0, -0.5, 0.0), ev(1, -0.5, 0.1), ev(2, -0.6, 0.9)]) == 1
    assert best_step([ev(0, 0.2, 0.0), ev(1, -0.1, 0.5)]) == 0


# ---------------------------------------------------------------- resume
def test_resume_continues_and_keeps_earlier_entries(tmp_path, source):
    """Spec + owner decision: a rerun with only a larger max_steps (2 -> 3) resumes, so checkpoints 0-2 are not rewritten (step 0 is kept, not redone), checkpoint-3 has global_step 3, and the step 1-2 metrics lines and step 0-2 evals are kept as they were."""
    make_trainer(tmp_path, max_steps=2).train(make_policy(), source, SpyReward(), {"output_dir": str(tmp_path)})
    cks = checkpoints(tmp_path)
    assert [step_of(p) for p in cks] == [0, 1, 2]
    snap = {f: v for ck in cks for f, v in snapshot(ck).items()}
    assert snap
    lines_before = read_metrics(tmp_path)
    evals_before = read_select(tmp_path)["evals"]

    make_trainer(tmp_path, max_steps=3).train(make_policy(), source, SpyReward(), {"output_dir": str(tmp_path)})
    cks = checkpoints(tmp_path)
    assert [step_of(p) for p in cks] == [0, 1, 2, 3]
    for f, (mtime, data) in snap.items():
        assert f.stat().st_mtime_ns == mtime and f.read_bytes() == data, f"rewritten on resume: {f}"
    state = json.loads((cks[-1] / "trainer_state.json").read_text())
    assert state["global_step"] == 3
    lines = read_metrics(tmp_path)
    assert [ln["step"] for ln in lines] == [1, 2, 3]
    assert lines[:2] == lines_before
    data = read_select(tmp_path)
    assert [e["step"] for e in data["evals"]] == [0, 1, 2, 3]
    assert data["evals"][:3] == evals_before
    assert data["kept_step"] == best_step(data["evals"])
    assert data["rl_improved"] is (data["kept_step"] > 0)


def test_resume_with_changed_lr_raises_and_touches_nothing(tmp_path, source):
    """Spec: resume is guarded by check_resume_config, so a different lr raises ValueError naming "lr" before anything is written: every file in the folder keeps its bytes and mtime, and no file is added."""
    make_trainer(tmp_path, max_steps=1).train(make_policy(), source, SpyReward(), {"output_dir": str(tmp_path)})
    snap = snapshot(tmp_path)
    assert snap
    with pytest.raises(ValueError, match="lr"):
        make_trainer(tmp_path, max_steps=1, lr=TRAINER_KWARGS["lr"] / 2).train(
            make_policy(), source, SpyReward(), {"output_dir": str(tmp_path)})
    after = snapshot(tmp_path)
    assert set(after) == set(snap), "files added or removed by the refused resume"
    for f, v in snap.items():
        assert after[f] == v, f"changed by the refused resume: {f}"


# ---------------------------------------------------------------- merge before GRPO, step-0 consistency
# These runs are NOT forced: the step-0 eval must reproduce the real greedy outputs of the sft-only / zero-shot rows.
CONSISTENCY_KEYS = ("mean_reward", "mean_improvement", "parse_rate", "valid_rate", "noop_rate")
PROBE = "MOVE a0_b1 11:00\nEND"


@pytest.fixture(scope="module")
def sft_adapter(tmp_path_factory):
    """A hand-made "SFT" LoRA (peft get_peft_model on the tiny model) with lora_B perturbed, so merging it really
    changes the model; plus reference logits on PROBE computed by peft itself for base and base+adapter merged."""
    d = tmp_path_factory.mktemp("sft_adapter")
    tok = transformers.AutoTokenizer.from_pretrained(TINY, revision=TINY_REV)
    ids = tok(PROBE, return_tensors="pt").input_ids
    base = transformers.AutoModelForCausalLM.from_pretrained(TINY, revision=TINY_REV, torch_dtype=torch.float32)
    lora = peft.get_peft_model(base, peft.LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0,
                                                     target_modules="all-linear", task_type="CAUSAL_LM"))
    torch.manual_seed(0)
    with torch.no_grad():
        for n, p in lora.named_parameters():
            if "lora_B" in n:
                p.normal_(0.0, 0.5)
    lora.save_pretrained(str(d))
    with torch.no_grad():
        plain = transformers.AutoModelForCausalLM.from_pretrained(TINY, revision=TINY_REV, torch_dtype=torch.float32)
        plain.eval()
        base_logits = plain(input_ids=ids).logits
        merged = peft.PeftModel.from_pretrained(plain, str(d)).merge_and_unload()
        merged.eval()
        merged_logits = merged(input_ids=ids).logits
    assert (merged_logits - base_logits).abs().max() > 1e-3, "perturbed adapter is a no-op; tests would prove nothing"
    return dict(path=d, ids=ids, merged_logits=merged_logits)


def unforced_run(out: Path, policy: HFPolicy, source, row: str, ids=None, **trainer_overrides):
    """A 1-step unforced run. Spies (behaviour unchanged): the first compute_loss call records the model's logits on
    `ids` in eval mode (before any optimizer step), and every BasicEvaluator.run call records its EvalResult."""
    first: list = []
    evals: list = []
    orig_loss = trl.GRPOTrainer.compute_loss
    orig_run = BasicEvaluator.run

    def loss_spy(self, model, inputs, *args, **kwargs):
        if not first and ids is not None:
            was_training = model.training
            model.eval()
            with torch.no_grad():
                first.append(model(input_ids=ids.to(next(model.parameters()).device)).logits.cpu())
            model.train(was_training)
        return orig_loss(self, model, inputs, *args, **kwargs)

    def run_spy(self, pol, tasks):
        res = orig_run(self, pol, tasks)
        evals.append(res)
        return res

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trl.GRPOTrainer, "compute_loss", loss_spy)
        mp.setattr(BasicEvaluator, "run", run_spy)
        returned = make_trainer(out, **{"max_steps": 1, "lora_dropout": 0.0, **trainer_overrides}).train(
            policy, source, SpyReward(), {"output_dir": str(out), "row": row})
    return dict(out=out, returned=returned, first_logits=first, eval_results=evals)


def reference_row(source, **policy_kwargs):
    """The table row the step-0 eval must equal: an HFPolicy with the same generation settings (greedy, cap 8 =
    max_completion_length) evaluated by BasicEvaluator(codec, reward) on the same val tasks."""
    codec = EditCodec()
    res = BasicEvaluator(codec, TieredReward(codec, reference="optimum")).run(make_policy(**policy_kwargs),
                                                                              source.load("val"))
    totals = [b.total for b in res.breakdowns.values()]
    m = res.metrics
    return res, {"mean_reward": sum(totals) / len(totals), "mean_improvement": m.mean_improvement,
                 "parse_rate": m.parse_rate, "valid_rate": m.valid_rate, "noop_rate": m.noop_rate}


def check_step0_equals(run_out: dict, ref_res, ref_metrics: dict) -> None:
    data = read_select(run_out["out"])
    assert [e["step"] for e in data["evals"]] == [0, 1]
    step0 = data["evals"][0]
    for k in CONSISTENCY_KEYS:
        # same quantities over the same 2 tasks; approx only absorbs summation order (1e-12), not model differences
        assert step0[k] == pytest.approx(ref_metrics[k], rel=1e-12, abs=1e-12), (k, step0[k], ref_metrics[k])
    # The metrics alone are weak on a random model (likely all -1.0), so the step-0 completions must match too.
    evals = run_out["eval_results"]
    assert len(evals) == 2, f"expected BasicEvaluator.run at steps 0 and 1, saw {len(evals)} calls"
    assert evals[0].completions == ref_res.completions


@pytest.fixture(scope="module")
def merge_run(tmp_path_factory, source, sft_adapter):
    out = tmp_path_factory.mktemp("grpo_merge")
    policy = make_policy(adapter=str(sft_adapter["path"]))
    assert policy.adapter == str(sft_adapter["path"])          # spec: HFPolicy remembers self.adapter
    return unforced_run(out, policy, source, "sft+rl", ids=sft_adapter["ids"])


def test_merge_start_adapter_recorded(merge_run, sft_adapter):
    """Spec: train_config.json's start_adapter is the adapter path the policy was built with."""
    cfg = json.loads((merge_run["out"] / "train_config.json").read_text())
    assert cfg["start_adapter"] is not None
    assert Path(cfg["start_adapter"]).resolve() == sft_adapter["path"].resolve()


def test_merge_fresh_adapter_is_noop_at_first_loss(merge_run, sft_adapter):
    """Spec "Merge before GRPO": at the first loss call (before any update) the model is merged SFT + fresh LoRA with B = 0, so its logits equal peft's merge_and_unload of the SFT adapter (float32 tolerance 1e-4)."""
    assert merge_run["first_logits"], "compute_loss never ran"
    torch.testing.assert_close(merge_run["first_logits"][0], sft_adapter["merged_logits"], atol=1e-4, rtol=1e-4)


def test_merge_adapter_off_is_sft_model(merge_run, sft_adapter):
    """Owner-approved choice 5: the returned model with its GRPO adapter disabled equals the merged SFT model (float32 tolerance 1e-4), so KL's "adapter off" reference is the SFT model, not the base."""
    model = merge_run["returned"].model
    assert hasattr(model, "disable_adapter"), "returned model carries no (GRPO) adapter"
    model.eval()
    with torch.no_grad(), model.disable_adapter():
        off = model(input_ids=sft_adapter["ids"].to(next(model.parameters()).device)).logits.cpu()
    torch.testing.assert_close(off, sft_adapter["merged_logits"], atol=1e-4, rtol=1e-4)


def test_sft_rl_step0_equals_sft_only_row(merge_run, sft_adapter, source):
    """Owner decision: for sft+rl, step 0 is the SFT model plus a no-op adapter, so its val metrics (and greedy completions) equal HFPolicy(tiny, adapter=<same LoRA>) evaluated by BasicEvaluator on the same val tasks with the same settings."""
    ref_res, ref_metrics = reference_row(source, adapter=str(sft_adapter["path"]))
    check_step0_equals(merge_run, ref_res, ref_metrics)


def test_rl_only_step0_equals_zero_shot_row(tmp_path, source):
    """Owner decision: for rl-only, step 0 is the base model plus a LoRA with B = 0 (adds exactly 0), so its val metrics (and greedy completions) equal HFPolicy(tiny) with no adapter evaluated by BasicEvaluator on the same val tasks."""
    run_out = unforced_run(tmp_path, make_policy(), source, "rl-only")
    ref_res, ref_metrics = reference_row(source)
    check_step0_equals(run_out, ref_res, ref_metrics)


# ---------------------------------------------------------------- val evals are always greedy
def test_val_evals_greedy_even_for_sampling_policy(tmp_path, source):
    """Contract: val evals are always greedy with the policy's max_new_tokens, whatever the policy samples, and the policy's settings are restored after each eval.

    Setup: a sampling policy, no forcing, lr=0.0 and max_steps=1, so the step-0 and step-1 evals see identical
    weights (the fresh adapter, B = 0, never updated), which equal the base model exactly.
    - The two recorded BasicEvaluator.run completions are identical, because greedy decoding of identical weights is deterministic (sampling at temperature 1.0 on a random model would almost surely differ).
    - They equal a greedy HFPolicy(tiny) zero-shot run on the same val tasks, because a LoRA with B = 0 adds exactly 0 and greedy picks the same argmax tokens.
    - policy.do_sample is True after train returns, because the eval must restore the policy's own sampling setting.
    """
    policy = make_policy(do_sample=True, temperature=1.0, seed=0)
    run_out = unforced_run(tmp_path, policy, source, "rl-only", lr=0.0)
    evals = run_out["eval_results"]
    assert len(evals) == 2, f"expected BasicEvaluator.run at steps 0 and 1, saw {len(evals)} calls"
    assert evals[0].completions == evals[1].completions
    ref_res, _ = reference_row(source)                     # make_policy() default: do_sample=False, cap 8
    assert evals[0].completions == ref_res.completions
    assert policy.do_sample is True
