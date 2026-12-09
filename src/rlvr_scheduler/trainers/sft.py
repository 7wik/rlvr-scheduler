"""SFT warm start: teach the model to write CP-SAT's answers, with a LoRA adapter (TRL's SFTTrainer).

Spec: docs/plans/step-8-sft.md. `torch`, `transformers`, `peft`, `trl` and `datasets` are imported inside
`TRLSFT.train` only, so this module (and the registry) still loads on a machine without them. Everything
above `TRLSFT` is pure Python and tested on the Mac.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

from rlvr_scheduler.evaluators.basic import BasicEvaluator
from rlvr_scheduler.interfaces import Codec, InstanceSource, Policy, Reward, Task, Trainer

METRICS_FILE = "sft_metrics.json"
CONFIG_FILE = "train_config.json"


# ---------------------------------------------------------------- the training data
def apply_solution(task: Task):
    """The cached CP-SAT answer applied to the question: each moved activity keeps its duration.

    Returns a NEW Instance (dataclasses.replace); the question itself is never changed."""
    sol = task.answer.solution
    acts = [dataclasses.replace(a, start=sol[a.id], end=sol[a.id] + (a.end - a.start)) if a.id in sol else a
            for a in task.question.activities]
    return dataclasses.replace(task.question, activities=acts)


def build_sft_examples(tasks: list[Task], codec: Codec,
                       format_prompt: Callable[[str], str]) -> list[dict[str, str]]:
    """One {"prompt", "completion"} pair per task, in task order.

    prompt     = exactly what the model sees at evaluation (format_prompt of the codec's prompt).
    completion = CP-SAT's answer as edit lines then END. No end-of-turn token: the trainer adds it.
    """
    examples = []
    for task in tasks:
        revised = apply_solution(task)
        examples.append({
            "prompt": format_prompt(codec.encode(task.question)),
            "completion": codec.render(codec.diff(task.question, revised)),
        })
    return examples


# ---------------------------------------------------------------- checkpoint selection and safe resume
def select_epoch(per_epoch: list[dict[str, Any]]) -> int:
    """The epoch to keep (1-based): best mean_reward, then best mean_improvement, then the earliest."""
    best = 0
    for i, d in enumerate(per_epoch):
        b = per_epoch[best]
        # Strictly better only, so a full tie keeps the earlier epoch.
        if (d["mean_reward"], d["mean_improvement"]) > (b["mean_reward"], b["mean_improvement"]):
            best = i
    return best + 1


def check_resume_config(saved: dict[str, Any], current: dict[str, Any], growable: str = "epochs") -> None:
    """Allow a resume only if the configs are equal, or differ only by a larger `growable` (train longer).

    `growable` is "epochs" for SFT and "max_steps" for GRPO. Otherwise raise ValueError naming every
    differing key. A key in only one of the dicts also differs.
    """
    missing = object()
    differing = [k for k in sorted(set(saved) | set(current)) if saved.get(k, missing) != current.get(k, missing)]
    if growable in differing and growable in saved and growable in current \
            and current[growable] > saved[growable]:
        differing.remove(growable)
    if differing:
        details = ", ".join(f"{k}: saved {saved.get(k)!r}, now {current.get(k)!r}" for k in differing)
        raise ValueError(f"cannot resume: the training config changed ({details}). "
                         f"Use a new output_dir, or change only {growable} (larger) to train longer.")


# ---------------------------------------------------------------- the trainer
class TRLSFT(Trainer):
    """Fine-tunes an HFPolicy with LoRA on CP-SAT's answers to the train split, keeping the best epoch on val."""

    def __init__(self, codec: Codec, train_split: str = "train", val_split: str = "val",
                 lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05,
                 target_modules: str | list[str] = "all-linear", epochs: int = 3, lr: float = 2e-4,
                 warmup_ratio: float = 0.1, batch_size: int = 4, grad_accum: int = 2, max_length: int = 1536,
                 seed: int = 0, output_dir: str | None = None):
        # The test split is for the final table only: never train on it or pick checkpoints with it.
        if "test" in (train_split, val_split):
            raise ValueError(f"SFT must not use the test split (train_split={train_split!r}, "
                             f"val_split={val_split!r}); use train/val")
        # transformers reads a warmup value below 1 as a share of all steps, and 1 or more as a step count.
        if not 0.0 <= warmup_ratio < 1.0:
            raise ValueError(f"warmup_ratio must be in [0, 1), got {warmup_ratio}")
        self.codec = codec
        self.train_split = train_split
        self.val_split = val_split
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules
        self.epochs = epochs
        self.lr = lr
        self.warmup_ratio = warmup_ratio
        self.batch_size = batch_size
        self.grad_accum = grad_accum
        self.max_length = max_length
        self.seed = seed
        self.output_dir = output_dir

    # ------------------------------------------------------------ small helpers
    def folder(self, cfg: dict[str, Any]) -> Path:
        """Where checkpoints, sft_metrics.json and train_config.json go: output_dir, else <run dir>/<row>/sft."""
        if self.output_dir is not None:
            return Path(self.output_dir)
        return Path(cfg["output_dir"]) / cfg["row"] / "sft"

    def train_config(self, policy: Policy, source: InstanceSource) -> dict[str, Any]:
        """Everything that defines this training run, saved next to the checkpoints (owner decision 11)."""
        split = source.splits[self.train_split]
        if "path" not in split:
            raise ValueError(f"SFT needs a frozen train split ({{path: ...}}), got {split}")
        path = split["path"]
        config = {
            "train_path": str(path),
            "train_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "lr": self.lr, "warmup_ratio": self.warmup_ratio,
            "lora_r": self.lora_r, "lora_alpha": self.lora_alpha, "lora_dropout": self.lora_dropout,
            "target_modules": self.target_modules,
            "batch_size": self.batch_size, "grad_accum": self.grad_accum, "seed": self.seed,
            "max_length": self.max_length, "epochs": self.epochs,
            "model": policy.model_id, "revision": policy.revision,
        }
        # A JSON round trip, so it compares equal to the copy read back from disk (e.g. tuple -> list).
        return json.loads(json.dumps(config))

    def check_lengths(self, examples: list[dict[str, str]], tokenizer) -> None:
        """No silent truncation: every prompt + completion must fit in max_length tokens."""
        for i, ex in enumerate(examples):
            n = len(tokenizer(ex["prompt"] + ex["completion"])["input_ids"])
            if n > self.max_length:
                raise ValueError(f"train example {i} is {n} tokens, more than max_length={self.max_length}; "
                                 "raise max_length (examples are never truncated)")

    # ------------------------------------------------------------ training
    def train(self, policy: Policy, source: InstanceSource, reward: Reward, cfg: dict[str, Any]) -> Policy:
        """Train a LoRA adapter on `policy.model`, evaluate it on val after every epoch, and return the same
        policy with the best epoch's adapter loaded (in eval mode)."""
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import TrainerCallback, set_seed
        from transformers.trainer_utils import get_last_checkpoint
        from trl import SFTConfig, SFTTrainer

        if next(policy.model.parameters()).dtype == torch.float16:
            raise ValueError("SFT needs float32 policy weights (dtype: float32); on a GPU training then uses "
                             "fp16 mixed precision. LoRA training on float16 weights fails with fp16-gradient errors.")
        folder = self.folder(cfg)
        on_cuda = str(policy.device).startswith("cuda")

        # Data: the evaluation prompt, and CP-SAT's answer plus the end-of-turn token (the model learns to stop).
        # TRL adds an eos only to completions that do not already end with one, so it is never added twice.
        eos = policy.tokenizer.eos_token
        examples = build_sft_examples(source.load(self.train_split), self.codec, policy.format_prompt)
        examples = [{"prompt": ex["prompt"], "completion": ex["completion"] + eos} for ex in examples]
        self.check_lengths(examples, policy.tokenizer)
        val_tasks = source.load(self.val_split)

        # Safe resume: check the saved config BEFORE touching anything (owner decision 11).
        current = self.train_config(policy, source)
        last = get_last_checkpoint(str(folder)) if folder.is_dir() else None
        if last is not None:
            saved_file = folder / CONFIG_FILE
            if not saved_file.is_file():
                raise ValueError(f"{folder} has checkpoints but no {CONFIG_FILE}; cannot check it is safe to resume")
            check_resume_config(json.loads(saved_file.read_text()), current)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / CONFIG_FILE).write_text(json.dumps(current, indent=2) + "\n")

        # Per-epoch val metrics so far (a resume keeps the earlier epochs' entries).
        metrics_file = folder / METRICS_FILE
        metrics = json.loads(metrics_file.read_text()) if last is not None and metrics_file.is_file() else {}
        per_epoch: list[dict[str, Any]] = metrics.get("epochs", [])

        # LoRA on the frozen base: get_peft_model freezes every base weight; only the adapter trains.
        set_seed(self.seed)   # the adapter's random start is the same on every run
        lora = LoraConfig(r=self.lora_r, lora_alpha=self.lora_alpha, lora_dropout=self.lora_dropout,
                          target_modules=self.target_modules, task_type="CAUSAL_LM")
        policy.model = get_peft_model(policy.model, lora)
        use_cache = policy.model.config.use_cache   # the Trainer turns the cache off; restored at the end

        evaluator = BasicEvaluator(self.codec, reward)

        class EvalAfterSave(TrainerCallback):
            """After each epoch's checkpoint is saved, score it on val and rewrite sft_metrics.json."""

            def on_save(self, args, state, control, **kwargs):
                checkpoint = (folder / f"checkpoint-{state.global_step}").resolve()
                if any(d["checkpoint"] == str(checkpoint) for d in per_epoch):
                    return
                policy.model.eval()
                # fork_rng: evaluation must not change the random numbers training uses next.
                with torch.random.fork_rng():
                    m = evaluator.run(policy, val_tasks)
                policy.model.train()
                totals = [b.total for b in m.breakdowns.values()]
                per_epoch.append({
                    "epoch": round(state.epoch), "checkpoint": str(checkpoint),
                    "mean_reward": sum(totals) / len(totals), "mean_improvement": m.metrics.mean_improvement,
                    "parse_rate": m.metrics.parse_rate, "valid_rate": m.metrics.valid_rate,
                    "noop_rate": m.metrics.noop_rate,
                })
                write_metrics(metrics_file, per_epoch)

        args = SFTConfig(
            output_dir=str(folder),
            num_train_epochs=self.epochs,
            learning_rate=self.lr,
            warmup_steps=self.warmup_ratio,          # transformers 5: a value below 1 is a share of all steps
            per_device_train_batch_size=self.batch_size,
            gradient_accumulation_steps=self.grad_accum,
            max_length=self.max_length,
            completion_only_loss=True,               # loss on the answer only, not on the ~1k prompt tokens
            save_strategy="epoch",
            save_total_limit=None,                   # keep every epoch's checkpoint
            seed=self.seed,
            fp16=on_cuda,                            # float32 weights, fp16 mixed precision on the GPU
            bf16=False,                              # TRL turns bf16 on when fp16 is off; the T4 lacks it
            use_cpu=not on_cuda,                     # train where the policy lives (it evaluates there too)
            logging_steps=5,
            report_to="none",
        )
        trainer = SFTTrainer(model=policy.model, args=args, train_dataset=Dataset.from_list(examples),
                             processing_class=policy.tokenizer, callbacks=[EvalAfterSave()])
        trainer.train(resume_from_checkpoint=last)

        # Load the best epoch's adapter weights into the same model, then hand back the policy for evaluation.
        if not per_epoch:
            raise RuntimeError(f"no val metrics in {metrics_file}: no epoch was evaluated")
        kept = per_epoch[select_epoch(per_epoch) - 1]["checkpoint"]
        policy.model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
        policy.model.load_adapter(kept, adapter_name=policy.model.active_adapter, torch_device=str(policy.device))
        policy.model.config.use_cache = use_cache
        policy.model.eval()
        return policy


def write_metrics(path: Path, per_epoch: list[dict[str, Any]]) -> None:
    """Write the per-epoch val metrics and the epoch kept so far (select_epoch)."""
    k = select_epoch(per_epoch)
    data = {"epochs": per_epoch, "kept_epoch": k, "kept_checkpoint": per_epoch[k - 1]["checkpoint"]}
    path.write_text(json.dumps(data, indent=2) + "\n")
