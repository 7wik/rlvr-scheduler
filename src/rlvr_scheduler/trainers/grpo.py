"""GRPO: improve the policy with its own sampled answers, scored by our reward (TRL's GRPOTrainer, LoRA).

Spec: docs/plans/step-9-grpo.md. `torch`, `transformers`, `peft`, `trl` and `datasets` are imported inside
`TRLGRPO.train` only, so this module (and the registry) still loads on a machine without them. Everything
above `TRLGRPO` is pure Python and tested on the Mac.

One GRPO step in plain words: take `prompts_per_step` training prompts, sample `group_size` answers for each,
score every answer with the reward, and push the model towards the answers that beat their group's average.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from rlvr_scheduler.evaluators.basic import BasicEvaluator
from rlvr_scheduler.interfaces import Codec, InstanceSource, Policy, Reward, RewardBreakdown, Task, Trainer
from rlvr_scheduler.policies.hf import STOP_STRINGS
from rlvr_scheduler.trainers.sft import check_resume_config, select_epoch

CONFIG_FILE = "train_config.json"
METRICS_FILE = "grpo_metrics.jsonl"     # one line per training step
SELECT_FILE = "grpo_select.json"        # val evals and the checkpoint kept
MICRO_BATCH = 2                         # completions per forward/backward pass (T4 memory, ~2k-token prompts)


# ---------------------------------------------------------------- pure helpers (tested on the Mac)
def build_grpo_rows(tasks: list[Task], codec: Codec, format_prompt: Callable[[str], str],
                    train_tasks: int | None = None) -> list[dict[str, str]]:
    """One {"prompt", "task_id"} row per task, in task order (`train_tasks=k` keeps the first k).

    The prompt is exactly what the model sees at evaluation. The answer key never enters it: the reward
    looks the task up by its id instead.
    """
    kept = tasks if train_tasks is None else tasks[:train_tasks]
    return [{"prompt": format_prompt(codec.encode(t.question)), "task_id": t.id} for t in kept]


def make_reward_fn(reward: Reward, tasks: list[Task]) -> Callable[..., list[float]]:
    """The reward in the shape TRL calls it: one float per completion, `reward(task, completion).total`.

    TRL passes every extra dataset column (here `task_id`) plus a few extras of its own (`completion_ids`,
    `trainer_state`, ...), which are ignored. `fn.last_breakdowns` keeps the breakdowns of the last call, in
    order, for the step metrics. An unknown task id raises KeyError: the wrapper never guesses a task.
    """
    by_id = {t.id: t for t in tasks}

    def tiered_reward(prompts: list[str], completions: list[str], task_id: list[str],
                      **kwargs: Any) -> list[float]:
        breakdowns = [reward(by_id[i], text) for i, text in zip(task_id, completions, strict=True)]
        tiered_reward.last_breakdowns = breakdowns
        return [float(b.total) for b in breakdowns]

    tiered_reward.last_breakdowns = []
    return tiered_reward


def step_metrics(breakdowns: list[RewardBreakdown], group_size: int) -> dict[str, float]:
    """Mean reward and parse / valid / no-op rates of one step's sampled answers, plus the share of groups
    where every answer got the same reward (zero advantage: such a group teaches nothing).

    Consecutive runs of `group_size` breakdowns are one group (TRL puts a prompt's answers next to each other).
    """
    n = len(breakdowns)
    groups = [breakdowns[i:i + group_size] for i in range(0, n, group_size)]
    return {
        "reward": sum(b.total for b in breakdowns) / n,
        "parse_rate": sum(b.parsed for b in breakdowns) / n,
        "valid_rate": sum(b.parsed and b.n_violations == 0 for b in breakdowns) / n,
        "noop_rate": sum(b.is_noop for b in breakdowns) / n,
        "zero_adv_share": sum(len({b.total for b in g}) == 1 for g in groups) / len(groups),
    }


def write_select(path: Path, evals: list[dict[str, Any]]) -> None:
    """Write the val evals and the checkpoint kept so far: best mean_reward, then mean_improvement, then the
    earlier step (the same rule as SFT; `evals` is in step order, so a tie keeps the earlier step)."""
    kept = evals[select_epoch(evals) - 1]
    data = {"evals": evals, "kept_step": kept["step"], "kept_checkpoint": kept["checkpoint"],
            "rl_improved": kept["step"] > 0}
    path.write_text(json.dumps(data, indent=2) + "\n")


def last_trainer_checkpoint(folder: Path) -> Path | None:
    """The latest HF Trainer checkpoint (`checkpoint-<step>` with a trainer_state.json), or None.

    checkpoint-0 is only the fresh adapter (no trainer state), so it is never a resume point."""
    found = [p for p in folder.glob("checkpoint-*")
             if p.name.split("-")[-1].isdigit() and (p / "trainer_state.json").is_file()]
    return max(found, key=lambda p: int(p.name.split("-")[-1]), default=None)


@contextmanager
def tokenizer_for_generate(model, tokenizer):
    """Stop strings ("END") need the tokenizer at `generate` time, but TRL calls `model.generate` without one.

    While active, every `model.generate` call gets `tokenizer=` added (HFPolicy already passes its own)."""
    plain_generate = model.generate

    def generate(*args, **kwargs):
        kwargs.setdefault("tokenizer", tokenizer)
        return plain_generate(*args, **kwargs)

    model.generate = generate
    try:
        yield
    finally:
        del model.generate      # back to the class's own generate


# ---------------------------------------------------------------- the trainer
class TRLGRPO(Trainer):
    """Trains a fresh LoRA adapter with GRPO on the train split, keeping the best checkpoint on val."""

    def __init__(self, codec: Codec, train_split: str = "train", val_split: str = "val",
                 lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05,
                 target_modules: str | list[str] = "all-linear", group_size: int = 4, kl_beta: float = 0.04,
                 lr: float = 1e-5, max_steps: int = 200, prompts_per_step: int = 4, temperature: float = 1.0,
                 max_completion_length: int = 192, eval_every: int = 25, train_tasks: int | None = None,
                 seed: int = 0, output_dir: str | None = None):
        # The test split is for the final table only: never train on it or pick checkpoints with it.
        if "test" in (train_split, val_split):
            raise ValueError(f"GRPO must not use the test split (train_split={train_split!r}, "
                             f"val_split={val_split!r}); use train/val")
        self.codec = codec
        self.train_split = train_split
        self.val_split = val_split
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules
        self.group_size = group_size
        self.kl_beta = kl_beta
        self.lr = lr
        self.max_steps = max_steps
        self.prompts_per_step = prompts_per_step
        self.temperature = temperature
        self.max_completion_length = max_completion_length
        self.eval_every = eval_every
        self.train_tasks = train_tasks
        self.seed = seed
        self.output_dir = output_dir

    # ------------------------------------------------------------ small helpers
    def folder(self, cfg: dict[str, Any]) -> Path:
        """Where checkpoints and the json files go: output_dir, else <run dir>/<row>/grpo."""
        if self.output_dir is not None:
            return Path(self.output_dir)
        return Path(cfg["output_dir"]) / cfg["row"] / "grpo"

    def train_config(self, policy: Policy, source: InstanceSource) -> dict[str, Any]:
        """Everything that defines this training run, saved next to the checkpoints."""
        split = source.splits[self.train_split]
        if "path" not in split:
            raise ValueError(f"GRPO needs a frozen train split ({{path: ...}}), got {split}")
        path = split["path"]
        config = {
            "train_path": str(path),
            "train_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "lora_r": self.lora_r, "lora_alpha": self.lora_alpha, "lora_dropout": self.lora_dropout,
            "target_modules": self.target_modules,
            "group_size": self.group_size, "kl_beta": self.kl_beta, "lr": self.lr, "max_steps": self.max_steps,
            "prompts_per_step": self.prompts_per_step, "temperature": self.temperature,
            "max_completion_length": self.max_completion_length, "eval_every": self.eval_every,
            "train_tasks": self.train_tasks, "seed": self.seed,
            "model": policy.model_id, "revision": policy.revision, "start_adapter": policy.adapter,
        }
        # A JSON round trip, so it compares equal to the copy read back from disk (e.g. tuple -> list).
        return json.loads(json.dumps(config))

    def check_same_text(self, policy: Policy, rows: list[dict[str, str]]) -> None:
        """Training must see the same tokens and cap as evaluation, so the reward grades the same kind of text."""
        if policy.max_new_tokens != self.max_completion_length:
            raise ValueError(f"max_completion_length={self.max_completion_length} differs from the policy's "
                             f"max_new_tokens={policy.max_new_tokens}; set both to the same cap")
        # TRL tokenizes prompts with the tokenizer's default special tokens, HFPolicy without any.
        prompt = rows[0]["prompt"]
        if policy.tokenizer(prompt)["input_ids"] != policy.tokenizer(prompt, add_special_tokens=False)["input_ids"]:
            raise ValueError("this tokenizer adds special tokens to a prompt, so TRL would not see the same "
                             "prompt tokens as HFPolicy")

    # ------------------------------------------------------------ training
    def train(self, policy: Policy, source: InstanceSource, reward: Reward, cfg: dict[str, Any]) -> Policy:
        """Train a fresh LoRA adapter with GRPO, evaluate it on val at step 0 and at every checkpoint, and
        return the same policy with the best checkpoint's adapter loaded (in eval mode)."""
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel
        from transformers import TrainerCallback
        from trl import GRPOConfig, GRPOTrainer

        if next(policy.model.parameters()).dtype == torch.float16:
            raise ValueError("GRPO needs float32 policy weights (dtype: float32); on a GPU training then uses "
                             "fp16 mixed precision.")
        folder = self.folder(cfg)
        on_cuda = str(policy.device).startswith("cuda")
        G = self.group_size

        train_tasks = source.load(self.train_split)
        val_tasks = source.load(self.val_split)
        rows = build_grpo_rows(train_tasks, self.codec, policy.format_prompt, self.train_tasks)
        kept_ids = {r["task_id"] for r in rows}
        reward_fn = make_reward_fn(reward, [t for t in train_tasks if t.id in kept_ids])
        if not rows:
            raise ValueError(f"no training prompts: split {self.train_split!r} with train_tasks={self.train_tasks}")
        self.check_same_text(policy, rows)
        # TRL drops an incomplete batch of prompts, so with fewer prompts than one step needs (the sanity run's
        # single task) nothing would train. Repeat them: each copy is still its own group of G answers.
        while len(rows) < self.prompts_per_step:
            rows = rows + rows

        # Safe resume: check the saved config BEFORE writing anything (a refused resume touches no file).
        current = self.train_config(policy, source)
        config_file, metrics_file, select_file = folder / CONFIG_FILE, folder / METRICS_FILE, folder / SELECT_FILE
        last = last_trainer_checkpoint(folder) if folder.is_dir() else None
        if config_file.is_file():
            check_resume_config(json.loads(config_file.read_text()), current, growable="max_steps")
        elif last is not None or (folder / "checkpoint-0").is_dir():
            raise ValueError(f"{folder} has checkpoints but no {CONFIG_FILE}; cannot check it is safe to resume")
        folder.mkdir(parents=True, exist_ok=True)
        config_file.write_text(json.dumps(current, indent=2) + "\n")

        # Keep what earlier runs logged up to the step we resume from (later lines would be redone).
        done = int(last.name.split("-")[-1]) if last is not None else 0
        evals: list[dict[str, Any]] = []
        if select_file.is_file():
            evals = [e for e in json.loads(select_file.read_text())["evals"] if e["step"] <= done]
        lines = []
        if metrics_file.is_file():
            lines = [ln for ln in metrics_file.read_text().splitlines() if ln.strip() and json.loads(ln)["step"] <= done]
        metrics_file.write_text("".join(ln + "\n" for ln in lines))

        # sft+rl: merge the SFT adapter into the base weights first, so the fresh LoRA holds only GRPO's change
        # and KL's reference ("adapter off") is the SFT model.
        if isinstance(policy.model, PeftModel):
            policy.model = policy.model.merge_and_unload()
        use_cache = policy.model.config.use_cache   # the Trainer turns the cache off; restored at the end

        evaluator = BasicEvaluator(self.codec, reward)

        def val_eval(step: int) -> None:
            """Greedy val eval of the current adapter, recorded in grpo_select.json (once per step)."""
            if any(e["step"] == step for e in evals):
                return
            was_training, do_sample = policy.model.training, policy.do_sample
            policy.model.eval()
            policy.do_sample = False        # evals are always greedy, whatever the policy samples
            # fork_rng: evaluation must not change the random numbers training uses next.
            with torch.random.fork_rng():
                m = evaluator.run(policy, val_tasks)
            policy.do_sample = do_sample
            policy.model.train(was_training)
            totals = [b.total for b in m.breakdowns.values()]
            evals.append({
                "step": step, "checkpoint": str((folder / f"checkpoint-{step}").resolve()),
                "mean_reward": sum(totals) / len(totals), "mean_improvement": m.metrics.mean_improvement,
                "parse_rate": m.metrics.parse_rate, "valid_rate": m.metrics.valid_rate,
                "noop_rate": m.metrics.noop_rate,
            })
            write_select(select_file, evals)

        class LogAndEval(TrainerCallback):
            """After each step: one line in grpo_metrics.jsonl. After each checkpoint: a val eval."""

            def on_log(self, args, state, control, logs=None, **kwargs):
                if not logs or "loss" not in logs:      # the final summary log has no per-step numbers
                    return
                line = {"step": state.global_step, **step_metrics(reward_fn.last_breakdowns, G),
                        "kl": logs.get("kl"), "completion_length": logs.get("completions/mean_length")}
                with metrics_file.open("a") as f:
                    f.write(json.dumps(line) + "\n")

            def on_save(self, args, state, control, **kwargs):
                val_eval(state.global_step)

        # One optimizer step = one generation of prompts_per_step x G answers, consumed in micro-batches of
        # MICRO_BATCH through gradient accumulation.
        per_step = self.prompts_per_step * G
        micro = MICRO_BATCH if per_step % MICRO_BATCH == 0 else 1
        args = GRPOConfig(
            output_dir=str(folder),
            max_steps=self.max_steps,
            learning_rate=self.lr,
            lr_scheduler_type="constant",            # same lr at every step, also after a resume with more steps
            warmup_steps=0,
            per_device_train_batch_size=micro,
            gradient_accumulation_steps=per_step // micro,
            steps_per_generation=per_step // micro,  # generate once per optimizer step...
            num_iterations=1,                        # ...and use those answers for one update only
            num_generations=G,
            max_completion_length=self.max_completion_length,
            temperature=self.temperature,
            top_p=1.0, top_k=0, min_p=None, repetition_penalty=1.0,   # plain sampling, as in HFPolicy
            generation_kwargs={"stop_strings": STOP_STRINGS},          # stop at END, as in HFPolicy
            use_vllm=False,
            beta=self.kl_beta,                       # KL penalty towards the model with the adapter off
            loss_type="grpo",                        # the original GRPO loss: each answer's tokens averaged
            scale_rewards="group",                   # advantage = (reward - group mean) / group std
            mask_truncated_completions=False,        # a cut-off answer is a real -1.0, as in eval
            remove_unused_columns=False,             # keep task_id: the reward needs it
            shuffle_dataset=True,
            gradient_checkpointing=True,             # T4 memory with ~2k-token prompts
            save_strategy="steps",
            save_steps=self.eval_every,
            save_total_limit=None,                   # keep every checkpoint
            seed=self.seed,
            fp16=on_cuda,                            # float32 weights, fp16 mixed precision on the GPU
            bf16=False,                              # TRL turns bf16 on when fp16 is off; the T4 lacks it
            use_cpu=not on_cuda,                     # train where the policy lives (it evaluates there too)
            logging_steps=1,
            report_to="none",
        )
        # TRL wraps the model with this fresh LoRA itself (seeded, so the start is the same on every run). A model
        # wrapped by TRL from a peft_config gets "adapter disabled" as its KL reference, with no second copy.
        lora = LoraConfig(r=self.lora_r, lora_alpha=self.lora_alpha, lora_dropout=self.lora_dropout,
                          target_modules=self.target_modules, task_type="CAUSAL_LM")
        trainer = GRPOTrainer(model=policy.model, reward_funcs=reward_fn, args=args,
                              train_dataset=Dataset.from_list(rows), processing_class=policy.tokenizer,
                              peft_config=lora, callbacks=[LogAndEval()])
        policy.model = trainer.model

        with tokenizer_for_generate(trainer.model, policy.tokenizer):
            if not any(e["step"] == 0 for e in evals):
                # Step 0: the fresh adapter (a no-op, LoRA B = 0) is a normal selection candidate.
                trainer.model.save_pretrained(str(folder / "checkpoint-0"))
                val_eval(0)
            elif last is None:
                # Restarting from step 0 without redoing its eval: start from exactly the saved fresh adapter.
                trainer.model.load_adapter(str(folder / "checkpoint-0"), adapter_name=trainer.model.active_adapter,
                                           torch_device=str(policy.device))
            trainer.train(resume_from_checkpoint=str(last) if last is not None else None)

        # Load the kept checkpoint's adapter into the same model, then hand back the policy for evaluation.
        kept = evals[select_epoch(evals) - 1]["checkpoint"]
        policy.model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper=False)
        policy.model.load_adapter(kept, adapter_name=policy.model.active_adapter, torch_device=str(policy.device))
        policy.model.config.use_cache = use_cache
        policy.model.eval()
        return policy
