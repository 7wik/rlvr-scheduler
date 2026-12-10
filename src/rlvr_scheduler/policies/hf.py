"""A policy backed by a Hugging Face causal language model (Qwen2.5 first).

It is the policy every training run starts from and the one trained rows are evaluated with.
`torch` and `transformers` are imported inside the methods, not at the top of the file, so this
module (and the registry that imports it) still loads on a machine without them.
"""
from __future__ import annotations

from rlvr_scheduler.interfaces import Policy, Question

# (model id, Hub revision). Pinned so every run uses exactly the same weights.
QWEN_05B = ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775")
QWEN_15B = ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306")

STOP_STRINGS = ["END"]   # the codec's last line; stop there instead of wasting tokens


class HFPolicy(Policy):
    """Answers each prompt with text from a causal LM.

    Greedy by default, so evaluation is deterministic. `n > 1` needs `do_sample=True` (GRPO groups).
    The policy never reads `questions`: the model answers from the prompt alone, as at deployment.
    `adapter` is the path of a saved LoRA checkpoint to load on top of the base model (needs peft), or a
    list of paths: every adapter but the last is merged into the weights in order, and the last stays a
    PEFT adapter (how sft+rl was trained: SFT merged, then GRPO's LoRA on top).
    """

    def __init__(self, model: str, revision: str | None = None, device: str = "cpu",
                 dtype: str = "float32", max_new_tokens: int = 128, do_sample: bool = False,
                 temperature: float = 1.0, top_p: float = 1.0, seed: int = 0, batch_size: int = 4,
                 name: str = "hf", adapter: str | list[str] | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = name
        self.model_id = model        # remembered so a trainer can record which weights it started from
        self.revision = revision
        self.adapter = adapter       # the LoRA checkpoint(s) as given (or None), recorded by trainers
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.batch_size = batch_size
        # Generated token ids per completion from the last generate call (same shape as its result).
        self.last_num_tokens: list[list[int]] = []

        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        # Left padding: every prompt in a batch then ends right where generation begins.
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model, revision=revision, dtype=getattr(torch, dtype))
        if adapter is not None:
            # Saved LoRA checkpoint(s) (e.g. SFT's kept epoch) on top of the base weights.
            from peft import PeftModel
            paths = [adapter] if isinstance(adapter, str) else list(adapter)
            for path in paths[:-1]:
                # Merge each earlier adapter into the weights, so the next one sits on top of it.
                self.model = PeftModel.from_pretrained(self.model, path).merge_and_unload()
            if paths:
                self.model = PeftModel.from_pretrained(self.model, paths[-1])   # the last stays an adapter
        self.model.to(device)
        self.model.eval()

    def format_prompt(self, prompt: str) -> str:
        """Wrap the codec's prompt as one user message in the chat template.

        SFT and GRPO call this same function, so training and evaluation always see identical text.
        """
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)

    def generate(self, prompts: list[str], n: int = 1,
                 questions: list[Question] | None = None) -> list[list[str]]:
        """Return n completions per prompt, in prompt order. `questions` is ignored on purpose."""
        import torch

        if n > 1 and not self.do_sample:
            raise ValueError("n > 1 needs do_sample=True: greedy would repeat one answer n times")
        torch.manual_seed(self.seed)   # reset every call: the same call gives the same samples

        gen_config = self._generation_config(n)
        results: list[list[str]] = []
        counts: list[int] = []
        for i in range(0, len(prompts), self.batch_size):
            texts = [self.format_prompt(p) for p in prompts[i:i + self.batch_size]]
            # add_special_tokens=False: the chat template already put the special tokens in the text.
            enc = self.tokenizer(texts, return_tensors="pt", padding=True,
                                 add_special_tokens=False).to(self.device)
            with torch.no_grad():
                out = self.model.generate(
                    **enc, generation_config=gen_config,
                    tokenizer=self.tokenizer)
            # Keep only the new tokens: every row starts with the (padded) prompt of the same length.
            new_tokens = out[:, enc.input_ids.shape[1]:]
            decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            # Generated length per completion, counted on the ids (decode -> re-encode is lossy).
            # Finished rows are filled with padding up to the batch's longest, so padding isn't counted.
            counts.extend((new_tokens != self.tokenizer.pad_token_id).sum(dim=1).tolist())
            # generate returns the n samples of each prompt next to each other, so cut in groups of n.
            results.extend(decoded[j:j + n] for j in range(0, len(decoded), n))
        # Same shape as the results: one list per prompt, n token counts.
        self.last_num_tokens = [counts[j:j + n] for j in range(0, len(counts), n)]
        return results

    def _generation_config(self, n: int = 1):
        """Decoding settings built from scratch, so the model's own defaults never apply.

        Qwen2.5-Instruct ships generation_config.json with repetition_penalty=1.1, top_k=20,
        temperature=0.7 and top_p=0.8. A repetition penalty would push the model away from repeating
        "MOVE" on every line, and greedy would no longer be plain argmax. Only the end-of-sequence
        tokens are taken from the model (Qwen ends a chat turn with <|im_end|>)."""
        from transformers import GenerationConfig

        sampling = {"temperature": self.temperature, "top_p": self.top_p, "top_k": 0} if self.do_sample else {}
        return GenerationConfig(
            max_new_tokens=self.max_new_tokens, do_sample=self.do_sample, repetition_penalty=1.0,
            num_return_sequences=n,
            stop_strings=STOP_STRINGS, eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id, **sampling)
