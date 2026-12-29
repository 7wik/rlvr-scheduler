# Exp 21: answer generation with vLLM, in its own environment (uv venv), started by exp21.ipynb as a separate process.
# In: a merged model folder, a prompts file (groups of chat-formatted prompts) and a settings file. Out: per group, one
# greedy answer and n sampled answers per task. Scoring stays in exp21.ipynb. HFPolicy's settings, all written out.
import json
import sys
import time


def main():
    model, prompts, settings, out = sys.argv[1:5]
    from vllm import LLM, SamplingParams
    s = json.load(open(settings))
    # generation_config="vllm": ignore Qwen's generation_config.json (repetition penalty 1.1, top_k 20, top_p 0.8)
    llm = LLM(model=model, dtype="float16", seed=0, max_model_len=s["max_model_len"], gpu_memory_utilization=0.85,
              generation_config="vllm")
    tok = llm.get_tokenizer()
    same = dict(top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                max_tokens=s["max_tokens"], stop=["END"], include_stop_str_in_output=True,
                stop_token_ids=s["stop_token_ids"], seed=0)
    for group in json.load(open(prompts)):              # val-050..099 first, then the other 150
        # The text already has the chat template's special tokens: don't add them again.
        inputs = [{"prompt_token_ids": tok(r["text"], add_special_tokens=False)["input_ids"]} for r in group["rows"]]
        for kind, sp in (("greedy", SamplingParams(n=1, temperature=0.0, **same)),
                         ("samples", SamplingParams(n=s["n"], temperature=1.0, **same))):
            t = time.time()
            outs = llm.generate(inputs, sp)             # all tasks of the group in one call
            rows = [{"task_id": r["task_id"], "completions": [c.text for c in o.outputs],
                     "num_tokens": [len(c.token_ids) for c in o.outputs]} for r, o in zip(group["rows"], outs)]
            json.dump(rows, open(f"{out}/{kind}-{group['name']}.json", "w"))
            print(f"VLLM {kind} {group['name']}: {time.time() - t:.0f} s for {len(rows)} tasks", flush=True)


if __name__ == "__main__":      # vLLM starts its worker with spawn, which imports this file again
    main()
