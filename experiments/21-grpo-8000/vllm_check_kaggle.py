# Exp 21 add-on, point 5: vLLM check on C 8,000 (merged in float32, saved float16 by rlvr-vllm-prep), val-050..099.
# Greedy (T 0, n 1), then 16 samples (T 1.0), HFPolicy's settings written out. Scoring happens on the Mac.
import glob, os, subprocess, time
T0, LIMIT = time.time(), 1080
OUT = "/kaggle/working"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def sh(cmd, timeout):
    left = LIMIT - (time.time() - T0)
    print(f"\n$ {cmd}   (limit {min(timeout, left):.0f} s)", flush=True)
    t = time.time()
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=max(1, min(timeout, left)))
    except subprocess.TimeoutExpired as e:
        print(f"TIMEOUT after {time.time() - t:.0f} s", flush=True)
        return None
    print(r.stdout[-6000:], r.stderr[-4000:], f"[exit {r.returncode}, {time.time() - t:.0f} s]", sep="\n", flush=True)
    return r

merged = sorted(glob.glob("/kaggle/input/**/merged-c8000/config.json", recursive=True))[0].rsplit("/", 1)[0]
prompts = sorted(glob.glob("/kaggle/input/**/prompts50.json", recursive=True))[0]
sh(f"cp -r {merged} /tmp/merged-c8000", 60)
sh("pip install -q uv && uv venv -q /tmp/vllm-env && uv pip install -q --python /tmp/vllm-env/bin/python vllm", 300)

GEN = """
import json, time

def main():
    t0 = time.time()
    import vllm
    from vllm import LLM, SamplingParams
    print("vllm", vllm.__version__, flush=True)
    ps = json.load(open("PROMPTS"))
    # generation_config="vllm": do not take Qwen's generation_config.json (repetition penalty 1.1, top_k 20, ...)
    llm = LLM(model="/tmp/merged-c8000", dtype="float16", seed=0, max_model_len=4096, gpu_memory_utilization=0.85,
              generation_config="vllm")
    tok = llm.get_tokenizer()
    # HFPolicy.format_prompt, then tokenized without adding special tokens again
    ids = [tok(tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=False,
                                       add_generation_prompt=True), add_special_tokens=False)["input_ids"] for p in ps]
    inputs = [{"prompt_token_ids": x} for x in ids]
    same = dict(top_p=1.0, top_k=0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                max_tokens=1472, stop=["END"], include_stop_str_in_output=True,
                stop_token_ids=[151645, 151643], seed=0)          # Qwen's two eos ids, as HFPolicy stops on
    print(f"LOAD {time.time() - t0:.1f} s", flush=True)
    for name, sp in (("greedy", SamplingParams(n=1, temperature=0.0, **same)),
                     ("samples", SamplingParams(n=16, temperature=1.0, **same))):
        t = time.time()
        outs = llm.generate(inputs, sp)          # all 50 tasks in one call
        sec = time.time() - t
        rows = [{"task_id": p["task_id"], "completions": [c.text for c in o.outputs],
                 "finish": [c.finish_reason for c in o.outputs]} for p, o in zip(ps, outs)]
        json.dump(rows, open(f"OUTDIR/vllm-{name}.json", "w"))
        cut = sum(f == "length" for r in rows for f in r["finish"])
        print(f"{name.upper()} {sec:.1f} s for {sum(len(r['finish']) for r in rows)} answers, cut at the limit {cut}", flush=True)

if __name__ == "__main__":
    main()
""".replace("PROMPTS", prompts).replace("OUTDIR", OUT)
open("/tmp/gen.py", "w").write(GEN)
sh(f"/tmp/vllm-env/bin/python /tmp/gen.py > {OUT}/vllm-run.log 2>&1; grep -E 'vllm |LOAD|GREEDY|SAMPLES|Error|error' {OUT}/vllm-run.log | grep -v 'Attempted to load' | tail -40", 700)
print(f"\nTOTAL script time {time.time() - T0:.0f} s", flush=True)
