"""Probe: can vLLM serve Qwen2.5-1.5B on a Kaggle T4, with and without an FP8 KV cache?

Run this before the full sweep. It answers four questions per KV-cache dtype:
  1. Does the engine start on this GPU?
  2. Are the answers sane in float16 (Qwen2.5 overflowed to '!!!!' in eager HF fp16)?
  3. How many tokens fit in the KV-cache pool (vLLM reports this as max concurrency)?
  4. Rough throughput and GPU energy per generated token for a small batch.

Each dtype runs in its own subprocess so GPU memory is fully released between runs.

Usage (Kaggle, GPU T4, Internet on):
    pip install -q vllm nvidia-ml-py
    CUDA_VISIBLE_DEVICES=0 python probe_vllm_t4.py
"""
import argparse
import json
import subprocess
import sys
import time

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def nvml_energy_mj():
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(h)  # millijoules since driver load
    except Exception:
        return None


def child(kv_dtype, mem_util, max_len):
    import torch
    from vllm import LLM, SamplingParams

    cc = torch.cuda.get_device_capability(0)
    rec = dict(kv_dtype=kv_dtype, gpu=torch.cuda.get_device_name(0), compute_capability=f"{cc[0]}.{cc[1]}")
    try:
        import vllm
        rec["vllm"] = vllm.__version__
        llm = LLM(model=MODEL, dtype="float16", kv_cache_dtype=kv_dtype,
                  gpu_memory_utilization=mem_util, max_model_len=max_len, enforce_eager=True, seed=0)
    except Exception as e:
        rec.update(status="ENGINE_FAILED", error=f"{type(e).__name__}: {e}"[:400])
        print("PROBE_RESULT " + json.dumps(rec))
        return

    # Sanity: one arithmetic answer and one short needle-in-a-haystack retrieval.
    filler = "The grass is green. The sky is blue. The sun is yellow. " * 150
    needle_prompt = (filler[: len(filler) // 2] + "The secret number is 48213. " + filler[len(filler) // 2:]
                     + "\nWhat is the secret number? Answer with the number only.")
    sp = SamplingParams(temperature=0, max_tokens=16)
    msgs = [[{"role": "user", "content": "What is 17 * 23? Answer with the number only."}],
            [{"role": "user", "content": needle_prompt}]]
    outs = llm.chat(msgs, sp, use_tqdm=False)
    a1, a2 = outs[0].outputs[0].text.strip(), outs[1].outputs[0].text.strip()
    rec.update(answer_math=a1, answer_needle=a2, sane=("391" in a1) and ("48213" in a2))

    # Small batched decode: 32 needle prompts x 128 new tokens.
    sp_long = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True)
    batch = [msgs[1]] * 32
    e0, t0 = nvml_energy_mj(), time.time()
    outs = llm.chat(batch, sp_long, use_tqdm=False)
    dt = time.time() - t0
    e1 = nvml_energy_mj()
    gen = sum(len(o.outputs[0].token_ids) for o in outs)
    rec.update(status="OK", batch=32, gen_tokens=gen, seconds=round(dt, 2), tok_per_s=round(gen / dt, 1),
               joules=None if e0 is None else round((e1 - e0) / 1000, 1),
               j_per_token=None if e0 is None else round((e1 - e0) / 1000 / gen, 4))
    print("PROBE_RESULT " + json.dumps(rec))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--child", default=None, help=argparse.SUPPRESS)
    p.add_argument("--kv-dtypes", nargs="+", default=["auto", "fp8"])
    p.add_argument("--mem-util", type=float, default=0.85)
    p.add_argument("--max-len", type=int, default=4608)
    a = p.parse_args()
    if a.child:
        child(a.child, a.mem_util, a.max_len)
        return

    results = []
    for d in a.kv_dtypes:
        print(f"\n===== kv_cache_dtype={d} =====", flush=True)
        r = subprocess.run([sys.executable, __file__, "--child", d, "--mem-util", str(a.mem_util),
                            "--max-len", str(a.max_len)], capture_output=True, text=True)
        log = r.stdout + r.stderr
        # vLLM logs the KV pool size; keep those lines for the record.
        for line in log.splitlines():
            if any(k in line for k in ("KV cache", "Maximum concurrency", "GPU blocks", "kv_cache")):
                print("   log:", line.strip()[-200:])
        found = [l for l in r.stdout.splitlines() if l.startswith("PROBE_RESULT ")]
        rec = json.loads(found[-1][13:]) if found else dict(kv_dtype=d, status="CRASHED", error=log[-600:])
        results.append(rec)
        print(json.dumps(rec, indent=2))

    print("\n===== SUMMARY =====")
    for r in results:
        print(f"{r['kv_dtype']:>5}: {r.get('status')}  sane={r.get('sane')}  tok/s={r.get('tok_per_s')}  "
              f"J/token={r.get('j_per_token')}  {r.get('error', '')[:120]}")
    json.dump(results, open("probe_results.json", "w"), indent=2)
    print("Wrote probe_results.json. Paste the SUMMARY block and the 'log:' lines back into the chat.")


if __name__ == "__main__":
    main()
