"""Does a smaller KV cache save energy once the freed memory serves more requests?

The evict_vs_quantize run found that compressing the KV cache saved memory but no energy
per query: one request at a time, a 1.5B model, a ~117 MB cache. PagedAttention (vLLM)
turns freed cache memory into more requests served at once. This experiment asks whether
that extra batching turns memory saved into energy saved.

Design
  Model        Qwen/Qwen2.5-1.5B-Instruct, float16 weights, vLLM offline engine
  KV cache     kv_cache_dtype in {auto (16-bit), fp8 (8-bit)}; same memory budget for both
  Load         N requests submitted at once, N in {1, 4, 16, 32, 64, 128}
  Workload     needle-in-a-haystack prompts of ~3,300 tokens (like RULER 4k), every prompt
               unique, prefix caching off, 128 output tokens per request (EOS ignored)
  Phases       each cell is run twice: prefill only (max_tokens=1) and full (128 tokens);
               decode energy = full - prefill
  Metrics      wall time, tokens/s, GPU energy from NVML's cumulative counter (raw and
               minus idle power), J per output token, J per correct answer, accuracy
               (needle number found in the answer), vLLM's KV-cache capacity from its log
  Repeats      3 per cell, in interleaved order

Runs unattended: a probe checks that each KV dtype starts and gives sane answers. A dtype
that fails is skipped and recorded. If fp8 fails, the 16-bit cache is still swept at two
memory budgets, so memory remains the variable.

Usage:
    CUDA_VISIBLE_DEVICES=0 python kv_serving_energy.py            # probe + sweep + summary
    python kv_serving_energy.py --summarise                         # summary only
"""
import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import threading
import time

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
OUT_DIR = "results"
RESULTS = os.path.join(OUT_DIR, "results.csv")


def set_out_dir(d):
    global OUT_DIR, RESULTS
    OUT_DIR, RESULTS = d, os.path.join(d, "results.csv")
FIELDS = ["engine", "kv_dtype", "mem_util", "phase", "n_requests", "rep", "status", "seconds",
          "prompt_tokens", "output_tokens", "energy_j", "idle_w", "energy_net_j", "mean_w",
          "tok_per_s", "correct", "accuracy", "kv_capacity_tokens", "max_concurrency", "error"]


# ---------------------------------------------------------------- energy
class Energy:
    """Energy from NVML's cumulative counter (mJ), plus mean power sampled at 20 Hz."""

    def __init__(self, index=0):
        import pynvml
        pynvml.nvmlInit()
        self.nv, self.h = pynvml, pynvml.nvmlDeviceGetHandleByIndex(index)

    def counter_j(self):
        return self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000.0

    def power_w(self):
        return self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0

    def idle_w(self, seconds=10):
        e0, t0 = self.counter_j(), time.time()
        time.sleep(seconds)
        return (self.counter_j() - e0) / (time.time() - t0)

    def measure(self, fn):
        samples, stop = [], threading.Event()

        def sample():
            while not stop.is_set():
                samples.append(self.power_w())
                time.sleep(0.05)

        th = threading.Thread(target=sample, daemon=True)
        e0, t0 = self.counter_j(), time.time()
        th.start()
        out = fn()
        dt = time.time() - t0
        e1 = self.counter_j()
        stop.set(); th.join()
        return out, dt, e1 - e0, (sum(samples) / len(samples) if samples else float("nan"))


# ---------------------------------------------------------------- prompts
COLORS = ["red", "blue", "green", "grey", "yellow", "white", "black", "brown", "orange", "purple"]
THINGS = ["fox", "train", "river", "lamp", "garden", "market", "ship", "clock", "bridge", "kettle",
          "school", "forest", "letter", "window", "harbour", "village", "engine", "library"]
VERBS = ["passed", "faced", "followed", "reached", "crossed", "watched", "left", "found"]


def filler_sentence(rng):
    return (f"The {rng.choice(COLORS)} {rng.choice(THINGS)} {rng.choice(VERBS)} "
            f"the {rng.choice(COLORS)} {rng.choice(THINGS)} on day {rng.randint(1, 999)}. ")


def build_prompts(tok, n, target_tokens, seed):
    """n unique needle prompts of about target_tokens tokens each, with the expected answers."""
    rng = random.Random(seed)
    per = len(tok.encode(filler_sentence(random.Random(0))))
    n_sent = max(10, int(target_tokens / per))
    prompts, answers = [], []
    for _ in range(n):
        sents = [filler_sentence(rng) for _ in range(n_sent)]
        code = str(rng.randint(1_000_000, 9_999_999))
        sents.insert(rng.randint(int(0.1 * n_sent), int(0.9 * n_sent)),
                     f"The secret code is {code}. Remember it. ")
        msg = ("Read the text below and answer the question at the end.\n\n" + "".join(sents)
               + "\n\nWhat is the secret code? Answer with the number only.")
        prompts.append(tok.apply_chat_template([{"role": "user", "content": msg}],
                                               tokenize=False, add_generation_prompt=True))
        answers.append(code)
    return prompts, answers


# ---------------------------------------------------------------- one engine
def append_rows(rows):
    os.makedirs(OUT_DIR, exist_ok=True)
    new = not os.path.exists(RESULTS)
    with open(RESULTS, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def run_engine(a):
    """Child process: one vLLM engine (one kv dtype, one memory budget); probe, then sweep."""
    from vllm import LLM, SamplingParams

    engine = f"{a.kv_dtype}@{a.mem_util}"
    base = dict(engine=engine, kv_dtype=a.kv_dtype, mem_util=a.mem_util)
    try:
        llm = LLM(model=MODEL, dtype="float16", kv_cache_dtype=a.kv_dtype,
                  gpu_memory_utilization=a.mem_util, max_model_len=a.max_len,
                  max_num_seqs=max(a.ns), enable_prefix_caching=False,
                  enforce_eager=a.eager, seed=0)
    except Exception as e:
        append_rows([dict(base, phase="probe", status="ENGINE_FAILED", error=f"{type(e).__name__}: {e}"[:300])])
        print("PROBE engine failed:", e, flush=True)
        return
    tok = llm.get_tokenizer()

    # Probe: arithmetic plus 4 needle prompts.
    sp = SamplingParams(temperature=0, max_tokens=12)
    p, ans = build_prompts(tok, 4, a.prompt_tokens, seed=999)
    math = tok.apply_chat_template([{"role": "user", "content": "What is 17 * 23? Answer with the number only."}],
                                   tokenize=False, add_generation_prompt=True)
    outs = llm.generate([math] + p, sp, use_tqdm=False)
    texts = [o.outputs[0].text for o in outs]
    needle_ok = sum(x in t for x, t in zip(ans, texts[1:]))
    sane = ("391" in texts[0]) and needle_ok >= 3
    append_rows([dict(base, phase="probe", status="OK" if sane else "INSANE", n_requests=5,
                      correct=needle_ok, error=json.dumps(texts)[:300])])
    print(f"PROBE {engine}: sane={sane} math={texts[0]!r} needles={needle_ok}/4", flush=True)
    if not sane:
        return

    meter = Energy(0)
    idle = meter.idle_w(10)
    print(f"idle power {idle:.1f} W", flush=True)
    for rep in range(a.reps):
        for n in a.ns:
            for phase, max_tokens in (("prefill", 1), ("full", a.out_tokens)):
                prompts, answers = build_prompts(tok, n, a.prompt_tokens, seed=10_000 * rep + n)
                sp = SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True)
                try:
                    outs, dt, ej, mw = meter.measure(lambda: llm.generate(prompts, sp, use_tqdm=False))
                except Exception as e:
                    append_rows([dict(base, phase=phase, n_requests=n, rep=rep, status="RUN_FAILED",
                                      error=f"{type(e).__name__}: {e}"[:300])])
                    continue
                gen = sum(len(o.outputs[0].token_ids) for o in outs)
                ptok = sum(len(o.prompt_token_ids) for o in outs)
                correct = sum(x in o.outputs[0].text for x, o in zip(answers, outs)) if phase == "full" else ""
                row = dict(base, phase=phase, n_requests=n, rep=rep, status="OK", seconds=round(dt, 3),
                           prompt_tokens=ptok, output_tokens=gen, energy_j=round(ej, 2), idle_w=round(idle, 2),
                           energy_net_j=round(ej - idle * dt, 2), mean_w=round(mw, 1),
                           tok_per_s=round(gen / dt, 1), correct=correct,
                           accuracy=round(100 * correct / n, 1) if phase == "full" else "")
                append_rows([row])
                print(f"{engine} rep{rep} N={n:>3} {phase:7s} {dt:7.2f}s {ej:8.1f}J {gen:6d} tok", flush=True)
                time.sleep(2)  # let power settle


def capacity_from_log(log):
    cap = re.findall(r"KV cache size:\s*([\d,]+)\s*tokens", log)
    conc = re.findall(r"Maximum concurrency for [\d,]+ tokens per request:\s*([\d.]+)x", log)
    return (cap[-1].replace(",", "") if cap else ""), (conc[-1] if conc else "")


def orchestrate(a):
    os.makedirs(OUT_DIR, exist_ok=True)
    plan = [(kv, a.mem_util) for kv in a.kv_dtypes]
    done_ok = set()
    i = 0
    while i < len(plan):
        kv, mu = plan[i]
        i += 1
        print(f"\n===== engine kv_cache_dtype={kv} gpu_memory_utilization={mu} =====", flush=True)
        cmd = [sys.executable, __file__, "--child", "--kv-dtype", kv, "--mem-util", str(mu),
               "--reps", str(a.reps), "--ns", *map(str, a.ns), "--max-len", str(a.max_len),
               "--prompt-tokens", str(a.prompt_tokens), "--out-tokens", str(a.out_tokens),
               "--out-dir", OUT_DIR]
        if a.eager:
            cmd.append("--eager")
        log_path = os.path.join(OUT_DIR, f"engine_{kv}_{mu}.log")
        # Stream the child's output line by line into its log, so nothing is lost if the
        # session stops part-way, and record the KV capacity as soon as vLLM reports it.
        cap = conc = ""
        with open(log_path, "w") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                lf.write(line); lf.flush()
                if line.startswith(("PROBE", "idle", kv + "@")) or "KV cache size" in line or "Maximum concurrency" in line:
                    print(line.rstrip()[-300:], flush=True)
                c2, k2 = capacity_from_log(line)
                if (c2 or k2) and not (cap and conc):
                    cap, conc = cap or c2, conc or k2
                    if cap and conc:
                        with open(os.path.join(OUT_DIR, "capacity.csv"), "a") as f:
                            f.write(f"{kv},{mu},{cap},{conc}\n")
            proc.wait()
        print(f"KV capacity: {cap} tokens, max concurrency {conc}x, exit code {proc.returncode}", flush=True)
        ok = os.path.exists(RESULTS) and any(
            row["engine"] == f"{kv}@{mu}" and row["phase"] == "full" and row["status"] == "OK"
            for row in csv.DictReader(open(RESULTS)))
        if ok:
            done_ok.add(kv)
        # Fallback 1: the 16-bit engine failed at the first budget -> retry everything at a larger
        # budget with CUDA graphs off (the most common start-up failures on a T4).
        if kv == "auto" and not ok and not done_ok and not getattr(a, "_retried", False):
            a._retried, a.eager = True, True
            mu2 = round(min(0.9, mu + 0.2), 2)
            print(f"16-bit engine failed: retrying at gpu_memory_utilization={mu2} with --eager", flush=True)
            plan[i:] = [("auto", mu2), ("fp8", mu2)]
            a.mem_util = mu2
            continue
        # Fallback 2: no fp8 run -> sweep the 16-bit cache at a second, larger budget instead.
        if kv == "fp8" and not ok and not getattr(a, "_fb2", False):
            a._fb2 = True
            print("fp8 unavailable: sweeping the 16-bit cache at a second memory budget instead", flush=True)
            plan.append(("auto", round(min(0.9, a.mem_util * 2), 2)))
    summarise()


# ---------------------------------------------------------------- summary
def summarise():
    import pandas as pd
    df = pd.read_csv(RESULTS)
    ok = df[(df.status == "OK") & df.phase.isin(["prefill", "full"])].copy()
    if not ok.empty:
        ok["n_requests"] = ok["n_requests"].astype(int)
    if ok.empty:
        print("No successful sweep rows. See results/results.csv and the engine logs.")
        return
    g = ok.groupby(["engine", "n_requests", "phase"])
    agg = g.agg(seconds=("seconds", "mean"), energy_j=("energy_j", "mean"), energy_sd=("energy_j", "std"),
                energy_net_j=("energy_net_j", "mean"), out_tok=("output_tokens", "mean"),
                tok_per_s=("tok_per_s", "mean"), correct=("correct", "mean"), reps=("rep", "count")).reset_index()
    full = agg[agg.phase == "full"].set_index(["engine", "n_requests"])
    pre = agg[agg.phase == "prefill"].set_index(["engine", "n_requests"])
    s = pd.DataFrame({
        "seconds": full.seconds, "tok_per_s": full.tok_per_s,
        "J_total": full.energy_j, "J_total_sd": full.energy_sd,
        "J_per_request": full.energy_j / full.index.get_level_values("n_requests"),
        "J_per_output_token": full.energy_j / full.out_tok,
        "J_prefill": pre.energy_j, "J_decode": full.energy_j - pre.energy_j,
        "J_decode_per_token": (full.energy_j - pre.energy_j) / full.out_tok,
        "accuracy_pct": 100 * full.correct / full.index.get_level_values("n_requests"),
        "J_per_correct": full.energy_j / full.correct.where(full.correct > 0),
        "reps": full.reps}).round(3)
    s.to_csv(os.path.join(OUT_DIR, "summary.csv"))
    print("\n===== SUMMARY (means over repeats) =====")
    print(s.to_string())

    # FP8 against 16-bit at the same budget, cell by cell.
    eng = s.index.get_level_values("engine").unique()
    a16 = [e for e in eng if e.startswith("auto@")]
    f8 = [e for e in eng if e.startswith("fp8@")]
    if a16 and f8:
        base, cmp_ = s.loc[a16[0]], s.loc[f8[0]]
        d = pd.DataFrame({
            "throughput_change_pct": 100 * (cmp_.tok_per_s / base.tok_per_s - 1),
            "J_per_token_change_pct": 100 * (cmp_.J_per_output_token / base.J_per_output_token - 1),
            "J_decode_per_token_change_pct": 100 * (cmp_.J_decode_per_token / base.J_decode_per_token - 1),
            "accuracy_16bit": base.accuracy_pct, "accuracy_fp8": cmp_.accuracy_pct}).round(1)
        d.to_csv(os.path.join(OUT_DIR, "fp8_vs_16bit.csv"))
        print("\n===== FP8 vs 16-bit KV cache (negative J change = FP8 saves energy) =====")
        print(d.to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for e in eng:
            t = s.loc[e]
            axes[0].plot(t.index, t.J_per_output_token, marker="o", label=e)
            axes[1].plot(t.index, t.tok_per_s, marker="o", label=e)
            axes[2].plot(t.index, t.J_decode_per_token, marker="o", label=e)
        for ax, title in zip(axes, ["Energy per output token (J)", "Throughput (tokens/s)",
                                    "Decode energy per token (J)"]):
            ax.set_xscale("log", base=2); ax.set_xlabel("requests at once"); ax.set_title(title); ax.grid(alpha=.3)
        axes[0].legend()
        fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "energy_vs_concurrency.png"), dpi=150)
        print("Wrote results/energy_vs_concurrency.png")
    except Exception as e:
        print("plot skipped:", e)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--summarise", action="store_true")
    p.add_argument("--kv-dtype", default="auto")
    p.add_argument("--kv-dtypes", nargs="+", default=["auto", "fp8"], help="engines to run, in order")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--mem-util", type=float, default=0.45,
                   help="share of GPU memory vLLM may use; kept low so the KV pool, not the GPU, is the limit")
    p.add_argument("--ns", type=int, nargs="+", default=[1, 4, 16, 32, 64, 128])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--prompt-tokens", type=int, default=3300)
    p.add_argument("--out-tokens", type=int, default=128)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--eager", action="store_true", help="disable CUDA graphs (slower, more robust)")
    a = p.parse_args()
    set_out_dir(a.out_dir)
    if a.summarise:
        summarise()
    elif a.child:
        run_engine(a)
    else:
        orchestrate(a)


if __name__ == "__main__":
    main()
