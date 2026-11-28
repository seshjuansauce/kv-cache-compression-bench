"""Dequantise the KV cache, or compute attention on its codes?

The evict_vs_quantize run found that a 4-bit KIVI-style cache kept accuracy (93.6 against
94.1) but used 4-7% *more* energy per answer than the full 16-bit cache, one request at a
time. One explanation is dequantisation: before attention, every decode step rebuilds the
whole cache in 16 bits (code x scale + offset), so the memory saved is spent again as extra
reads and writes.

HACK (Zhang, Shen, Vargaftik, Ben Basat, Mitzenmacher and Yu, 2025, arXiv:2502.03589)
removes that step: it computes attention directly on the quantised data and applies the
scales and offsets to the small side of each product. This experiment tests that core idea
on a T4, at the decode step, with the same KIVI-style layout as evict_vs_quantize.

It is NOT a reproduction of HACK. HACK targets disaggregated serving (prefill and decode on
different GPUs), quantises the query too, and uses custom FlashAttention-2 kernels inside
vLLM; FlashAttention-2 does not run on a T4. Here the codes are cast to 16 bits inside the
matmul (PyTorch has no low-bit attention kernel for a T4); what the "codes" method removes
is the multiply-add that rebuilds K and V.

Design
  Shapes      Qwen2.5-1.5B-Instruct attention: 28 layers, 12 query heads, 2 KV heads, head
              size 128 (grouped-query attention, 6 query heads per KV head)
  KV layout   KIVI-style, as in evict_vs_quantize: keys per channel over groups of 64
              tokens, values per token over groups of 64 channels, asymmetric round-to-
              nearest, codes stored as uint8 (not bit-packed), fp16 scales and offsets
  Methods     fp16     attention on a 16-bit cache (baseline)
              dequant  rebuild K and V in fp16 from codes, then attend (what KIVI-style
                       caches do in transformers)
              codes    attend on the codes; key scales multiply the query, key offsets add
                       a per-group term; value scales multiply the attention weights, value
                       offsets add a per-group term (HACK's idea, without its kernels)
  Grid        context T in {1024, 4096, 16384}, batch B in {1, 4, 16}, bits in {4, 2}
  Measured    per decode step through all 28 layers: latency, GPU energy (NVML cumulative
              counter, raw and minus idle power), energy per generated token (step / B);
              attention-output error against fp16, and codes-vs-dequant agreement
  Repeats     3 per cell, in interleaved order; each measurement runs for >= 3 seconds

KV values: by default real keys and values from Qwen2.5-1.5B-Instruct on a 4,096-token
prompt (tiled to longer contexts; timing does not depend on the values). If the model
cannot be loaded, synthetic keys with outlier channels are used and this is recorded.

Usage:
    CUDA_VISIBLE_DEVICES=0 python dequant_vs_codes.py              # check + sweep + summary
    python dequant_vs_codes.py --summarise                          # summary only
    CUDA_VISIBLE_DEVICES=0 python dequant_vs_codes.py --smoke       # ~1 minute check
"""
import argparse
import csv
import math
import os
import random
import threading
import time

import torch

N_LAYERS, HQ, HKV, D, GROUP = 28, 12, 2, 128, 64
R = HQ // HKV  # query heads per KV head
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = "results"
FIELDS = ["method", "bits", "context", "batch", "rep", "iters", "seconds", "ms_per_step",
          "energy_j_per_step", "net_j_per_step", "j_per_token", "net_j_per_token", "mean_w",
          "kv_mb", "layers_resident", "kv_source", "compiled"]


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
        torch.cuda.synchronize()
        e0, t0 = self.counter_j(), time.time()
        time.sleep(seconds)
        return (self.counter_j() - e0) / (time.time() - t0)

    def measure(self, fn, iters):
        samples, stop = [], threading.Event()

        def sample():
            while not stop.is_set():
                samples.append(self.power_w())
                time.sleep(0.05)

        th = threading.Thread(target=sample, daemon=True)
        torch.cuda.synchronize()
        th.start()
        e0, t0 = self.counter_j(), time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        secs, joules = time.perf_counter() - t0, self.counter_j() - e0
        stop.set()
        th.join()
        return secs, joules, (sum(samples) / len(samples) if samples else float("nan"))


# ---------------------------------------------------------------- KIVI-style quantisation
def quantize_keys(K, bits, G=GROUP):
    """Keys (B, H, T, D), per channel over groups of G tokens.
    Returns codes (B, H, T/G, G, D) uint8, scale and offset (B, H, T/G, 1, D)."""
    B, H, T, Dh = K.shape
    g = K.float().reshape(B, H, T // G, G, Dh)
    lo = g.amin(3, keepdim=True)
    scale = (g.amax(3, keepdim=True) - lo).clamp(min=1e-8) / (2 ** bits - 1)
    c = ((g - lo) / scale).round_().clamp_(0, 2 ** bits - 1).to(torch.uint8)
    return c, scale.to(K.dtype), lo.to(K.dtype)


def quantize_values(V, bits, G=GROUP):
    """Values (B, H, T, D), per token over groups of G channels.
    Returns codes (B, H, T, D/G, G) uint8, scale and offset (B, H, T, D/G, 1)."""
    B, H, T, Dh = V.shape
    g = V.float().reshape(B, H, T, Dh // G, G)
    lo = g.amin(4, keepdim=True)
    scale = (g.amax(4, keepdim=True) - lo).clamp(min=1e-8) / (2 ** bits - 1)
    c = ((g - lo) / scale).round_().clamp_(0, 2 ** bits - 1).to(torch.uint8)
    return c, scale.to(V.dtype), lo.to(V.dtype)


# ---------------------------------------------------------------- attention, one decode step
# q: (B, HKV, R, D) for the new token; returns (B, HKV, R, D).
def attn_fp16(q, K, V):
    s = torch.einsum("bhrd,bhtd->bhrt", q, K) / math.sqrt(q.shape[-1])
    p = torch.softmax(s.float(), dim=-1).to(q.dtype)
    return torch.einsum("bhrt,bhtd->bhrd", p, V)


def dequant_keys(kc, ks, kl):
    B, H, NG, G, Dh = kc.shape
    return (kc.to(ks.dtype) * ks + kl).reshape(B, H, NG * G, Dh)


def dequant_values(vc, vs, vl):
    B, H, T, NV, G = vc.shape
    return (vc.to(vs.dtype) * vs + vl).reshape(B, H, T, NV * G)


def attn_dequant(q, kc, ks, kl, vc, vs, vl):
    return attn_fp16(q, dequant_keys(kc, ks, kl), dequant_values(vc, vs, vl))


def attn_codes(q, kc, ks, kl, vc, vs, vl):
    """Attention on the codes. With K[t,d] = s[g,d] c[t,d] + z[g,d] for token group g:
        q.K[t] = (q * s[g]).c[t] + q.z[g]
    and with V[t,d] = s[t,j] c[t,d] + z[t,j] for channel group j:
        sum_t p[t] V[t,d] = sum_t (p[t] s[t,j]) c[t,d] + sum_t p[t] z[t,j]
    so scales and offsets are applied to the query and the attention weights, and K and V
    are never rebuilt."""
    B, H, NG, G, Dh = kc.shape
    T = NG * G
    dt = ks.dtype
    # scores: one scaled query per token group, matmul on the key codes
    qs = q[:, :, None] * ks                                        # (B,H,NG,R,D)
    s = torch.einsum("bhnrd,bhngd->bhrng", qs, kc.to(dt))          # (B,H,R,NG,G)
    s = s + torch.einsum("bhrd,bhnd->bhrn", q, kl[:, :, :, 0])[..., None]
    s = s.reshape(B, H, -1, T) / math.sqrt(Dh)
    p = torch.softmax(s.float(), dim=-1).to(dt)                   # (B,H,R,T)
    # output: attention weights times value scales, one matmul per channel group on the
    # value codes (strided views, so the codes are not copied into a new layout)
    NV, Gv = vc.shape[3], vc.shape[4]
    ps = p[..., None] * vs[:, :, None, :, :, 0]                   # (B,H,R,T,NV)
    vcf = vc.to(dt).reshape(B, H, T, NV * Gv)
    o = torch.cat([torch.matmul(ps[..., j], vcf[..., j * Gv:(j + 1) * Gv]) for j in range(NV)], -1)
    off = torch.einsum("bhrt,bhtn->bhrn", p, vl[:, :, :, :, 0])   # (B,H,R,NV)
    return o + off.repeat_interleave(Gv, dim=-1)


# ---------------------------------------------------------------- KV source
def synthetic_kv(T, seed=0):
    """Keys with a few large outlier channels (as Qwen2.5's key bias produces), values ~ N(0,1)."""
    g = torch.Generator().manual_seed(seed)
    K = torch.randn(1, HKV, T, D, generator=g)
    out = torch.randperm(D, generator=g)[:6]
    K[..., out] = K[..., out] * 15 + 20
    V = torch.randn(1, HKV, T, D, generator=g)
    return K, V


def qwen_kv(model_name, T=4096):
    """Real keys and values (after RoPE, as cached) from every layer of the model on a
    T-token prompt. Returns lists of (1, HKV, T, D) float32 tensors, one per layer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32,
                                                 attn_implementation="eager").to("cuda").eval()
    filler = ("The grass is green. The sky is blue. The sun is yellow. Here we go. "
              "There and back again. ") * 600
    ids = tok(filler, return_tensors="pt").input_ids[:, :T].to("cuda")
    with torch.no_grad():
        out = model(ids, use_cache=True)
    pkv = out.past_key_values
    Ks, Vs = [], []
    for i in range(N_LAYERS):
        if hasattr(pkv, "layers"):
            k, v = pkv.layers[i].keys, pkv.layers[i].values
        elif hasattr(pkv, "key_cache"):
            k, v = pkv.key_cache[i], pkv.value_cache[i]
        else:
            k, v = pkv[i]
        Ks.append(k.float().cpu())
        Vs.append(v.float().cpu())
    del model, out, pkv
    torch.cuda.empty_cache()
    return Ks, Vs


def get_kv(args):
    """One (K, V) pair of shape (1, HKV, 4096, D) float32 per layer, plus the source name."""
    if args.kv_source == "qwen":
        try:
            Ks, Vs = qwen_kv(args.model)
            print(f"[kv] real keys and values from {args.model}, 4,096 tokens")
            return Ks, Vs, "qwen"
        except Exception as e:
            print(f"[kv] could not capture real KV ({e!r}); using synthetic")
    pairs = [synthetic_kv(4096, seed=i) for i in range(N_LAYERS)]
    return [p[0] for p in pairs], [p[1] for p in pairs], "synthetic"


def tile(x, T, B, device=None):
    """(1, H, 4096, D) float32 -> (B, H, T, D) float16 on the GPU, repeating along tokens."""
    x = x.to(device or DEVICE, torch.float16)
    reps = math.ceil(T / x.shape[2])
    return x.repeat(1, 1, reps, 1)[:, :, :T].expand(B, -1, -1, -1).contiguous()


# ---------------------------------------------------------------- accuracy
def check_accuracy(Ks, Vs, args, kv_source):
    """Attention-output error against full precision, and codes-vs-dequant agreement, on every layer.
    Queries are cached keys from random positions plus noise, so attention is peaked as in
    a real model. Computed in fp32 to separate quantisation error from fp16 rounding."""
    rows = []
    gen = torch.Generator().manual_seed(1)
    for bits in args.bits:
        rel_dq, rel_cd, agree = [], [], []
        for K, V in zip(Ks, Vs):
            K, V = K.to(DEVICE), V.to(DEVICE)
            idx = torch.randint(0, K.shape[2], (R,), generator=gen)
            q = (K[:, :, idx] + 0.1 * torch.randn(1, HKV, R, D, generator=gen).to(DEVICE))
            ref = attn_fp16(q, K, V)
            kq, vq = quantize_keys(K, bits), quantize_values(V, bits)
            o_dq = attn_dequant(q, *kq, *vq)
            o_cd = attn_codes(q, *kq, *vq)
            n = ref.norm()
            rel_dq.append(((o_dq - ref).norm() / n).item())
            rel_cd.append(((o_cd - ref).norm() / n).item())
            agree.append(((o_cd - o_dq).norm() / o_dq.norm()).item())
        rows.append(dict(bits=bits, kv_source=kv_source,
                         rel_err_dequant_vs_full=sum(rel_dq) / len(rel_dq),
                         rel_err_codes_vs_full=sum(rel_cd) / len(rel_cd),
                         codes_vs_dequant=max(agree)))
        print(f"[accuracy] {bits}-bit: output error vs full precision, dequant {rows[-1]['rel_err_dequant_vs_full']:.4f}, "
              f"codes {rows[-1]['rel_err_codes_vs_full']:.4f}; codes vs dequant differ by at most "
              f"{rows[-1]['codes_vs_dequant']:.2e}")
    path = os.path.join(OUT_DIR, "accuracy.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


# ---------------------------------------------------------------- sweep
def kv_mb(method, bits, T, B):
    """KV-cache size for all 28 layers: 16-bit, or n-bit codes plus fp16 scale and offset per
    group of 64 (0.5 bit per value). Codes are stored as uint8 here; this is the packed size."""
    values = 2 * N_LAYERS * B * HKV * T * D
    bpv = 16 if method == "fp16" else bits + 0.5
    return values * bpv / 8 / 2 ** 20


def build_cell(method, bits, T, B, Ks, Vs, budget_bytes):
    """Distinct per-layer caches up to the memory budget; layers beyond it reuse them in turn
    (each layer's cache is far larger than the T4's 4 MB L2, so reuse gives no cache benefit
    except at the smallest sizes)."""
    per_layer = 2 * B * HKV * T * D * (2 if method == "fp16" else 1)
    L = int(max(1, min(N_LAYERS, budget_bytes // per_layer)))
    layers = []
    for i in range(L):
        K, V = tile(Ks[i], T, B), tile(Vs[i], T, B)
        if method == "fp16":
            layers.append((K, V))
        else:
            layers.append((*quantize_keys(K, bits), *quantize_values(V, bits)))
            del K, V
    g = torch.Generator(device=DEVICE).manual_seed(0)
    qs = [torch.randn(B, HKV, R, D, generator=g, device=DEVICE, dtype=torch.float16)
          for _ in range(N_LAYERS)]
    return layers, qs, L


_COMPILED = {}


def make_step(method, layers, qs, compiled):
    fn = {"fp16": attn_fp16, "dequant": attn_dequant, "codes": attn_codes}[method]
    if compiled:  # one compiled function per method, so each shape is compiled only once
        fn = _COMPILED.setdefault(method, torch.compile(fn, dynamic=False))
    L = len(layers)

    def step():  # one decode step through all 28 layers
        for i in range(N_LAYERS):
            fn(qs[i], *layers[i % L])
    return step


def sweep(args, Ks, Vs, kv_source):
    meter = Energy()
    print("[energy] measuring idle power for 10 s")
    idle = meter.idle_w(10)
    print(f"[energy] idle {idle:.1f} W")
    cells = []
    for T in args.contexts:
        for B in args.batches:
            cells.append(("fp16", 16, T, B))
            for bits in args.bits:
                for m in ("dequant", "codes"):
                    cells.append((m, bits, T, B))
    order = [(c, r) for r in range(args.reps) for c in cells]
    random.Random(0).shuffle(order)  # interleave so drift does not favour one method
    path = os.path.join(OUT_DIR, "results.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for k, ((m, bits, T, B), rep) in enumerate(order):
            torch.cuda.empty_cache()
            layers, qs, L = build_cell(m, bits, T, B, Ks, Vs, args.budget_gb * 2 ** 30)
            step = make_step(m, layers, qs, args.compile)
            for _ in range(3):  # warm-up (and compile)
                step()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            step()
            torch.cuda.synchronize()
            iters = max(5, int(args.seconds / max(time.perf_counter() - t0, 1e-4)))
            secs, joules, mean_w = meter.measure(step, iters)
            net = joules - idle * secs
            row = dict(method=m, bits=bits, context=T, batch=B, rep=rep, iters=iters,
                       seconds=round(secs, 3), ms_per_step=secs / iters * 1000,
                       energy_j_per_step=joules / iters, net_j_per_step=net / iters,
                       j_per_token=joules / iters / B, net_j_per_token=net / iters / B,
                       mean_w=mean_w, kv_mb=kv_mb(m, bits, T, B), layers_resident=L,
                       kv_source=kv_source, compiled=args.compile)
            w.writerow(row)
            f.flush()
            print(f"[{k + 1}/{len(order)}] {m:7s} {bits:2d}-bit T={T:5d} B={B:2d} rep {rep}: "
                  f"{row['ms_per_step']:.2f} ms/step, {row['j_per_token'] * 1000:.2f} mJ/token")
            del layers, qs, step


# ---------------------------------------------------------------- summary
def summarise(args):
    import pandas as pd
    df = pd.read_csv(os.path.join(OUT_DIR, "results.csv"))
    keys = ["method", "bits", "context", "batch"]
    s = df.groupby(keys).agg(ms_per_step=("ms_per_step", "median"),
                             mj_per_token=("j_per_token", lambda x: x.median() * 1000),
                             net_mj_per_token=("net_j_per_token", lambda x: x.median() * 1000),
                             kv_mb=("kv_mb", "first"), reps=("rep", "count")).reset_index()
    base = s[s.method == "fp16"].set_index(["context", "batch"])
    s["latency_vs_fp16"] = s.apply(lambda r: r.ms_per_step / base.loc[(r.context, r.batch), "ms_per_step"], axis=1)
    s["energy_vs_fp16"] = s.apply(lambda r: r.mj_per_token / base.loc[(r.context, r.batch), "mj_per_token"], axis=1)
    s.to_csv(os.path.join(OUT_DIR, "summary.csv"), index=False)

    q = s[s.method != "fp16"].pivot_table(index=["bits", "context", "batch"], columns="method",
                                         values=["ms_per_step", "mj_per_token"])
    pair = pd.DataFrame({
        "dequant_ms": q[("ms_per_step", "dequant")], "codes_ms": q[("ms_per_step", "codes")],
        "dequant_mJ_per_token": q[("mj_per_token", "dequant")],
        "codes_mJ_per_token": q[("mj_per_token", "codes")]})
    pair["codes_energy_saving_pct"] = (1 - pair.codes_mJ_per_token / pair.dequant_mJ_per_token) * 100
    pair["codes_latency_saving_pct"] = (1 - pair.codes_ms / pair.dequant_ms) * 100
    pair = pair.reset_index()
    pair.to_csv(os.path.join(OUT_DIR, "codes_vs_dequant.csv"), index=False)
    pd.set_option("display.width", 200)
    print(s.round(3).to_string(index=False))
    print()
    print(pair.round(2).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    batches = sorted(s.batch.unique())
    fig, axes = plt.subplots(1, len(batches), figsize=(4.5 * len(batches), 3.8), sharey=False)
    axes = [axes] if len(batches) == 1 else axes
    for ax, B in zip(axes, batches):
        sub = s[s.batch == B]
        for (m, bits), g in sub.groupby(["method", "bits"]):
            label = "fp16" if m == "fp16" else f"{m} {bits}-bit"
            style = "-" if m != "dequant" else "--"
            ax.plot(g.context, g.energy_vs_fp16, style, marker="o", label=label)
        ax.axhline(1.0, color="grey", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_title(f"batch {B}")
        ax.set_xlabel("context (tokens)")
        ax.set_ylabel("energy per token vs fp16")
    axes[-1].legend(fontsize=8)
    fig.suptitle("Decode-step attention energy: dequantise vs compute on codes (T4)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "energy_vs_fp16.png"), dpi=150)
    print(f"[summary] wrote summary.csv, codes_vs_dequant.csv and energy_vs_fp16.png to {OUT_DIR}/")


def main():
    global OUT_DIR
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--kv-source", default="qwen", choices=["qwen", "synthetic"])
    p.add_argument("--contexts", type=int, nargs="+", default=[1024, 4096, 16384])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--bits", type=int, nargs="+", default=[4, 2])
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--seconds", type=float, default=3.0, help="minimum time per measurement")
    p.add_argument("--budget-gb", type=float, default=4.0, help="GPU memory for resident layer caches")
    p.add_argument("--compile", action="store_true", help="torch.compile each attention function")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--smoke", action="store_true", help="tiny grid, synthetic KV, 1 rep")
    p.add_argument("--summarise", action="store_true")
    args = p.parse_args()
    OUT_DIR = args.out_dir
    os.makedirs(OUT_DIR, exist_ok=True)
    if args.summarise:
        return summarise(args)
    if args.smoke:
        args.kv_source, args.contexts, args.batches, args.reps, args.seconds = "synthetic", [1024], [1, 4], 1, 0.5
        if args.out_dir == "results":
            OUT_DIR = "smoke"
            os.makedirs(OUT_DIR, exist_ok=True)
    assert torch.cuda.is_available(), "needs an NVIDIA GPU (energy is read from NVML)"
    print(f"[gpu] {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    Ks, Vs, src = get_kv(args)
    check_accuracy(Ks, Vs, args, src)
    sweep(args, Ks, Vs, src)
    summarise(args)


if __name__ == "__main__":
    main()
