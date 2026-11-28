# Dequantise or compute on codes?

When a quantised KV cache saves memory but not energy, is the **dequantisation step** the reason? This experiment compares attention that rebuilds the cache in 16 bits before every decode step with attention computed directly on the quantised codes, the core idea of HACK (Zhang et al., 2025). Costs are measured on the GPU (latency and energy), not estimated from FLOPs.

> **Status:** code ready, not yet run. Results will go [below](#results).

## Why

In [`evict_vs_quantize`](../evict_vs_quantize), a KIVI-style 4-bit cache kept accuracy (93.6 against 94.1) but used 4-7% *more* energy per answer than the full 16-bit cache, one request at a time. At every decode step that cache is rebuilt in 16 bits (code × scale + offset) before attention, so some of the memory saved is spent again as extra reads and writes.

HACK ([arXiv:2502.03589](https://arxiv.org/abs/2502.03589); code at [pcl-projects/HACK](https://github.com/pcl-projects/HACK)) removes that step by computing on the quantised data and applying the scales and offsets to the small side of each product. This experiment asks whether that alone recovers the lost energy on a T4.

## What this is and is not

This is **not a reproduction of HACK**. HACK targets disaggregated serving (prefill and decode on different GPUs), quantises the query too, and runs custom FlashAttention-2 kernels inside vLLM. FlashAttention-2 does not run on a T4.

Here, both quantised methods use plain PyTorch. The codes are cast to 16 bits inside the matmul, because PyTorch has no low-bit attention kernel for a T4. What the `codes` method removes is the multiply-add that rebuilds K and V. A second run with `--compile` lets `torch.compile` fuse the small operations each method launches.

## Design

**Shapes:** the attention of `Qwen/Qwen2.5-1.5B-Instruct`: 28 layers, 12 query heads, 2 KV heads, head size 128 (6 query heads share each KV head). One measured step is one generated token through all 28 layers.

**KV layout:** the KIVI-style layout from `evict_vs_quantize`: keys per channel over groups of 64 tokens, values per token over groups of 64 channels, asymmetric round-to-nearest, fp16 scales and offsets. Codes are stored as uint8, not bit-packed.

**Methods:**

| Method | What happens at each decode step |
|---|---|
| `fp16` | Attention on a 16-bit cache (baseline) |
| `dequant` | Rebuild K and V in fp16 from the codes, then attend (what KIVI-style caches in transformers do) |
| `codes` | Attend on the codes: key scales multiply the query, value scales multiply the attention weights, and offsets add one term per group. K and V are never rebuilt. |

The two quantised methods give the same output: on the same codes they agree to within about 1e-15 in float64 (checked in `accuracy.csv` on every run), so any difference between them is cost, not accuracy.

**Grid:** context of 1,024, 4,096 or 16,384 tokens; batch of 1, 4 or 16 requests; 4 or 2 bits. 45 cells, 3 repeats each, in interleaved order, at least 3 seconds per measurement.

**KV values:** real keys and values from Qwen2.5-1.5B-Instruct on a 4,096-token prompt, tiled to longer contexts. Timing does not depend on the values. If the model cannot be loaded, synthetic keys with outlier channels are used, and `kv_source` records which.

**Measured:** latency per decode step, GPU energy from NVML's cumulative counter (raw, and minus idle power), energy per generated token, and attention-output error against full precision.

## Run on Kaggle

1. New notebook, then Settings: Accelerator **GPU T4 x2**, Internet **On**.
2. Run, or open [`dequant_vs_codes_kaggle.ipynb`](dequant_vs_codes_kaggle.ipynb):

```python
!git clone https://github.com/seshjuansauce/kv-cache-compression-bench.git
%cd kv-cache-compression-bench
!pip install -q -r requirements.txt
%cd experiments/dequant_vs_codes

# smoke test (about 1 minute)
!CUDA_VISIBLE_DEVICES=0 python dequant_vs_codes.py --smoke

# full run (about 15-20 minutes on a T4)
!CUDA_VISIBLE_DEVICES=0 python dequant_vs_codes.py

# optional: the same grid with torch.compile (longer, it compiles each shape once)
!CUDA_VISIBLE_DEVICES=0 python dequant_vs_codes.py --compile --out-dir results_compiled
```

Use **Save Version > Save & Run All (Commit)** so it runs in the background, then download `results/` from the version's Output tab.

## Outputs

| File | Contents |
|---|---|
| `results.csv` | One row per measurement: method, bits, context, batch, repeat, latency, energy (raw and net) per step and per token, mean power, KV size |
| `summary.csv` | Medians per cell, plus latency and energy relative to `fp16` at the same context and batch |
| `codes_vs_dequant.csv` | The headline comparison: energy and latency saved by computing on codes instead of dequantising |
| `accuracy.csv` | Attention-output error against full precision, and the codes-vs-dequant agreement |
| `energy_vs_fp16.png` | Energy per token relative to `fp16`, one panel per batch size |

## Results

Not run yet.

## Limitations

- Attention only. The rest of the model (MLP, projections, sampling) is not included, so savings here are an upper bound on what a whole decode step would see.
- PyTorch operations, not fused low-bit kernels. A real HACK-style kernel would also read fewer bytes per code; here codes are uint8 and cast to fp16 before each matmul.
- One GPU (T4), one model's shapes. No disaggregation and no network transfer, which is where HACK reports most of its gains.
- Queries for the accuracy check are cached keys plus noise, not real model queries. Task accuracy of the KIVI-style cache was measured in `evict_vs_quantize`.

## References

- Zhang, Shen, Vargaftik, Ben Basat, Mitzenmacher and Yu, [HACK: Homomorphic Acceleration via Compression of the Key-Value Cache for Disaggregated LLM Inference](https://arxiv.org/abs/2502.03589), 2025
- Liu et al., [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750), ICML 2024
