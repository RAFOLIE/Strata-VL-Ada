# Theoretical Ceilings: RTX 4090 + Qwen4-35B-A3B UD-Q8_K_XL (Strata q4_lite)

## 1. Measured Hardware (2026-12-11, `hw_bench.cu`, `sm_89`)
- **GPU:** NVIDIA GeForce RTX 4090 (ROG Strix, AD102-301, 128 SMs, 72.0 MiB L2, 23.99 GiB VRAM, 450W TDP)
- **Measured D2D Copy Bandwidth (512 MiB):** **898.5 GB/s** median (range 698.6–903.9 GB/s; ~89% of 1008 GB/s spec)
- **Measured Pinned H2D PCIe Gen4 x16 Bandwidth (256 MiB):** **26.26 GB/s** median (range 24.88–26.31 GB/s)
- **Measured FP16 (FP32 accum) GEMM:** **171.0 TFLOPS** (4096³), **178.0 TFLOPS** (8192³)
  - Practical FP16/BF16 Tensor Core ceiling (~50%): ~89 TFLOPS (FP32 accum); INT8 TC ~178 TOPS practical
- **Host CPU & RAM:** AMD Ryzen 9 5950X (16C/32T Zen 3, AVX2/FMA/BMI2), 63.9 GiB DDR4 RAM

## 2. Exact Model Geometry & Tensor Bytes (`Qwen4-35B-A3B UD-Q8_K_XL`)
- **Geometry (`q4_lite`):** 40 layers = 30 Gated DeltaNet (GDN) + 10 Qwen Sparse Attention (QSA); `n_embd=2048`, `n_expert=256`, `top_k=8 + 1 shared`, `n_ff=512`, `hc=4 (lr=256)`, `vocab=248320`, `n_mtp_layers=1`.
- **VRAM Resident Dense Weights:**
  - Pack dense pool (non-native canonical tensors): 2,812 MiB
  - Native Q8_0 dense projections (496 matrices): 1,771 MiB
  - Q8_0 hyper-connection projections (`STRATA_HC_Q8=1`): ~348 MiB
  - Native Q8_0 LM head: 540.3 MB (515 MiB)
  - MTP draft layer (Q8_0/Q8_0): 928 MiB (816 MiB experts + 66 MiB dense)
- **Routed Experts (`native_experts.txt`):**
  - **40/40 layers are `Q8_0` gate/up + `Q8_0` down** (`gu_type=8, d_type=8`)
  - 1 expert blob = `3,342,336 B` (`3.1875 MiB`), 256 experts/layer × 40 layers = 10,240 experts = **`34.225 GB` (`31.88 GiB`)** total
  - Active experts per 1 token: `8 × 40 = 320` experts = **`1.0695 GB` / token**
  - Baseline VRAM expert cache: **4,396 / 10,240 slots (`42.9%`, `13.68 GiB`)** → ~90–92% warm hit rate, **~8–10% miss rate**

## 3. Decode Ceilings (Memory-Bandwidth Bound)
### Per single token (no speculation, 100% VRAM hit idealized):
- Dense read/token (30 GDN + 10 QSA + HC + shared + router + PLE dense): ~`2.15 GB` (approx active subset of 4.6 GiB loaded dense weights; verified by `--gpu-only-full`)
- Active routed experts (`320 × 3.342 MB`): **`1.070 GB`**
- LM head (Q8_0): **`0.540 GB`**
- KV read (10 QSA layers, int8, sparse top-2048 tokens) + GDN recurrent state R/W: ~`0.05 GB`
- **Ideal 100%-VRAM 1-token floor:** `~3.81 GB / 898.5 GB/s ≈ 4.24 ms` (**~235 tok/s** pure single-token VRAM ceiling)

### With MTP Speculative Decoding (`--spec 3`, window T=4, acceptance ~2.8–3.3 tok/window):
- Verify window reads dense (~2.15 GB) + LM head (~0.54 GB) **once** for T tokens, plus union of routed experts (~`1 - (1 - 8/256)^4 ≈ 11.9%` → ~30.5 unique experts/layer × 40 = ~1,220 experts → ~`4.08 GB` total, of which ~91% hit VRAM = `3.71 GB` VRAM + **~110 misses = `368 MB` on CPU/PCIe**!)
- **VRAM-only verify floor (T=4, 100% hit):** `(2.15 + 0.54 + 4.08) GB / 898.5 GB/s ≈ 7.5 ms` + MTP draft (~1.5 ms) ≈ **`9.0 ms / window`** → at `a = 3.0` accepted tokens/window = **`~333 tok/s` theoretical VRAM ceiling**!
- **With ~9% expert misses (~110 misses × 3.34 MB = 368 MB):**
  - If streamed purely over PCIe 26.26 GB/s without overlap: `+14.0 ms/window` → `23 ms/window` (`~130 tok/s`)
  - If overlapped with GPU VRAM hits + hybrid 5950X CPU compute + MORE VRAM expert cache slots + faster Q8_0 kernels: target **`200–260+ tok/s`**!

## 4. Prefill Ceilings (4K & 16K Fresh Prompts)
- In a single 4K chunk (`--prefill 4096`), almost all 5,844 non-resident experts are touched (~`19.5 GB` of Q8_0 weights).
- **PCIe stream floor per chunk:** `19.5 GB / 26.26 GB/s = 742 ms`!
  - At chunk = **4,096 tokens**: PCIe stream ceiling = `4096 / 0.742 s ≈ 5,520 tok/s` (actual ~2,500 tok/s because compute + host staging + copy aren't 100% overlapped, and `4096` resets the stream every 4K tokens!)
  - At chunk = **8,192 tokens**: Same `19.5 GB` amortized over 8,192 tokens → PCIe stream ceiling doubles to **`11,040 tok/s`**!
  - Compute floor (`2 × 3.1B active params = 6.2 GFLOPs/tok`): at 89 TFLOPS practical FP16 TC → `~14,300 tok/s` (compute is NOT the primary wall at 4K; **PCIe/CPU expert miss streaming + Q8_0 prefill GEMM efficiency** are!)
