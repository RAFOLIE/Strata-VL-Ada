# Strata-VL-Ada — RTX 4090 (`sm_89`) Custom Engine for Qwen4-35B-A3B

> **Pure C++/CUDA Engine Repository** — Cleanly stripped of frontend (`app/`), CLI wrappers, and unrelated tooling. Built specifically to squeeze maximum decode & prefill throughput out of **NVIDIA RTX 4090 (Ada Lovelace, `sm_89`, 24 GiB GDDR6X)** running **Qwen4-35B-A3B `UD-Q8_K_XL`** (and other Qwen4 GGUF quants) on top of [Niko1221/Strata](https://github.com/Niko1221/Strata).

---

## Highlights & Measured Benchmarks

Hardware tested: **RTX 4090 (24 GiB, PCIe Gen4 x16, CUDA 13.4)** + **AMD Ryzen 9 5950X (64 GiB DDR4)**
Model & Config: **`Qwen4-35B-A3B UD-Q8_K_XL`** (`31.88 GiB` Q8_0 routed experts, `--max-context 1048576`, `--kv-resident 32768`, `--kv int8`, official 2026-12-07 MTP `e45bb9529f2e`, **zero manual env vars**).

### 1. Official Qwen4 Sampling Presets (Thinking & Non-Thinking)
Exact `qwen4_dialect.py` sampling defaults:
- **Official Non-Thinking**: `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`
- **Official Thinking (`high`)**: `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`

| Metric | Stock Strata `0.1.77` | **Strata-VL-Ada (`sm_89`)** | Speedup |
|---|---:|---:|---:|
| Cold Warmup Decode | 113.7 t/s | **176.8 t/s** | **+55.5%** |
| Official Non-Thinking (Med / Mean) | 153.15 / 155.45 t/s | **192.80 / 195.60 t/s** (peak **214.7**) | **+25.9% / +25.8%** |
| Official Thinking (Med / Mean) | 157.20 / 161.68 t/s | **196.85 / 196.98 t/s** (peak **228.3**) | **+25.2% / +21.8%** |
| Stability (Loops / Think Leaks) | 0 / 0 | **0 / 0 (4/4 complete answers)** | Verified |

### 2. Greedy Decode, Cold Prefill & Hardware Efficiency (Alternating A/B)

| Metric | Stock Strata `0.1.77` | **Strata-VL-Ada (`sm_89`)** | Improvement |
|---|---:|---:|---:|
| Greedy Decode Median (6 prompts) | 140.15 t/s | **190.30 t/s** (peak **222.0**) | **+35.8%** |
| Thinking Decode (512 tok) | 188.3 t/s | **228.7 t/s** (peak **232.8**) | **+21.5%** |
| 4K Fresh Uncached Prefill | 3,367.8 t/s | **3,707.5 t/s** | **+10.1%** |
| 16K Fresh Uncached Prefill | 4,683.0 t/s | **6,028.6 t/s** (peak **6,111.2**) | **+28.7%** |
| 58K Long-Context Prefill (Needle 2/2 PASS) | — | **7,648.7 t/s** (decode 126.8–147.9 t/s) | Across 32K KV boundary |
| Resident Expert Cache Slots | 4,161 slots (12.95 GiB) | **5,036 slots (15.68 GiB)** | **+875 slots (+21.0%)** |
| Expert Cache Hit Rate | 88.0% | **95.4% – 95.6%** | **2.6x fewer misses** |
| Fixed Verify Window Latency | 324 ms | **217 – 219 ms** | **1.48x faster** |
| Binary Size | 232.4 MB (multi-arch) | **46.0 MB (`sm_89-real`)** | **5x smaller** |

---

## Core Engine Optimizations (10 Files in `engine/`)

1. **2.62 GiB VRAM Leak Fix (`engine/src/core/native_dense.cpp`) — 100% Lossless**
   - Unsloth `UD-Q8_K_XL` stores 250+ dense projections in BF16 (GGUF type 30). `NativeDense::load` quantizes them to Q8_0, yet `served_names()` missed type 30 and kept 2.62 GiB of dead duplicate BF16 tensors resident in VRAM. Fixing this immediately frees **+845 expert cache slots**.
2. **Concurrent PCIe `fetch_cs_` Overlap & 16-Block Zero-Div Fetch Kernel (`verify.cpp`, `verify_kernels.cu`) — Lossless Math**
   - Replaces 384-block `fetch_blobs_kernel` (which stalled concurrent VRAM compute) with a 16-block zero-division kernel on a high-priority `fetch_cs_` stream overlapping `grouped(hits)` inside the captured CUDA Graph, crushing `wait_flag_ge` stalls by **17x** under `STRATA_ADAPT_FETCH=2`.
3. **Bitwise-Exact Custom RTX 4090 CUDA & Zen 3 AVX2 Kernels (`iq_kernels.cu`, `native_mmvq.cu`, `dot_avx2.cpp`) — 100% Bitwise Exact**
   - `sm89_gu_fused_q8_4r_kernel` & `sm89_down_lds_q8_4r_kernel`: 4 rows/warp single-pass Q8_0 expert kernels matching stock `S27<8>` bit-for-bit.
   - Unlocks `q8_v70_kernel` unrolled dense Q8_0 GEMV on `sm_89`.
   - Manual 4-row unroll + hoisted activation load in `dot_q8_0_q8_0_x4_avx2` for MSVC on Zen 3 CPUs.
4. **Lossless MTP Footprint Compression (`mtp.cpp`, `generate.cpp`, `data/draft_vocab.bin`) — 100% Lossless Main Output**
   - `STRATA_MTP_Q4=all` + 106,299-token EN+ZH+CJK+Code `draft_vocab.bin` (auto-discovered beside `strata.exe`) shrinks draft-head reads 4.6x (`540 MB -> 116.8 MiB`) and fixes `bind_bytes()` post-cache VRAM over-reservation (+104 MiB).
   - `STRATA_MTP_Q4_EXPERTS=q5` compresses MTP draft experts Q8_0 -> Q5_0 (+288 MiB VRAM) while preserving ~76% acceptance (vs Q4_0's acceptance drop).
5. **Baked RTX 4090 Out-of-the-Box Defaults (`nv_defaults.cpp`, `generate.cpp`)**
   - Enables `ADAPT_FETCH=2`, `--pcie-frac 0.50`, `GDN_TC=1`, `GDN_CONVL2=2`, `MTP_Q4=all`, `MTP_Q4_EXPERTS=q5`, `GRAPH_PRIO=1`, `FUSE_WAIT=2`, `SMALL_UNR=3` automatically on RTX 4090 (`sm_89`, 24 GiB) — all overridable via standard env vars (`STRATA_ADAPT_FETCH=0` for strict bit-exactness, `STRATA_SM89_PERF=0` to revert defaults).

> **Numerical Fidelity Note:** All target model weights, dense projections, `--kv int8`, custom CUDA/AVX2 kernels, and MTP draft optimizations (verified by the target model) are **100% lossless**. Only `STRATA_ADAPT_FETCH=2` (Strata's official partial-VRAM hybrid fetch mode) is non-bit-exact due to CPU vs GPU float rounding order across dynamic expert swaps; set `STRATA_ADAPT_FETCH=0` if you require strict deterministic bit-for-bit replay.

---

## Quick Start (Windows + Strata Desktop)

### Option 1: Prebuilt Release (Fastest)
1. Download `Strata-VL-Ada-RTX4090-sm89-CUDA13.4.zip` from [Releases](https://github.com/RAFOLIE/Strata-VL-Ada/releases) and extract it.
2. Run the non-destructive installer in PowerShell:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\install_4090.ps1
   ```
   This installs into `%LOCALAPPDATA%\Strata\custom\q4_lite-4090\` (leaving official signed Strata components untouched, avoiding Ed25519/SHA-256 mismatch errors and skipping 770 MB startup re-hashing) and backs up your config automatically.
3. In Strata Desktop, click **Unload** (if already loaded) and reload Qwen4-35B-A3B.

### Option 2: Build from Source (MSVC 2022 + Ninja + CUDA 13.x)
```bat
scripts\build_4090.bat all
powershell -ExecutionPolicy Bypass -File scripts\install_4090.ps1
```

### One-Click Rollback
```powershell
powershell -ExecutionPolicy Bypass -File scripts\rollback_4090.ps1
```

---

## Repository Structure
- `engine/` — Standalone C++/CUDA engine source (`q4_lite` geometry)
- `data/draft_vocab.bin` — 106,299-token EN + Chinese + CJK + Code MTP draft vocabulary
- `scripts/` — `build_4090.bat`, `install_4090.ps1`, `rollback_4090.ps1`, and benchmark/verification scripts
- `docs/` — Roofline analysis ([THEORY.md](docs/THEORY.md)) & full 25-experiment empirical ledger ([decision.tsv](docs/decision.tsv))

## License
Based on [Niko1221/Strata](https://github.com/Niko1221/Strata). See [LICENSE](LICENSE) and [notices/](notices/) for license and third-party attribution details.
