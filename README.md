# Strata-VL-Ada: RTX 4090 (`sm_89`) Custom Engine for Qwen4-35B-A3B

> **Pure C++/CUDA Engine Repository** (v2 / `0.1.78-rtx4090-ada-v2`, built on [Niko1221/Strata](https://github.com/Niko1221/Strata)). Frontend (`app/`), CLI wrappers, and unrelated tooling are stripped. Engineered for **NVIDIA RTX 4090 (Ada Lovelace, `sm_89`, 24 GiB GDDR6X, 128 SMs, 72 MiB L2)** + **AMD Ryzen 9 5950X (16C/32T Zen 3, 64 GiB DDR4)** running **Qwen4-35B-A3B `UD-Q8_K_XL`** with native support for **both DFlash2 and official MTP drafting**.

---

## Verified 2-Round Counter-Balanced A/B Benchmarks (v2 vs v1 vs Stock `0.1.77`)

**Test rig:** RTX 4090 (24 GiB, PCIe Gen4 x16, Windows 11 WDDM, CUDA 13.4) + AMD Ryzen 9 5950X (64 GiB DDR4).
**Model & setup:** `Qwen4-35B-A3B UD-Q8_K_XL` (`31.88 GiB` Q8_0 routed experts, `--max-context 1048576`, `--kv-resident 32768`, `--kv int8`, **zero manual env vars**).
**Protocol:** 2-round counter-balanced alternating order (`R1: stock -> v1 -> v2`, `R2: v2 -> v1 -> stock`) across both drafters (12 full suites, 0 errors). Official Qwen4 sampling presets from `qwen4_dialect.py`:
- **Official Non-Thinking:** `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`
- **Official Thinking (`high`):** `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`

### 1. DFlash2 (`qwen4-35b-a3b-dflash2.q4_0-selq4.pack`, 2-Round Averages)

| Metric | Stock `0.1.77` | Strata-VL-Ada v1 | **Strata-VL-Ada v2** | v2 vs Stock | v2 vs v1 |
|---|---:|---:|---:|---:|---:|
| Resident Expert Cache Slots | 4,304 (90.0% hit) | 5,136 (96.5% hit) | **5,455 (96.9% hit)** | **+1,151 (+26.7%)** | **+319** |
| Fixed Verify Window Warmup | 375.0 ms | 243.0 ms | **233.0 ms** | **-37.9%** | **-4.1%** |
| Official Non-Thinking (Med / Mean) | 154.65 / 155.35 t/s | 193.05 / 193.20 t/s | **236.05 / 230.27 t/s** (peak **251.3**) | **+52.6% / +48.2%** | **+22.3% / +19.2%** |
| Official Thinking (Med / Mean) | 190.15 / 187.33 t/s | 241.25 / 229.49 t/s | **250.60 / 243.58 t/s** (peak **268.0**) | **+31.8% / +30.0%** | **+3.9% / +6.1%** |
| Greedy 6x256 (Med / Mean) | 143.98 / 148.72 t/s | 199.03 / 202.62 t/s | **211.38 / 221.67 t/s** (peak **265.8**) | **+46.8% / +49.1%** | **+6.2% / +9.4%** |
| 4K Fresh Uncached Prefill | 3,375.7 t/s | 3,613.7 t/s | **3,795.7 t/s** | **+12.4%** | **+5.0%** |
| 16K Fresh Uncached Prefill | 5,474.7 t/s | 5,948.9 t/s | **6,276.6 t/s** | **+14.6%** | **+5.5%** |

### 2. Official 2026-12-07 MTP (`e45bb9529f2e`, 2-Round Averages)

| Metric | Stock `0.1.77` | Strata-VL-Ada v1 | **Strata-VL-Ada v2** | v2 vs Stock | v2 vs v1 |
|---|---:|---:|---:|---:|---:|
| Resident Expert Cache Slots | 4,204 (89.8% hit) | 5,083 (96.0% hit) | **5,308 (96.3% hit)** | **+1,104 (+26.3%)** | **+225** |
| Fixed Verify Window Warmup | 296.5 ms | 216.0 ms | **208.5 ms** | **-29.7%** | **-3.5%** |
| Official Non-Thinking (Med / Mean) | 156.23 / 156.63 t/s | 195.40 / 195.89 t/s | **199.33 / 200.70 t/s** (peak **211.9**) | **+27.6% / +28.1%** | **+2.0% / +2.5%** |
| Official Thinking (Med / Mean) | 169.25 / 169.75 t/s | 204.95 / 206.60 t/s | **216.15 / 220.19 t/s** (peak **239.7**) | **+27.7% / +29.7%** | **+5.5% / +6.6%** |
| Greedy 6x256 (Med / Mean) | 150.60 / 153.43 t/s | 191.30 / 193.39 t/s | **198.68 / 202.28 t/s** (peak **238.0**) | **+31.9% / +31.8%** | **+3.9% / +4.6%** |
| 4K Fresh Uncached Prefill | 3,332.4 t/s | 3,604.4 t/s | **3,759.3 t/s** | **+12.8%** | **+4.3%** |
| 16K Fresh Uncached Prefill | 5,379.5 t/s | 5,893.6 t/s | **6,142.1 t/s** | **+14.2%** | **+4.2%** |

### 3. 58K Long-Context Needle Verification (`58,168` Prompt Tokens, Across 32K Resident KV Boundary)

| Drafter | Prompt Depth 50% (Non-Thinking) | Prompt Depth 85% (Thinking) | Result |
|---|---|---|---|
| **DFlash2** | prefill **4,720.3 t/s**, decode **108.7 t/s** (`ADA-4090-BLUE-FALCON-7391`) | prefill **4,497.9 t/s**, decode **153.0 t/s** (`ZEN3-5950X-GOLD-LOTUS-8842`) | **2/2 PASS** |
| **MTP** | prefill **4,647.8 t/s**, decode **142.3 t/s** (`ADA-4090-BLUE-FALCON-7391`) | prefill **4,586.8 t/s**, decode **163.5 t/s** (`ZEN3-5950X-GOLD-LOTUS-8842`) | **2/2 PASS** |

- **Binary Size:** `46.37 MiB` (`48,620,544 B`, single-arch `sm_89-real`) vs `232.4 MiB` stock multi-arch (5x smaller).
- **Live Desktop Config Smoke (`drafting: "dflash2"`, zero manual env vars):** `5,451` slots (`16.97 GiB` expert cache), `191.6 t/s` Official Non-Thinking, **`277.8 t/s`** Official Thinking.

---

## Core Engine Architecture & Optimizations (v1 + v2)

All target-model weights, dense projections, KV caches, and custom CUDA/AVX2 math kernels are **0-ULP lossless** (verified via 256-token deterministic greedy parity checks and `cuobjdump` 0-byte stack-spill audits).

### 1. VRAM Reclamation (+1,104 to +1,151 Resident Expert Slots)
- **Dead BF16 Dense Weight Skip (`native_dense.cpp`):** Unsloth `UD-Q8_K_XL` stores 250+ dense projections as BF16 (GGUF type 30). `NativeDense::load` quantizes them to Q8_0, while stock `served_names()` missed type 30 and kept 2.62 GiB of duplicate BF16 tensors resident in VRAM (+845 slots).
- **Contiguous 256B-Aligned `NativeDense` CUDA Arena (`dense_arena.hpp`, `native_dense.cpp`):** Packs 496 dense projection allocations into one contiguous CUDA arena to eliminate 2 MiB driver granule fragmentation (+581 MiB / +180 slots, 0-ULP).
- **Tightened CUDA ABI Call Stack (`generate.cpp`):** Sets `STRATA_CUDA_STACK_BYTES=256` default on CUDA after `cuobjdump` confirmed <=80B stack across all active `sm_89` kernels (+144 MiB / +45 slots, 0-ULP).
- **Tightened Serve Reserve & Native DFlash2 131K Band (`dflash2.cpp`, `dflash2_vocab_band.hpp`, `mtp.cpp`, `generate.cpp`):** Uses the already-resident lossless target Q8_0 `lm_head` with a dynamic 131K vocab band for DFlash2 (+95 slots to 5,455, +22.3% Off-NT vs v1), and `STRATA_MTP_Q4=all` + `STRATA_MTP_Q4_EXPERTS=q5` + 106,299-token EN+ZH+CJK+Code `draft_vocab.bin` for MTP.

### 2. Windows WDDM / PCIe & Host-GPU Synchronization (Bypassing WDDM Round-Trip Overhead)
- **Posted PCIe Doorbell Store + `float4` Coalesced Copy (`verify_kernels.cu`, `verify.cpp`):** Replaces 40 per-layer synchronous atomic/read-modify-write PCIe handshakes with a posted write (`doorbell_publish_res_value`) plus vectorized `float4` `x_out` staging to host pinned memory, removing 40 PCIe round-trips per verify round.
- **8-Block `L2::evict_first` `fetch_blobs` Overlap (`verify_kernels.cu`, `verify.cpp`):** Uses an 8-block zero-division fetch kernel with `L1::no_allocate.L2::evict_first` on high-priority stream `fetch_cs_` inside the captured CUDA Graph. Saturates 25.94 GB/s PCIe Gen4 x16 while leaving 93.75% of RTX 4090 SMs free for concurrent VRAM compute and preserving the 72 MiB L2 cache for resident MoE experts.
- **Cross-Stream `STRATA_VERIFY_QDEDUP=1` (`verify.cpp`, `native_mmvq.cu`):** Shares pre-`ev_fork_` IEEE `quantize_q8_1_rows` (`nat_xq_`) across both streams, cutting 40 redundant `native_quantize_q8_1` kernel launches per round and unifying IEEE `q8_1` rounding across MTP and DFlash2.

### 3. Custom Ada Lovelace (`sm_89`) CUDA Kernels (0-ULP, 0B Stack Spill)
- **80-Launch Shared-Expert Tail Fusion (`shared_expert.cu`, `native_mmvq.cu`, `verify.cpp`):** Folds 40x 1-CTA `ffn_gate_inp_shexp` + sigmoid onto an idle SM inside `native_swiglu_q8_1_and_gate_kernel`, and scales inline inside 2-warp `q8_v70_512_kernel<..., true>` (eliminating 50% dead warps in all 40 `ffn_down_shexp` layers, 80 launches/round, and 40x 64 KB DRAM RMW).
- **5-8 Column & Single-Pass `sm_89` Expert Kernels (`iq_kernels.cu`, `native_mmvq.cu`):** `sm89_gu_fused_q8_4r_kernel`, `sm89_down_lds_q8_4r_kernel` (single-pass `LDS_NT=8`), `q8_v70` extended to 5-8 columns + odd `n_out`, `kIlRows58_89`, and exact `T=7/8` specializations for `gdn_ab_multi` and `bf16_f32_mmvf_multi` (REG 76->64).
- **In-Place `STRATA_HC_SOA128=1` & `STRATA_GDN_PIPE_T8=1` (`fused_gr.cu`, `q4_qsa_tc_bw.cu`, `nv_defaults.cpp`):** 16B SoA `LDG.128` HC Q8_0 down + `gr_ssp4_locked` (+0.0 MiB VRAM) and 2-warp `cp.async.cg` double-buffered GDN recurrence (PR #9318, #9069).
- **Prefill & Hardware E4M3 FP8 KV (`moe_fused_iq.cu`, `qsa_prompt_attn.cu`, `qsa_decode_attn.cu`, `kv_fp8.hpp`, `dflash2.cu`):** `sm_80+` `cur_slot` MoE prefill loop (PR #9073), Free-Half `m16n8k32` `prompt_attn_i8v3` (PR #9160, REG 168->138, 48B->0B stack), Ada hardware `__nv_cvt_fp8x2_to_halfraw2` + `__hmul2` FP8 KV conversion (PR #9331), and `sm_89` `df2_q4_auto`/`df2_q8_auto` GEMM dispatch.
- **Lossless Speculative Plumbing (`dflash2.cpp`, `mtp.cpp`, `window_rule.hpp`):** Lossless suffix DFlash2 skip (#9326), PLE prefetch pruning (#9334), MTP Q8_1 dedup & `mix_q8` `fuse_head_gr` (#8528).

### 4. Zen 3 (`Ryzen 9 5950X`) AVX2 CPU Miss Pool Kernel (0-ULP)
- **`q8_0_dot_2r_nt` + `nt=1` `x4` Dispatch (`kq_dots_avx2.cpp`, `kq_avx2.cpp`, `native_expert.cpp`):** Reuses activation loads across gate/up and adjacent down rows while keeping 2 contiguous streams within 16 YMM registers. Standalone 16T 428 MB cold-DRAM microbenchmark measured +5% to +31% throughput across `nt=2..32` (`nt=3 +23.6%`, `nt=6 +20.2%`, `nt=16 +30.9%`); strict 2x2 alternating A/B (`--pcie-frac 0.0`) cut CPU miss pool latency by 6.1% (+1.11% end-to-end, 0-ULP exact).

---

## Baked Defaults & Kill Switches

All RTX 4090 optimizations activate automatically on `sm_89` 24 GiB GPUs with **zero manual environment variables**. Every optimization has an explicit runtime kill switch:

| Env Var | Effect |
|---|---|
| `STRATA_SM89_PERF=0` | Revert all baked `sm_89` v1/v2 defaults |
| `STRATA_ADAPT_FETCH=0` | Disable partial-VRAM adaptive fetch (for strict bit-for-bit deterministic replay across CPU/GPU expert swaps) |
| `STRATA_NATIVE_DENSE_ARENA=0` | Disable contiguous `NativeDense` CUDA arena |
| `STRATA_CUDA_STACK_BYTES=0` | Restore default CUDA ABI stack allocation |
| `STRATA_SH_TAIL_FUSE=0` | Disable shared-expert 80-launch tail fusion |
| `STRATA_VERIFY_QDEDUP=0` | Disable cross-stream `nat_xq_` Q8_1 sharing |
| `STRATA_DOORBELL_STORE=0` | Revert posted PCIe doorbell store |
| `STRATA_HC_SOA128=0` / `STRATA_GDN_PIPE_T8=0` | Revert HC SoA128 / GDN Pipe T8 defaults |
| `STRATA_Q8_2R_NT=0` | Revert Zen 3 AVX2 `q8_0_dot_2r_nt` CPU kernel |

---

## Quick Start (Windows + Strata Desktop)

### Option 1: Prebuilt Release (Fastest)
1. Download `Strata-VL-Ada-RTX4090-sm89-CUDA13.4-v2.zip` from [Releases](https://github.com/RAFOLIE/Strata-VL-Ada/releases) and extract it.
2. Run the non-destructive installer in PowerShell:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\install_4090.ps1
   ```
   Installs into `%LOCALAPPDATA%\Strata\custom\q4_lite-4090\` (leaving official signed Strata components untouched and backing up your config automatically).
3. In Strata Desktop, click **Unload** (if loaded) and reload Qwen4-35B-A3B. Works seamlessly with both **DFlash2** and **MTP** drafting.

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
- `engine/` - Standalone C++/CUDA engine source (`q4_lite` geometry)
- `data/draft_vocab.bin` - 106,299-token EN + Chinese + CJK + Code MTP draft vocabulary
- `scripts/` - `build_4090.bat`, `install_4090.ps1`, `rollback_4090.ps1`, `bench_dual_4090.py`, `bench_needle_32k.py`, `bench_official_sampling.py`
- `docs/` - Roofline analysis ([THEORY.md](docs/THEORY.md)), v1 ledger ([decision.tsv](docs/decision.tsv)), and v2 empirical decision trail ([decisions_v2.tsv](docs/decisions_v2.tsv))

## License
Based on [Niko1221/Strata](https://github.com/Niko1221/Strata). See [LICENSE](LICENSE) and [notices/](notices/) for license and third-party attribution details.
