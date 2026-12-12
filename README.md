# strata-ada-vl: RTX 4090 (`sm_89`) Custom Engine for Qwen4-35B-A3B

> **Pure C++/CUDA Engine Repository** (v3 / `0.1.78-rtx4090-ada-v3`, built on [Niko1221/Strata](https://github.com/Niko1221/Strata)). Frontend (`app/`), CLI wrappers, and unrelated tooling are stripped. Engineered for **NVIDIA RTX 4090 (Ada Lovelace, `sm_89`, 24 GiB GDDR6X, 128 SMs, 72 MiB L2)** + **AMD Ryzen 9 5950X (16C/32T Zen 3, 64 GiB DDR4)** running **Qwen4-35B-A3B `UD-Q8_K_XL`** with native support for **both DFlash2 and official MTP drafting**.

---

## Verified 2-Round Counter-Balanced A/B Benchmarks (v3 vs v2 vs Stock `0.1.77`)

**Test rig:** RTX 4090 (24 GiB, PCIe Gen4 x16, Windows 11 WDDM, CUDA 13.4) + AMD Ryzen 9 5950X (64 GiB DDR4) + Gen4 NVMe (`--ple-io direct`, 0 extra RAM).
**Model & setup:** `Qwen4-35B-A3B UD-Q8_K_XL` (`31.88 GiB` Q8_0 routed experts, `--max-context 1048576`, `--kv-resident 32768`, `--kv int8`, `--prefill 8192`, **zero manual env vars**).
**Protocol:** Strict 2-round counter-balanced alternating order (`R1: stock -> v2 -> v3`, `R2: v3 -> v2 -> stock`) across both drafters (12 full `--serve` suites, 0 errors). Official Qwen4 sampling presets from `qwen4_dialect.py`:
- **Official Non-Thinking:** `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`
- **Official Thinking (`high`):** `temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`

### 1. DFlash2 (`qwen4-35b-a3b-dflash2.q4_0-selq4.pack`, 2-Round Means)

| Metric | Stock `0.1.77` | strata-ada-vl v2 | **strata-ada-vl v3** | v3 vs Stock | v3 vs v2 |
|---|---:|---:|---:|---:|---:|
| Resident Expert Cache Auto Slots | 4,273 (90.2% hit) | 5,455 (96.9% hit) | **5,455 auto / 5,421-5,424 live (97.0% hit)** | **+1,148..1,182 (+27%)** | Same auto budget |
| Official Thinking Mean (Peak) | 187.70 t/s (208.4) | 244.03 t/s (281.6) | **246.35 t/s** (peak **282.3**) | **+31.2%** | **+1.0%** |
| Official Non-Thinking Mean (Peak) | 154.38 t/s (162.7) | 228.99 t/s (257.2) | **221.95 t/s** (peak **259.4**) | **+43.8%** | Sampling variance (-3.1%, see 0-ULP det below) |
| Greedy 6x256 Mean (Peak) | 156.91 t/s (176.4) | 227.33 t/s (266.0) | **227.06 t/s** (peak **266.9**) | **+44.7%** | **-0.1%** |
| 256-tok Deterministic 0-ULP (`@5300` slots) | — | 1033.55 ms (247.70 t/s) | **1028.05 ms (249.02 t/s)** (`e6ace0b4b70a`) | — | **-5.50 ms (+0.53%, 2/2 win)** |
| 4K Fresh Uncached Prefill (`--serve`) | 3,376.6 t/s | 3,926.7 t/s | **4,279.9 t/s** | **+26.8%** | **+9.0% (2/2 win)** |
| 16K Fresh Uncached Prefill (`--serve`) | 5,515.4 t/s | 6,536.9 t/s | **6,746.7 t/s** | **+22.3%** | **+3.2% (2/2 win)** |
| 4K / 16K Cold Zero-Repeat CLI Prefill | — | 4,158 / 7,153 t/s | **4,934 / 8,229..8,338 t/s** | — | **+18.6% / +15.0..16.6%** |

### 2. Official 2026-12-07 MTP (`e45bb9529f2e`, 2-Round Means)

| Metric | Stock `0.1.77` | strata-ada-vl v2 | **strata-ada-vl v3** | v3 vs Stock | v3 vs v2 |
|---|---:|---:|---:|---:|---:|
| Resident Expert Cache Auto Slots | 4,170-4,204 (89.6% hit) | 5,277-5,308 (96.3% hit) | **5,277-5,308 (96.4% hit)** | **+1,104 (+26.3%)** | Same auto budget |
| Official Thinking Mean (Peak) | 166.65 t/s (173.1) | 213.63 t/s (227.0) | **221.83 t/s** (peak **234.7**) | **+33.1%** | **+3.8% (2/2 win)** |
| Official Non-Thinking Mean (Peak) | 154.25 t/s (177.0) | 201.43 t/s (214.2) | **203.46 t/s** (peak **217.5**) | **+31.9%** | **+1.0% (2/2 win)** |
| Greedy 6x256 Mean (Peak) | 152.20 t/s (182.5) | 206.98 t/s (236.7) | **207.21 t/s** (peak **238.6**) | **+36.1%** | **+0.1%** |
| 256-tok Deterministic 0-ULP (`@5300` slots) | — | 1191.15 ms (214.92 t/s) | **1187.40 ms (215.60 t/s)** (`e6ace0b4b70a`) | — | **-3.75 ms (+0.32%, 2/2 win)** |
| 4K Fresh Uncached Prefill (`--serve`) | 3,414.7 t/s | 3,881.2 t/s | **4,234.6 t/s** | **+24.0%** | **+9.1% (2/2 win)** |
| 16K Fresh Uncached Prefill (`--serve`) | 5,556.0 t/s | 6,381.8 t/s | **6,672.5 t/s** | **+20.1%** | **+4.6% (2/2 win)** |

### 3. 58K Long-Context Needle Verification (`58,168` Prompt Tokens, Across 32K Resident KV Boundary)

| Drafter | Prompt Depth 50% (Non-Thinking) | Prompt Depth 85% (Thinking) | Result |
|---|---|---|---|
| **DFlash2** | prefill **4,720.0 t/s**, decode **118.6 t/s** (`ADA-4090-BLUE-FALCON-7391`) | prefill **4,669.5 t/s**, decode **161.0 t/s** (`ZEN3-5950X-GOLD-LOTUS-8842`) | **2/2 PASS** |
| **MTP** | prefill **4,627.7 t/s**, decode **141.6 t/s** (`ADA-4090-BLUE-FALCON-7391`) | prefill **4,567.6 t/s**, decode **159.6 t/s** (`ZEN3-5950X-GOLD-LOTUS-8842`) | **2/2 PASS** |

- **Binary Size:** `46.40 MiB` (`48,653,824 B`, single-arch `sm_89-real`) vs `232.4 MiB` stock multi-arch (5x smaller).
- **Live Desktop Config Smoke (`drafting: "dflash2"`, zero manual env vars):** Ready in `26.64s`, `5,412` slots (`16.85 GiB` expert cache), **`201.0 t/s`** Official Non-Thinking, **`285.1 t/s`** Official Thinking.

---

## What's New in v3 (All 0-ULP Bit-Exact, Zero Extra VRAM / RAM)

1. **Windows 12-Shard Lock-Free NVMe PLE Prefill Reader (`ple_reader.hpp`, `ple_reader.cpp`):**
   - Standalone NVMe lever (`bench_nvme_ple.cpp`) proved our Gen4 SSD physical ceiling is `725-730K IOPS` (`89.8 ms` / 65K reads), while stock single-mutex `DirectFile` + single IOCP worker stalled at `~260K IOPS` (`260-540 ms`, 25-27% of prefill).
   - Added a persistent `WinShardPool` (default `K=12` independent unbuffered `HANDLE` + `IOCP` + aligned 2-page slab shards, zero mutexes during I/O, parallel LBA bucketing + page dedup) and replaced 64-bit `DIV` in `RowCache` with a power-of-2 bitmask.
2. **Direct-IO `STRATA_PLE_COMPACT=1` GPU `IQ4_NL` Dequantization (`ngram.hpp`, `ngram.cpp`, `prefill.cpp`):**
   - Extended `PleTable::gather_raw_iq4nl` to support `PleIo::Direct` (previously returned `false` on Direct-IO despite `m.ple_raw_dev` already being allocated on `sm_89`), eliminating single-threaded CPU `IQ4_NL` decode of 65K-131K rows and shrinking H2D transfer 7.1x (`11.8 MB` vs `84 MB` per 8K chunk) with bit-exact GPU `ple_iq4nl_dequant`. Also unlocked dedup + 8-thread CPU decode in `gather_batch` for non-IQ4_NL tables on CUDA.
3. **Zero-VRAM `xn16` Stride Padding & Zen 3 Prefill Cache Tiling (`nv_defaults.cpp`, `kq_avx2.cpp`):**
   - Enabled `STRATA_HCD_EXACT=1` on `sm_89`: adds `+64` elements (`+128 B`) padding to borrowed `m.xn16` (`10304` vs `10240`, 0 B persistent VRAM), eliminating 20 KiB GDDR6X/L2 channel camping (`-27 ms` on 16K prefill, 0-ULP).
   - Added row-outer `nt > 8` tiling in `kq256_gu_rows` / `kq256_rows` (`kq_avx2.cpp`) to keep 5.4 KiB gate+up rows hot in Zen 3 L1D across all 16-32 prefill tokens instead of re-streaming from DDR4 every 8 tokens (`+4.1%..+8.1%` in 16T lever, 0-ULP).
4. **0-ULP `STRATA_FUSE_HITS=1` MoE Combine on CUDA (`elementwise.cu`, `native_moe.cu`, `verify.cpp`, `nv_defaults.cpp`):**
   - Eliminates 40 `moe_hit_add` launches/round and ~61 MB/round of wasted `parts_out` zero-fill/RMW traffic on GPU-hit rows via 128T `__syncthreads_or` `copy_rows_from_mapped_nozero` (`REG:18, STACK:0`) and warp-reduced `__reduce_or_sync` `combine_k10_vec4_hits` (`REG:40, STACK:0`).
5. **WDDM Graph Launch & Drafter Sync Optimizations (`host_graph_launch.hpp`, `mtp.cpp`, `dflash2.cu`, `dflash2.cpp`, `generate.cpp`):**
   - Persistent `PersistentGraphLauncher` worker (opt-in `STRATA_VERIFY_ASYNC_LAUNCH=1`), default `STRATA_MTP_PIPE_MINP=1` (pipelined burst launch + mapped spin, also supporting opt-in `STRATA_SPEC_COST=1`), default `STRATA_DF2_SPIN_WAIT=1` (mapped sentinel spin skipping WDDM `cudaStreamSynchronize` interrupt wakeup), default `STRATA_QFUSE_HC=1` on MTP (`-3.85 ms`, 2/2 win), and `sm_89` CLI `draft_conf=0.35` default.

---

## Core Engine Architecture (v1 + v2 + v3)

All target-model weights, dense projections, KV caches, and custom CUDA/AVX2 math kernels are **0-ULP lossless** (verified via 256-token deterministic greedy parity `e6ace0b4b70a` and `cuobjdump` 0-byte stack-spill audits).

### 1. VRAM Reclamation (+1,104 to +1,182 Resident Expert Slots vs Stock)
- **Dead BF16 Dense Weight Skip (`native_dense.cpp`):** Drops 2.62 GiB of duplicate BF16 tensors once quantized to Q8_0 (+845 slots).
- **Contiguous 256B-Aligned `NativeDense` CUDA Arena (`dense_arena.hpp`, `native_dense.cpp`):** Packs 496 dense projections into one arena to eliminate 2 MiB granule fragmentation (+581 MiB / +180 slots).
- **Tightened CUDA ABI Call Stack (`generate.cpp`):** `STRATA_CUDA_STACK_BYTES=256` default (+144 MiB / +45 slots).
- **Native DFlash2 131K Band & MTP Q4/Q5 (`dflash2.cpp`, `mtp.cpp`):** Zero-VRAM lossless target Q8_0 head with dynamic 131K band for DFlash2, and `STRATA_MTP_Q4=all` + `STRATA_MTP_Q4_EXPERTS=q5` + 106,299-token EN+ZH+CJK+Code `draft_vocab.bin` for MTP.

### 2. Windows WDDM / PCIe & Host-GPU Synchronization
- **Posted PCIe Doorbell Store + `float4` Coalesced Copy (`verify_kernels.cu`, `verify.cpp`)**
- **8-Block `L2::evict_first` `fetch_blobs` Overlap (`verify_kernels.cu`, `verify.cpp`):** Saturates 25.94 GB/s PCIe Gen4 x16 while keeping 93.75% of SMs free and preserving the 72 MiB L2 cache.
- **Cross-Stream `STRATA_VERIFY_QDEDUP=1` (`verify.cpp`, `native_mmvq.cu`)** + **0-ULP `STRATA_FUSE_HITS=1`** + **WDDM spin-waits (`STRATA_MTP_PIPE_MINP=1`, `STRATA_DF2_SPIN_WAIT=1`)**.

### 3. Custom Ada Lovelace (`sm_89`) CUDA Kernels & Zen 3 AVX2 Kernels
- **80-Launch Shared-Expert Tail Fusion (`shared_expert.cu`, `native_mmvq.cu`, `verify.cpp`)**
- **5-8 Column & Single-Pass `sm_89` Expert Kernels (`iq_kernels.cu`, `native_mmvq.cu`)**
- **In-Place `STRATA_HC_SOA128=1` & `STRATA_GDN_PIPE_T8=1` (`fused_gr.cu`, `q4_qsa_tc_bw.cu`)**
- **Prefill & Hardware E4M3 FP8 KV (`moe_fused_iq.cu`, `qsa_prompt_attn.cu`, `kv_fp8.hpp`, `dflash2.cu`)**
- **Zen 3 AVX2 `q8_0_dot_2r_nt` + `nt=1` `x4` + Row-Outer `nt>8` Prefill Tiling (`kq_dots_avx2.cpp`, `kq_avx2.cpp`, `native_expert.cpp`)**

---

## Baked Defaults & Kill Switches

All RTX 4090 optimizations activate automatically on `sm_89` 24 GiB GPUs with **zero manual environment variables**. Every optimization has an explicit runtime kill switch:

| Env Var | Effect |
|---|---|
| `STRATA_SM89_PERF=0` | Revert all baked `sm_89` v1/v2/v3 defaults |
| `STRATA_PLE_SHARDS=0` | Disable Windows 12-shard lock-free NVMe PLE batch reader (default 12) |
| `STRATA_PLE_COMPACT=0` | Disable Direct/Mmap GPU `IQ4_NL` PLE dequantization |
| `STRATA_HCD_EXACT=0` | Disable borrowed `m.xn16` +64 stride padding |
| `STRATA_FUSE_HITS=0` | Disable 0-ULP zero-skip MoE hit combine |
| `STRATA_MTP_PIPE_MINP=0` / `STRATA_DF2_SPIN_WAIT=0` | Disable WDDM drafter burst launch / mapped spin-wait |
| `STRATA_QFUSE_HC=0` | Disable MTP hyper-connection Q8_1 fusion |
| `STRATA_VERIFY_ASYNC_LAUNCH=1` | Opt-in persistent async verify `cudaGraphLaunch` worker |
| `STRATA_SPEC_COST=1` | Opt-in renewal-reward adaptive MTP window depth (works with pipelined burst) |
| `STRATA_ADAPT_FETCH=0` | Disable partial-VRAM adaptive fetch (for strict deterministic replay) |
| `STRATA_NATIVE_DENSE_ARENA=0` / `STRATA_CUDA_STACK_BYTES=0` | Revert VRAM arena / stack tightening |
| `STRATA_SH_TAIL_FUSE=0` / `STRATA_VERIFY_QDEDUP=0` / `STRATA_DOORBELL_STORE=0` | Revert v2 verify/PCIe fusions |
| `STRATA_Q8_2R_NT=0` | Revert Zen 3 AVX2 `q8_0_dot_2r_nt` CPU kernel |

---

## Quick Start (Windows + Strata Desktop)

### Option 1: Prebuilt Release (Fastest)
1. Download `Strata-VL-Ada-RTX4090-sm89-CUDA13.4-v3.zip` (legacy archive name before repo rename to `strata-ada-vl`) from [Releases](https://github.com/RAFOLIE/strata-ada-vl/releases) and extract it.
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
- `scripts/` - `build_4090.bat`, `install_4090.ps1`, `rollback_4090.ps1`, `bench_dual_4090.py`, `bench_det_ab.py`, `bench_needle_32k.py`, `bench_official_sampling.py`
- `docs/` - Roofline analysis ([THEORY.md](docs/THEORY.md)), v1 ledger ([decision.tsv](docs/decision.tsv)), v2 decision trail ([decisions_v2.tsv](docs/decisions_v2.tsv)), and v3 decision trail ([decisions_v3.tsv](docs/decisions_v3.tsv))

## License
Based on [Niko1221/Strata](https://github.com/Niko1221/Strata). See [LICENSE](LICENSE) and [notices/](notices/) for license and third-party attribution details.
