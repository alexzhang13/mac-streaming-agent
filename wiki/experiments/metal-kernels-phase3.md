---
title: Standalone Zero-Allocation Native Swift+Metal Runner & 3-Way A/B (Phase 3)
type: experiment
status: draft
updated: 2026-11-29
---

Phase 3 ports the verified Phase 2 custom Metal kernels into a standalone, zero-allocation Swift + Metal inference engine (`core/runtime/native_metal/`, binary `MacMetalLLM`) for `Qwen3.5-4B-MLX-4bit` and evaluates it head-to-head against stock `mlx_lm` (`256 MB` Metal cache cap + `SinkCache`) on both 32-layer real-checkpoint token parity and full-model speed/memory/eviction benchmarks.

## Environment & Commands

- **Machine:** Apple M4 Pro (14-core CPU, 20-core GPU `applegpu_g16s`, Metal 4, 24 GiB unified memory, 273.1 GB/s peak bandwidth), macOS 26.5.2.
- **Model:** `mlx-community/Qwen3.5-4B-MLX-4bit` (`32` layers = `24` Gated DeltaNet + `8` Full Attention, 4-bit affine `group_size=64`, `bfloat16` activations/scales/biases, `vocab=248,320`).
- **System state during A/B (`2026-11-29`):** Memory Pressure Level 1 (`15.5–17.4 GiB` used / `10.79 GiB` swap), GPU idle power `0.51–1.45 W`, die temp `48–52 °C`. All full-model runs executed strictly sequentially in isolated subprocesses (zero overlapping model copies in RAM).
- **Commands:**
  ```bash
  swift build -c release --package-path core/runtime/native_metal
  uv run python experiments/metal_kernels/verify_native_runner.py
  core/runtime/native_metal/.build/release/MacMetalLLM convert \
    --in ~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/32f3e8ecf65426fc3306969496342d504bfa13f3/model.safetensors \
    --out ~/.cache/tinyjarvis/qwen35_4b_q4.mmetal
  core/runtime/native_metal/.build/release/MacMetalLLM profile \
    --weights ~/.cache/tinyjarvis/qwen35_4b_q4.mmetal --load-mode resident --kv-mode q8 --gdn fp16 --ring-len 8192
  PYTHONPATH=. uv run python experiments/metal_kernels/benchmark_3way.py
  uv run python experiments/metal_kernels/plot_phase3.py
  ```

## Architecture (`core/runtime/native_metal/`)

1. **64-Byte-Aligned Text-Only `.mmetal` Weight Format (`WeightLoader.swift`):**
   - Inspection of the cached `model.safetensors` revealed that all 924 language-model tensors sit at odd byte offsets (`header_len = 153,359`, `data_base % 4 = 3`) and are interleaved with `636 MiB` of dead vision-tower/MTP weights.
   - `MacMetalLLM convert` streams only the 924 text tensors (`2,257.7 MiB`, 1.82 s) into a page-aligned `.mmetal` file where every tensor is 64-byte cache-line aligned, `in_proj_{qkv,z,b,a}` (`2560 → 12352`) and `qkv_proj` (`2560 → 10240`) are row-packed contiguously, and weights remain in exact MLX 4-bit affine layout (zero re-quantization).
   - Supports two weight-loading modes:
     - **`mmap` (`makeBuffer(bytesNoCopy:)`):** ~105 ms cold start (including runtime Metal shader compile), zero copy, `2.26 GiB` stays in clean file-backed pages that macOS can discard instantly with **0 swap writes** under foreground memory pressure.
     - **`resident` (`MTLBuffer` copy):** ~240 ms load, immune to OS clean-page eviction stalls when memory pressure is high (`Pressure Level 2` + heavy external GPU contention).
2. **Zero-Allocation Static Buffers (Allocated Once at Init, `0 bytes` During Decode):**
   - Static scratch arena: **`2.56 MiB`** (shared across all 32 layers + `lm_head` + 2-stage GPU argmax + `1 MiB` fp16 RoPE LUT).
   - Static in-place GDN state (`24` layers, ring-buffered `conv_state [3, 8192]` + `[32, 128, 128]` SSM state mutated **in-place**): **`49.1 MiB` (`fp32`)** or **`25.1 MiB` (`fp16`)**.
   - Static pre-allocated StreamingLLM Ring-Buffer KV cache (`8` layers × `[4, 8192, 256]`, unrotated keys, O(1) ring-pointer eviction): **`256.0 MiB` (`bf16`)** or **`136.0 MiB` (`q8`, group=32)**.
3. **Single Command Buffer / Token (`203` Dispatches vs. ~`550–600` in Stock MLX) + Adaptive Preemption:**
   - 11 runtime-compiled Metal shaders (`Shaders.swift`): `embed_q4_lookup`, `rmsnorm_bf16`, `fused_rmsnorm_qmv4`, `fused_rmsnorm_qmv4_swiglu`, `qmv4_residual`, `qmv4_lm_head`, `fused_gdn_prep_inplace`, `fused_gdn_step_norm_{fp32,fp16}`, `fused_attn_prep_ring_{bf16,q8}`, `ring_sdpa_{bf16,q8}_p1` + `ring_sdpa_p2_sigmoid_gate`, and 2-stage GPU `argmax`.
   - `--yield-layers 4` splits the 32-layer token into 8 × 4-layer command buffers (`~1.85 ms` each), enabling sub-2 ms GPU preemption for the adaptive controller.

## Results

### 1. Full 32-Layer Real-Checkpoint Parity (`Qwen3.5-4B-MLX-4bit`)

Prompt (31 tokens, chat template `enable_thinking=False`) → 32 greedy tokens decoded sequentially in isolated subprocesses (`experiments/metal_kernels/results/phase3_3way_ab.json`):

| Engine / Precision | First-Token Logit Cosine Sim | Top-1 Match | Exact Greedy Token Match (32 tok) | Dirty `ri_phys_footprint` |
|---|---:|---:|---:|---:|
| Stock MLX (`mlx_lm`, 256 MB cap) | Reference | Reference | Reference (`32/32`) | `2,938.9 MiB` |
| Native Metal (`mmap`, `bf16` KV / `fp32` GDN) | **`0.999805`** | **True** | **`32/32`** | **`397.8 MiB`** |
| Native Metal (`mmap`, `bf16` KV / `fp16` GDN) | **`0.999903`** | **True** | **`32/32`** | **`373.7 MiB`** |
| Native Metal (`mmap`, `q8` KV / `fp16` GDN) | **`0.999882`** | **True** | **`32/32`** | **`254.2 MiB`** |

Synthetic 2-layer parity + wrapped StreamingLLM ring-buffer eviction test (`verify_native_runner.py`, `budget=8, sink=3, 19 tokens, 11 evictions`) also passed 100% across all three precision modes (`cos = 0.99982–0.99983`, `8/8` exact tokens).

### 2. Per-Component GPU Profile @ Wrapped 8K (`Q8` KV / `FP16` GDN, `resident`)

Measured via Metal `MTLCommandBuffer.gpuEndTime - gpuStartTime` (`MacMetalLLM profile`):

| Component | Dispatches / Token | GPU Time (ms) | Effective Bandwidth | vs. Phase 1 Stock MLX |
|---|---:|---:|---:|---:|
| `embed_q4_lookup` | 1 | `0.003 ms` | — | — |
| 24× GDN `in_proj_all` (`12352×2560` + RMSNorm) | 24 | `2.366 ms` | `177.5 GB/s` | — |
| 24× GDN Core (`conv+silu+l2norm+in-place step+norm`) | 48 | **`0.437 ms`** | (`18.2 us/lyr`) | — |
| 24× GDN `out_proj + res` | 24 | `0.765 ms` | `188.2 GB/s` | **Total GDN: `3.57 ms` (`1.82×` vs `6.48 ms`)** |
| 8× FullAttn `qkv_proj` + `prep/ring_write` + `o_proj` | 24 | `0.952 ms` | — | — |
| 8× FullAttn `ring_sdpa_q8` + `sigmoid_gate` @ 8K | 16 | `2.065 ms` | — | (`0.000 ms` eviction vs `13.97 ms` stall) |
| 32× MLP `RMSNorm+gate+up+SwiGLU` | 32 | **`3.976 ms`** | **`237.4 GB/s` (87% peak!)** | — |
| 32× MLP `down_proj + res` | 32 | **`2.074 ms`** | **`209.7 GB/s` (77% peak!)** | **Total MLP: `6.05 ms` (`1.31×` vs `7.93 ms`)** |
| Final `RMSNorm` + Tied `lm_head` (`248,320×2560`) | 2 | `1.580 ms` | **`226.4 GB/s` (83% peak!)** | `1.04×` vs `1.64 ms` |
| **Total (sum of 162 profiled command buffers)** | **203** | **`14.22 ms`** | **`70.3 tok/s`** | — |

### 3. Full-Model A/B Benchmark (Short 128 & Wrapped 8K Context)

![Phase 3 Stock MLX vs Native Zero-Alloc Swift+Metal Comparison](../../experiments/metal_kernels/results/phase3_comparison.png)

| Configuration | Ctx | Cold Load (ms) | Median (ms/tok) | Median (tok/s) | p95 (ms) | 8K Evict Stall | Dirty `ri_phys_footprint` | 60-Tok Churn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock MLX (`256 MB` cap, `SinkCache`) | 128 | `1,597.0` | `13.66` | `73.2` | `14.70` | `0.00 ms` | `2,716.2 MiB` | `-0.30 MiB` |
| Native Metal (`res`, `bf16/fp32`) | 128 | `444.0` | `13.32` | `75.1` | `14.01` | `0.00 ms` | `2,653.6 MiB` | **`0.00 MiB`** |
| Native Metal (`res`, `q8/fp16`) | 128 | **`241.3`** | **`13.02`** | **`76.8`** (`78.4` GPU) | **`13.30`** | `0.00 ms` | **`2,509.4 MiB`** | **`0.00 MiB`** |
| Stock MLX (`256 MB` cap, `SinkCache`) | 8192 | `1,170.4` | `14.70` | `68.0` | `15.80` | **`13.97 ms`** | `3,207.0 MiB` | **`+23.61 MiB`** |
| Native Metal (`res`, `bf16/fp32`) | 8192 | `288.4` | `15.07` | `66.3` | `15.89` | **`0.00 ms`** | `2,653.5 MiB` | `+0.02 MiB` |
| Native Metal (`res`, `bf16/fp16`) | 8192 | `248.8` | `15.19` | `65.8` | `16.08` | **`0.00 ms`** | `2,629.8 MiB` | `+0.02 MiB` |
| Native Metal (`res`, `q8/fp16`) | 8192 | `239.6` | **`14.69`** | **`68.1`** (`69.2` GPU) | `16.11` | **`0.00 ms`** | `2,509.8 MiB` | **`0.00 MiB`** |
| Native Metal (`res`, `q8/fp16`, `yield-4`) | 8192 | `231.0` | `15.83` | `63.2` (`<1.9 ms` yield) | `16.17` | **`0.00 ms`** | `2,509.4 MiB` | `+0.13 MiB` |
| **Native Metal (`mmap`, `q8/fp16`)** | **8192** | **`104.8`** | **`14.75`** | **`67.8`** (`69.0` GPU) | **`15.14`** | **`0.00 ms`** | **`251.7 MiB`*** | **`0.00 MiB`** |

*\*Transparency note on `mmap` footprint:* `251.7 MiB` is macOS `ri_phys_footprint` (dirty/anonymous memory that triggers compressor/swap pressure — **`12.7×` smaller** than Stock MLX's `3,207.0 MiB`). The `2,257.7 MiB` weights reside in clean read-only file-backed `mmap` pages (`total resident ~2.45 GiB` when warm), which macOS can instantaneously drop with **0 swap writes** when a foreground app requests memory.

### 4. Key Systems Finding: `mmap` Clean-Page Eviction Under Heavy Contention

An unplanned run captured while an external `34.2 W` / `99.9%`-active GPU workload was running under tight free RAM (`1.76 GiB` free) revealed an important real-world trade-off:
- Under quiet/normal load (`gpu_power < 2 W`), `mmap` matched `resident` to within `0.06 ms` (`14.75` vs `14.69 ms`, p95 `15.14 ms`) while keeping dirty footprint at `251.7 MiB` and cold-loading `11.2×` faster (`104.8 ms`).
- Under severe simultaneous memory + GPU contention, macOS's VM page daemon aggressively dropped clean file-backed `mmap` pages between tokens, adding `30–95 ms` page-fault stalls (`p95 = 94–115 ms`), whereas `resident` buffers avoid disk faults at the cost of holding `2.51 GiB` anonymous footprint.
- **Architectural takeaway for TinyJarvis:** `mmap` is strictly superior for an always-on background agent because the moment foreground apps need RAM (state `S3`/`S4`), our adaptive policy pauses the agent anyway — letting macOS reclaim the `2.26 GiB` clean weight pages instantaneously with **zero swap-out I/O** (`swapout = 0 MB/s`) and reload in `~105 ms` on resume!

### 5. Direct Empirical Baselines: `llama.cpp 1.1.0` & `Ollama 0.40.19` (`Qwen3.5-4B`)

Installed `llama.cpp 1.1.0` (`ggml 1.1.1`) and `ollama 0.40.19` via Homebrew and benchmarked `unsloth/Qwen3.5-4B-GGUF` (`Qwen3.5-4B-Q4_K_M.gguf`, `2,614 MiB`) and `ollama pull qwen3.5:4b` sequentially via `experiments/metal_kernels/benchmark_baselines.py` (`experiments/metal_kernels/results/baselines_llamacpp_ollama.json`).

**Important provenance:** An external GPU workload was running at `~33 W` / `99.8%` active during this session (`preW = 31–34 W`), so we also re-ran `MacMetalLLM` immediately afterward under the **identical `33 W` GPU contention** for an apples-to-apples speed comparison. Memory footprints (`ri_phys_footprint` via `proc_pid_rusage` and resident RSS) are deterministic and independent of GPU contention.

| Runtime & Configuration (`Qwen3.5-4B` @ 8K ctx) | Dirty `ri_phys_footprint` | Total Resident RSS | Cold Load | Contended (`33 W`) Decode @ 8K | Contended (`33 W`) Decode @ Short | Contended (`33 W`) Prefill (`pp512`) |
|---|---:|---:|---:|---:|---:|---:|
| **Ollama `0.40.19`** (`qwen3.5:4b`, default `num_ctx=8192`) | `4,250.2 MiB` | (2 procs, MLX runner) | `2,312 ms` | — | `17.8 tok/s` | `482.7 tok/s` (`pp566`) |
| **Ollama `0.40.19`** (`FA + q8_0 KV`, `num_ctx=8192`) | `4,253.5 MiB` | (2 procs, MLX runner) | `1,608 ms` | — | `18.8 tok/s` | `482.8 tok/s` (`pp566`) |
| **`llama.cpp 1.1.0`** (`resident / -lm none`, `q8_0 KV`, `-fa 1`) | `3,722.6 MiB` | `3,163.3 MiB` | — | `11.1 tok/s` | — | — |
| **Stock `mlx_lm`** (`256 MB` cap, `SinkCache`, quiet run) | `3,207.0 MiB` | `~3,207 MiB` | `1,170 ms` | (`68.0 tok/s` quiet) | (`73.2 tok/s` quiet) | — |
| **`llama.cpp 1.1.0`** (`mmap`, `f16 KV`, `-fa 1`) | `867.9 MiB` | `3,320.2 MiB` | — | `11.4 tok/s` | `11.7 tok/s` | **`486.2 tok/s`** |
| **`llama.cpp 1.1.0`** (`mmap`, `q8_0 KV`, `-fa 1`) | `628.8 MiB` | `3,082.6 MiB` | — | `11.5 tok/s` | — | — |
| **`MacMetalLLM`** (`resident`, `q8` KV / `fp16` GDN) | `2,510.0 MiB` | `2,510.0 MiB` | `245 ms` | **`16.5 tok/s`** (`68.1` quiet) | **`18.0 tok/s`** (`76.8` quiet) | token-by-token (Step A next!) |
| **`MacMetalLLM`** (`mmap`, `q8` KV / `fp16` GDN) | **`251.7 MiB`** | **`~2,510 MiB`** | **`97–105 ms`** | **`16.2 tok/s`** (`67.8` quiet) | (`~76` quiet) | token-by-token (Step A next!) |

Key empirical takeaways from the 4-way baseline comparison:
- **Dirty memory pressure (`ri_phys_footprint`) @ 8K:** `MacMetalLLM (mmap, q8/fp16)` (`251.7 MiB`) is **`2.5×` smaller than `llama.cpp (mmap, q8_0)`** (`628.8 MiB` — which allocates a ~`350–450 MiB` `ggml_gallocr` prefill compute scratch buffer + `fp32` GDN states), **`12.7×` smaller than Stock MLX** (`3,207 MiB`), and **`16.9×` smaller than Ollama 0.40** (`4,250 MiB`). Even total resident RSS (`~2,510 MiB`) is **`573 MiB` lower than `llama.cpp (mmap, q8_0)`** (`3,083 MiB`) because we stripped the `636 MiB` vision tower and kept scratch at `2.56 MiB`.
- **Why Ollama 0.40 was `4.15 GiB` dirty:** Inspecting `/tmp/ollama_bench.log` showed Ollama `0.40.19` automatically launches an internal **MLX runner subprocess** (`starting mlx runner subprocess`, `workspace = 4,294,967,296 B`, `full_context_bytes = 775 MB`) for `qwen3.5:4b`, completely ignoring `OLLAMA_KV_CACHE_TYPE=q8_0` and holding `4.25 GiB` of anonymous dirty RAM across 2 processes.
- **Decode speed under identical `33 W` GPU contention:** `MacMetalLLM` (`16.2–16.5 tok/s` @ 8K, `18.0 tok/s` short) beat `llama.cpp 1.1.0` (`11.1–11.5 tok/s` @ 8K, `11.7 tok/s` short) by **`1.41–1.54×`**, while matching Ollama's MLX runner (`17.8–18.8 tok/s` short).
- **Remaining gap (`pp512` prompt prefill):** Both `llama.cpp` (`486.2 tok/s`) and Ollama (`482.8 tok/s`) use batched `L > 1` GEMMs for prompt prefill, confirming that **Step A (batched `L > 1` prefill in `MacMetalLLM`)** is the single highest-value kernel addition next.

### 6. Dedicated `B > 1` Concurrent Sub-Agent Router (`SubAgentRouter.swift` + `BatchShaders.swift`)

Because TinyJarvis only needs `B > 1` for **concurrent sub-agents** (where the controller explicitly bounds concurrency `B <= 8` and per-slot KV budgets, e.g., Main Agent Slot 0 @ 8192 + Ephemeral Sub-Agents Slots 1..7 @ 2048), `B > 1` is implemented as a **separate routed kernel path** sharing a single static heterogeneous slot pool (`SubAgentRouter.swift`) with **zero state copy** when sub-agents join or leave:

1. **Route 1 (`B = 1`):** Dispatches directly to the fused single-agent scalar kernels (`Shaders.swift`) on that slot's buffer slice — zero overhead when idle/single-agent.
2. **Route 2 (`B = 2..4`, Small Sub-Agent Pool):** Dispatches compile-time unrolled register-resident weight-sharing kernels (`qmv4_small_{bf16,f16}_b{2..4}`, `qmv4_swiglu_small_b{2..4}`, `qmv4_lm_head_small_b{2..4}` in `BatchShaders.swift`) reading each 4-bit weight word once and keeping `acc[0..B-1]` 100% in hardware registers (zero thread-local stack spills, zero SRAM barriers).
3. **Route 3 (`B = 5..8`, High Concurrency):** Dispatches Apple M4 Pro hardware **`8×8` `simdgroup_matrix` MMA** kernels (`qmv4_mma_{bf16,f16}_batch`, `qmv4_swiglu_mma_batch`, `qmv4_lm_head_mma_batch`) with bank-conflict-free `sh_w[32][72]` SRAM padding and 64-bit `uint2` coalesced loads — using only 2–4 FP32 accumulator registers per thread for all 8 sub-agents combined so step time stays flat from `B = 5` (`22.45 ms`) to `B = 8` (`23.65 ms`).
4. **Heterogeneous Per-Slot State (`SubAgentSlotMeta`):** Batched GDN prep/recurrence and FlashDecoding Ring-SDPA (`BF16` & `Q8`) index each sub-agent's independent GDN slot, KV offset, KV budget, active length, ring pointer, and RoPE position in a single dispatch.

**Exact Parity Verification (32 real `Qwen3.5-4B` layers, 6 heterogeneous sub-agents exercising ALL 3 routes dynamically: `B=6 mma -> B=5 mma -> B=4..2 small -> B=1 single -> B=6 mma` with active mixed ring-wrapping `evictions=[0,10,0,8,5,0]`):**
- `bf16/fp32`: **`120 / 120` exact greedy tokens matched** solo `B = 1` runs.
- `q8/fp16`: **`120 / 120` exact greedy tokens matched** solo `B = 1` runs.

![Phase 3 3-Regime SubAgentRouter Scaling](../../experiments/metal_kernels/results/phase3_subagents_scaling.png)

**Measured Scaling (`Qwen3.5-4B-MLX-4bit` `mmap`, `q8` KV, `fp16` GDN, `experiments/metal_kernels/benchmark_subagents.py` -> `results/phase3_subagents_summary.json`):**

| Scenario & Active Sub-Agents (`B`) | Route Selected | Step Time (ms) | Per-Agent (tok/s) | Aggregate (tok/s) | Speedup vs `B=1` | Dirty `ri_phys_footprint` | 50-Step Churn |
|---|---|---:|---:|---:|---:|---:|---:|
| Quiet GPU, ctx=128, `B=1` | `B=1_single_agent` | `13.14` | `76.1` | `76.1` | `1.00×` | `119.7 MiB` | `0.00 MiB` |
| Quiet GPU, ctx=128, `B=2` | `B=2_small_batch` | **`12.85`** | **`77.8`** | **`155.7`** | **`2.05×`** | `151.0 MiB` | `0.00 MiB` |
| Quiet GPU, ctx=128, `B=3` | `B=3_small_batch` | `15.27` | `65.5` | `196.5` | `2.58×` | `182.0 MiB` | `+0.16 MiB` |
| Quiet GPU, ctx=128, `B=4` | `B=4_small_batch` | `20.67` | `48.4` | `193.5` | `2.54×` | `212.9 MiB` | `0.00 MiB` |
| Quiet GPU, ctx=128, `B=5` | `B=5_mma_tensor` | `22.45` | `44.6` | `222.8` | `2.93×` | `244.5 MiB` | `+0.02 MiB` |
| Quiet GPU, ctx=128, `B=6` | `B=6_mma_tensor` | `23.12` | `43.3` | `259.6` | `3.41×` | `275.5 MiB` | `+0.02 MiB` |
| Quiet GPU, ctx=128, `B=8` | `B=8_mma_tensor` | **`23.65`** | **`42.3`** | **`338.3`** | **`4.45×`** | **`337.5 MiB`** | `+0.08 MiB` |
| **TinyJarvis Pool: Main@8K (`B=1`)** | `B=1_single_agent` | `14.85` | `67.3` | `67.3` | `1.00×` | `434.5 MiB` (4-slot pool) | `0.00 MiB` |
| **TinyJarvis Pool: Main@8K + 1 Sub@2K (`B=2`)** | `B=2_small_batch` | **`14.67`** | **`68.2`** | **`136.3`** | **`2.02×`** | `434.7 MiB` (4-slot pool) | `0.00 MiB` |
| **TinyJarvis Pool: Main@8K + 3 Sub@2K (`B=4`)** | `B=4_small_batch` | `23.66` | `42.3` | `169.0` | `2.51×` | `434.9 MiB` (4-slot pool) | `0.00 MiB` |
| **TinyJarvis Pool: Main@8K + 7 Sub@2K (`B=8`)** | `B=8_mma_tensor` | **`27.53`** | **`36.3`** | **`290.6`** | **`4.32×`** | **`678.3 MiB`** (8-slot pool) | `0.00 MiB` |
| **TinyJarvis Pool `B=4` + `--yield-layers 4`** | `B=4_small_batch` (8 CBs) | `24.89` | `40.2` | `160.7` | (`2.93 ms` max slice) | `434.9 MiB` | `0.00 MiB` |
| *Baseline (contended `33 W`): `llama.cpp 1.1.0` (`mmap`, `q8_0`, 8K)* | *1 agent* | *`86.85`* | *`11.5`* | *`11.5`* | *`1.00×` (LC)* | *`628.8 MiB`* | *—* |
| *Baseline (contended `33 W`): `Ollama 0.40` (FA+`q8_0`, short)* | *1 agent* | *`53.30`* | *`18.8`* | *`18.8`* | *`1.63×` (LC)* | *`4,253.5 MiB`* | *—* |
| **Contended (`~33 W` GPU): `MacMetalLLM` Main@8K (`B=1`)** | `B=1_single_agent` | `71.46` | `14.0` | `14.0` | `1.22×` (LC) | `434.9 MiB` | `0.00 MiB` |
| **Contended (`~33 W` GPU): `MacMetalLLM` Main@8K + 3 Sub@2K (`B=4`)** | `B=4_small_batch` | `115.29` | `8.7` | `34.7` | `3.02×` (LC) | `434.9 MiB` | `0.00 MiB` |
| **Contended (`~33 W` GPU): `MacMetalLLM` Main@8K + 7 Sub@2K (`B=8`)** | `B=8_mma_tensor` | `103.73` | `9.6` | **`77.1`** | **`5.51×` vs `B=1` (`6.70×` vs LC, `4.10×` vs Ollama)** | **`678.0 MiB`** | `-0.03 MiB` |

Key architectural takeaways:
- **A 2nd concurrent sub-agent is literally free (`2.02–2.05×`):** Running Main@8K + 1 Sub-Agent@2K takes `14.67 ms` vs `14.85 ms` solo (`136.3 tok/s` aggregate, `68.2 tok/s` each).
- **8 concurrent agents fit in `678 MiB` dirty RAM at `290.6 tok/s` (`4.32×` quiet, `5.51×` under heavy GPU contention):** Less than `1/6` of Ollama's single-agent dirty footprint (`4,250 MiB`), and `~1/5` of Stock MLX's single-agent footprint (`3,207 MiB`).
- **Why 3-regime routing beat a single kernel:** An `8×8` MMA tile wastes 62–75% of its columns at `B=2..3` (`21.8 ms` vs `12.85–15.27 ms` scalar), whereas scalar QMV hits a register-pressure spill cliff at `B=8` (`53.8 ms` vs `23.65 ms` MMA). Routing `B=1` → fused scalar, `B=2..4` → register weight-share, and `B=5..8` → hardware `simdgroup_matrix` captures the Pareto frontier at every concurrency level.

## Related

- [Custom Metal kernel profiling & prototyping (Phases 1 & 2)](metal-kernels-phase1-2.md)
- [Inference runtime](../design/inference-runtime.md)
- [Adaptive compute](../design/adaptive-compute.md)
- [Pressure response](../design/pressure-response.md)
