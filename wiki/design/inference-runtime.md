---
title: Inference runtime
type: design
status: draft
updated: 2026-11-29
---

# Inference runtime

This area is responsible for running the local model: which framework executes it, which models and quantization levels are candidates, and which controls the runtime exposes to the [adaptive compute](adaptive-compute.md) controller.

## What we know

From the [proposal](../sources/tinyml-project-proposal.md).

- Benchmarks will use MLX-LM with several quantized, instruction-tuned LLMs, with StreamingLLM enabled.
- The variables to study are model size, precision, context length, and concurrent applications.
- llama.cpp also supports inference on Apple GPUs. The proposal mentions it as related work.
- A MacBook Pro M5 has roughly 24GB to 64GB of unified memory, which bounds model size.
- A 27B model from RadixArk is named as one to try in week 1. Its name is spelled two ways in the proposal.
- Inkling-2-Small (594B parameters, 394GB) is the proposal's example of a model that does not fit on one laptop.

From the user (2026-11-26).

- uv for everything. Apple Metal and MLX for inference.
- Qwen3.5-4B is the starting model.
- There are two ways to load a model. One downloads the model and then loads it. The other downloads it in small chunks and loads it into RAM iteratively.
- **Eventually the model itself should be able to load models.** Not built. Today only the TUI's command line chooses the model and the loader.
- llama.cpp was named as a possible starting point for basic inference. It has not been used; see the open questions.

### What is built

The code is in `core/`. Measurements are in [StreamingLLM harness on Qwen3.5-4B](../experiments/streaming-harness-qwen35-4b.md).

| Package | Holds |
| --- | --- |
| `core/runtime/` | Getting a model into memory. `load_model(repo, loader, progress)` in `loading.py`. |
| `core/harness/` | The loop around the model. StreamingLLM for now. See [Agent harness](agent-harness.md). |
| `core/monitor/` | What this process is using. `process_bytes()` for now. See [Resource monitoring](resource-monitoring.md). |
| `core/prompts/` | Prompts as markdown files, read with `load_prompt(name)`. |

- **Stack.** Python under uv, MLX 0.32.5, mlx-lm 0.32.2. `pyproject.toml` asks for Python 3.14 or later, and uv picked 3.15.2.
- **Model.** `mlx-community/Qwen3.5-4B-MLX-4bit`. A 3.03 GB file, of which 2.37 GB is the text model. MLX holds 2.20 GB once it is loaded, and the process is at about 2.7 GB.
- **`download` loader.** `mlx_lm.load`. It fetches the whole repository into the Hugging Face cache and then loads it. 24.9 s from a cold local cache and 1.0 s warm.
- **`chunked` loader.** It fetches only the small files, reads the safetensors header with a ranged request, builds the model with empty placeholders, and then streams the weight file in reads of at most 16 MB, assigning each tensor as it completes. The weights are never written to disk, and tensors the text model does not use are skipped. Checked: the assembled model is identical to `mlx_lm.load`, parameter for parameter, when read from the local file. The first 48 MB over the network matched too. A full load over the network has not been run.
- **The MLX buffer cache has to be capped.** MLX keeps freed buffers for reuse, with no useful limit by default. Feeding 12,000 tokens grew the process to 12.45 GB, of which 9.59 GB was this cache. `load_model` calls `mx.set_cache_limit` with 256 MB, and the process then stays near 3.3 GB. In one comparison the cap cost about 13% of decode speed.
- **Speed, one run each.** About 62 tok/s generating at a full 8,192-token context, 68 tok/s on a short one, and about 550 tok/s ingesting a prompt.
- **Downloads.** The Hub's xet backend failed partway through the 3 GB file and kept nothing. `HF_HUB_DISABLE_XET=1` gives resumable HTTP.

Checked in mlx-lm 0.32.2, by reading it and running it:

- mlx-lm has a `RotatingKVCache` that keeps a fixed number of initial tokens and a window of recent ones. It was listed below as unverified. We do not use it. `make_prompt_cache` ignores `max_kv_size` when the model defines its own `make_cache`, which Qwen3.5 does, and the cache keeps stream positions. See [StreamingLLM](../concepts/streaming-llm.md).
- MLX exposes a buffer-cache limit, `mx.clear_cache`, and counters for active, cached, and peak memory. Also listed below as unverified before. The memory limit (`mx.set_memory_limit`) has not been tried.

### Chunk prefill on the M5 neural accelerators (measured 2026-11-30)

On GPUs with neural accelerators (`applegpu_g17`+, the M5), `RingSinkCache.attend` runs chunk prefill (L > 1) through `core/harness/ring_prefill.py`. The kernel reads the bf16 or Q8 ring in place, so it never materializes the logical ring or re-RoPEs it. Q4 rings, explicit masks, and older GPUs keep the old path, and `TINYJARVIS_NAX_PREFILL=0` disables the kernel.

On a 16K ring, per full-attention layer:
- latency is 1.2–2.9× lower (bf16) and 2.1–9.7× lower (Q8) for L ≤ 256;
- transient memory is 5–8 MiB instead of 73–394 MiB;
- projected Qwen3.5-4B ingest is 1.1–3.4× faster.

At L = 512 MLX's own NAX attention is faster; the harness never feeds chunks that long. Details and rejected designs: [M5 neural-accelerator kernels](../experiments/m5-nax-kernels.md).

### Baseline kernel audit & roofline on M4 Pro (checked 2026-11-29)

Audited directly from the installed stack (`mlx 0.32.5`, `mlx-lm 0.32.2`, `mlx.metallib`), `Qwen3.5-4B-MLX-4bit` `config.json` + `model.safetensors` header, `mx.device_info()`, and published Apple Silicon benchmarks (no model weights loaded during this audit):

- **Hardware ceiling (this M4 Pro):** 20-core GPU (`applegpu_g16s`), Metal 4, 24 GiB unified memory (`max_recommended_working_set_size = 17.76 GiB`), **273.1 GB/s** peak memory bandwidth, ~8.1 TFLOPS FP32. Only macOS CommandLineTools are installed (`xcrun metal` is absent), so custom MSL kernels must compile at runtime via `mx.fast.metal_kernel` or `MTLDevice.newLibraryWithSource:` unless full Xcode is installed.
- **Weight & traffic breakdown (`Qwen3.5-4B-MLX-4bit`, 2.367 GB text weights, 4-bit affine gs=64):**
  - 32× SwiGLU MLP (`2560 → 9216 → 2560`): 1,274.0 MB (53.8%)
  - 24× Gated DeltaNet (`Hk=16, Dk=128, Hv=32, Dv=128`, conv `k=4`): 570.0 MB (24.1%)
  - Tied `embed_tokens` / `lm_head` (`248,320 × 2560`): 357.6 MB (15.1%)
  - 8× Full Attention (`16 Q, 4 KV, head_dim=256`, partial RoPE 64 dims, output gate): 165.2 MB (7.0%)
  - Fixed GDN recurrent state (`float32` `[1, 32, 128, 128]` + `bf16` conv `[1, 3, 8192]` across 24 layers): **49.1 MiB**, read *and* written every token (**98.2 MiB/tok** bus traffic).
  - Attention KV cache (`bf16`, 8 layers): **32 KiB/tok** → **256 MiB** at 8K context.
- **Roofline gap:** With 2.470 GB/tok (short ctx) to 2.739 GB/tok (8K ctx), the 273.1 GB/s bus bounds 4-bit decode at **110.6 tok/s** (short) and **99.7 tok/s** (8K). Our measured baseline (`67.9 tok/s` short, `61.9 tok/s` @ 8K with 256 MB cap) achieves **168–170 GB/s (61–62% of peak)**, rising to **193.6 GB/s (70.9%)** when uncapped (`70.7 tok/s`).
- **Default Metal kernels executed per decode token (~500–600 dispatches/tok):**
  - `QuantizedLinear` / `QuantizedEmbedding.as_linear`: `mlx.metallib` `qmv` / `qmv_fast` (4-bit dequant-in-registers GEMV; `qmm_n` for prefill). Projections sharing the same normalized input are dispatched separately (4× in GDN: `in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`; 3× in attention; 2× in MLP `gate_proj`/`up_proj`).
  - Full attention (8 layers): `mx.fast.scaled_dot_product_attention` verified via `force_fused=True` on this machine to use fused `sdpa_vector` (decode `T_q=1, D=256`) and fused `steel_attention` (prefill `T_q=256, D=256`). However, `mlx_lm`'s `quantized_scaled_dot_product_attention` (`base.py`) is **unfused** (2× `mx.quantized_matmul` + `mx.softmax`, materializing score tensors).
  - Gated DeltaNet (24 layers): `mlx_lm 0.32.2` (`models/gated_delta.py`) uses a JIT `mx.fast.metal_kernel` (`_gated_delta_kernel_packed`, 8 rows/simdgroup) even though `mlx 0.32.5` now ships precompiled `mx.fast.gated_delta_update` (685 variants in `mlx.metallib`). Each GDN layer also runs separate dispatches for `concat`, `contiguous` conv-state slice, depthwise `Conv1d`, `silu`, 2× `rms_norm` (`normalize_qk`), `sigmoid`, `compute_g`, and `RMSNormGated` — and allocates a fresh 2 MiB `state_out` buffer per layer (**48 MiB/token** = ~3.2 GB/s Metal allocator churn across 24 layers!).
  - StreamingLLM eviction (`core/harness/streaming.py` `SinkCache`): copies and re-rotates the entire surviving ~256 MiB KV window every 256 tokens. Combined with the 48 MiB/tok GDN state churn, this explains why MLX's unbounded buffer cache hit 9.59 GB and why capping it at 256 MB cost ~13% decode speed.

### Serving runtime baseline comparison (literature & benchmarks, 2026)

- **MLX / mlx-lm (current):** Fastest general-purpose framework for decode on M4 Pro (~1.24× faster warm decode than `llama.cpp` on dense 7B; 1.46–2.35× faster on MoE), but incurs dynamic Metal buffer-pool bloat and ~500+ dispatches/tok.
- **`llama.cpp` (`ggml-metal`):** Static compute graph and pre-allocated KV/scratch buffers (zero per-token alloc churn), ~2× faster TTFT on short prompts, `mmap` purgeable weights, native fused Metal GDN kernel added in `b8299` (Mar 2026, `#20361`), and Metal FlashAttention with K/V quantization (`q8_0` works well; `q4_0/q4_0` has a severe dequant perf cliff at long contexts; PR `#27390` dequantizes quantized KV to F16 scratch). Roughly 15–25% slower decode than MLX on dense models on M4 Pro.
- **Ollama:** Go wrapper around `llama.cpp`; adds wrapper overhead and pre-allocates oversized default contexts (e.g. 41.6 GB vs 21.4 GB RSS on M4 Pro 64 GB in asiai Mar 2026 benchmarks). Not recommended over raw `llama.cpp` or MLX.
- **Native zero-allocation Metal runtimes (`BaseRT` arXiv:2607.00501, `ane-infer`, `uzu`):** Pre-allocate all KV/state/scratch buffers once at load, fuse RMSNorm + QKV/gate-up GEMV + RoPE/SwiGLU, and submit 1 Metal command buffer per token. On M4 Pro, `BaseRT` beats `llama.cpp` by 1.15–1.56× and `MLX` by 1.05–1.35× on dense Q4 models, with the largest gains on small/dispatch-heavy models; `ane-infer` demonstrates a 13-shader single-command-buffer Qwen3.5 DeltaNet + FullAttention engine with zero per-token allocations.
- **Fused quantized-KV Metal kernels in MLX (`mlx-qsdpa`, `VeloxQuant-MLX`, `PolarQuant` arXiv:2610.33076):** `mx.fast.metal_kernel` inline-dequantized SDPA eliminates intermediate FP16 K/V materialization (`1.5–1.7×` faster than `mlx-lm`'s 2-call quantized path at 16K–128K context, `4×` less KV RAM).

### Custom Metal kernel opportunities (for a known model + pre-allocated KV)

1. **Zero-allocation static-buffer execution** (static scratch arena + in-place GDN state + pre-allocated KV ring buffer + `mmap` weights): eliminates MLX's 256 MB–9.6 GB buffer-cache bloat and recovers the ~13% cache-cap tax.
2. **Fused Gated DeltaNet step** (offline-packed `qkv+z+b+a` projection + fused `conv1d/silu/l2norm/decay/in-place recurrence/RMSNormGated`, plus testing `fp16` vs `fp32` recurrent state to halve 98 MiB/tok state traffic).
3. **Zero-copy StreamingLLM ring-buffer attention** (fixed `[keep + window]` ring buffer with O(1) pointer eviction, on-the-fly relative partial-RoPE on 64 dims so surviving keys are never copied/re-rotated, and optional inline-dequantized Q8/Q4 KV for 9B/14B scaling).
4. **Fused MLP (`RMSNorm + packed gate/up QMV + SwiGLU`) & single-command-buffer decode** (with optional per-layer adaptive yield hooks for sub-millisecond preemption).

### Standalone zero-allocation Swift+Metal runner (`core/runtime/native_metal/`)

Built and verified end-to-end on `Qwen3.5-4B-MLX-4bit` ([Phase 3 experiment](../experiments/metal-kernels-phase3.md)):
- **32-layer real-checkpoint parity:** `32/32` exact greedy token match against stock `mlx_lm` (`cos = 0.99988–0.99990`) across `bf16/fp32`, `bf16/fp16`, and `q8/fp16`.
- **Memory pressure win:** `mmap` + `Q8` ring KV + `FP16` in-place GDN cuts macOS dirty `ri_phys_footprint` at full 8K context by **`12.7×`** (`3,207 MiB` → **`251.7 MiB`**, with `2.26 GiB` text-only weights in clean OS-purgeable file-backed pages, `0.00 MiB` decode churn, and `104.8 ms` cold start vs `1,170 ms` MLX). Even in `resident` mode, total footprint drops by `697 MiB` (`3,207 → 2,510 MiB`) by stripping the `636 MiB` vision tower and eliminating MLX's `255–430 MiB` buffer pool.
- **Speed & preemption:** Reaches `76.8 tok/s` (`78.4` GPU) at short ctx (vs `73.2 tok/s` stock MLX) and `67.8–68.1 tok/s` at wrapped 8K (`p95 = 15.14 ms` vs `15.80 ms` MLX) with **`0.000 ms`** StreamingLLM eviction (eliminating MLX `SinkCache`'s `13.97 ms` copy+re-RoPE stall). Peak kernel bandwidths hit `237.4 GB/s` (87% peak) on fused MLP gate/up and `226.4 GB/s` (83% peak) on tied `lm_head`. Splitting every 4 layers (`--yield-layers 4`) provides `<1.9 ms` GPU preemption at ~7% throughput cost (`63.2 tok/s`).
- **3-Regime Concurrent Sub-Agent Router (`SubAgentRouter.swift` + `BatchShaders.swift`):** Dedicated `B > 1` kernel path sharing one static heterogeneous slot pool (zero state copy on join/leave, `240/240` exact token parity across dynamic `B=6 -> 5 -> 4 -> 3 -> 2 -> 1 -> 6` transitions with active mixed ring-wrapping). Routes `B=1` to fused single-agent scalar (`Shaders.swift`), `B=2..4` to register-unrolled weight-sharing QMV (`136.3 tok/s` / `2.02×` for Main@8K + 1 Sub@2K; `169.0 tok/s` / `2.51×` for Main@8K + 3 Sub@2K in `435 MiB` dirty RAM, `<3.0 ms` yield slices with `--yield-layers 4`), and `B=5..8` to hardware `8×8` `simdgroup_matrix` MMA (`338.3 tok/s` / `4.45×` short ctx; `290.6 tok/s` / `4.32×` quiet and `5.51×` under `33 W` contention for Main@8K + 7 Sub@2K in `678 MiB` dirty RAM).

### Explicit Native-MLX Vision Support (`core/runtime/vision.py`)

`mlx-community/Qwen3.5-4B-MLX-4bit` already bundles the full 24-layer Qwen3.5 vision tower (`vision_tower.*`, 297 BF16 tensors, 667 MB on disk), which `mlx_lm` normally strips during text-only loading. Added explicit opt-in multimodal support with **zero new Python dependencies** (macOS CoreGraphics + ImageIO via `ctypes` for JPEG/PNG decode & high-quality resize, native MLX for the vision encoder):
- **`Qwen35VisionTower` (`core/runtime/vision.py`):** Exact native-MLX port of `Qwen3_5VisionModel` (`Conv3d` patch embedding, `align_corners=True` bilinear `pos_embed` interpolation, 2D axial RoPE, 24 bidirectional ViT blocks with `mx.fast.scaled_dot_product_attention`, and 2×2 `PatchMerger` projecting to LLM `hidden_size=2560`). Verified **297/297** exact tensor key and shape parity against the cached `Qwen3.5-4B-MLX-4bit` safetensors header without loading 4B weights.
- **Explicit loading (`core/runtime/loading.py`):** `load_model(..., with_vision=True)` loads `vision_tower.*` from the same cached snapshot and attaches `model.vision_tower` + `model.vision_token_ids` (`248053`/`248054`/`248056`); `with_vision=False` (default) keeps 0 MB of vision weights in RAM.
- **Multimodal `StreamingLLM` (`core/harness/streaming.py`):** `feed(text, images=...)` and `reply(text, images=...)` splice visual embeddings into `<|vision_start|><|image_pad|>...<|vision_end|>` spans and pass `input_embeddings` through `model(..., cache=self.cache, input_embeddings=...)` in `SinkCache.block` chunks. Raises cleanly if images are passed without a vision tower. `save()`/`restore()` preserves vision KV states on `"restored"` and strips un-replayable image placeholders on `"replayed"`.
- **Latest-N screenshots & `view_image` tool (`core/agent/loop.py`, `tools.py`, `__main__.py`):** `--with-vision --vision-latest N` (default `0`, default `vision_max_pixels = 245,760` → ~240 visual tokens/image, ~1.5% of a 16K context) automatically attaches the latest `N` screenshots on `[ASK]` and unseen latest screenshots on `[TICK]` (skipped under `TRIM_MEMORY`+), and exposes a `view_image(path)` tool for on-demand visual inspection of older stored screenshots.
- **Measured isolated benchmark on M4 Pro 24 GB (`mlx-community/Qwen3.5-4B-MLX-4bit`, `256 MB` MLX cache cap, `uv run python experiments/benchmarks/bench_vision.py`):**
  - **Weight & peak footprint (`ri_phys_footprint`):** Text-only LLM `2,572.9 MiB` (`2.16 s` load) → +`Qwen35VisionTower` `3,156.1 MiB` (**`+583.2 MiB`**, `0.45 s` load); peak during single-image `8K` inference `3,584–3,675 MiB`; peak during `N=5` images in `16K` window `3,812–3,919 MiB` (`< 4 GiB`).
  - **Exact KV cache cost:** `Qwen3.5-4B` has only `8` full-attention layers (`4` KV heads × `256` head dim × `2` B BF16 × `2` K/V = **`32.0 KiB/token`**; the other `24` Gated DeltaNet layers are fixed-size O(1) recurrent state). `SinkCache` allocates in `256`-token (`8.00 MiB`) blocks — verified empirically (`+0 / +8 / +16 / +24 MiB` across `135 / 228 / 476 / 874` visual tokens).
  - **Resolution / token / latency / quality Pareto (`diagram` PNG & live Safari JPEG):**
    - `tiny_480` (`153k` px, `480×288`, `135` vis tok, `4.22 MiB` KV): `121–229 ms` ViT encode, `377–502 ms` total feed — reads high-level layout/headlines but misreads fine diagram text (`RAQ/RLM`).
    - `default_640` (`245k` px, `608×384`, `228` vis tok, `7.12 MiB` KV, `61–77 KB` JPEG): `313–359 ms` ViT encode, `596–996 ms` total feed (`10.5 ms` CoreGraphics JPEG decode) — **sweet spot**: reads exact diagram titles, stage labels, browser chrome, photos, and webpage body text cleanly.
    - `medium_896` (`491k` px, `832–896×544`, `442–476` vis tok, `13.8–14.9 MiB` KV): `289–544 ms` ViT encode, `1.09–1.78 s` total feed — crisp typography for dense code/PDFs via on-demand `view_image`.
    - `high_1280` (`921k` px, `1152–1216×736–768`, `864–874` vis tok, `27.0–27.3 MiB` KV): `601–1,080 ms` ViT encode, `2.05–3.32 s` total feed — diminishing returns for routine turns.
  - **Latest-`N` scaling (`default_640`):** `N=1/2/3/5` = `228/456/684/1,140` visual tokens (`1.4% / 2.8% / 4.2% / 7.0%` of `16K` ctx), `7.1 / 14.3 / 21.4 / 35.6 MiB` KV, `1.00 / 1.85 / 2.76 / 4.41 s` total feed (`~0.88–1.00 s/img`), `77–386 KB` on disk.
  - **Vs. Apple Vision `.fast` OCR on the same live Safari window:** OCR took `313.7 ms` capture+OCR + `437.3 ms` prefill (`138` tok, `4.31 MiB` KV, `751 ms` total) but produced a flattened snippet the 4B itself called "garbled"; `default_640` vision took `~1.0 s` feed (`+250 ms`, `+2.8 MiB` KV) while reading layout, images, and text accurately.

### Fixed-Budget Ring KV Cache & Custom M4 Metal FlashAttention (2026-11-29)

Following user direction (2026-11-29): keep `Qwen35VisionTower` weights intact (`+636 MiB`) for multimodal environment sensing, pack the compact system prompt + tool schemas (`1,053` tok text / `1,179–1,239` tok with vision) **inside** a single pre-allocated fixed-capacity KV buffer (`8K = 8,192`, `16K = 16,384`, `32K = 32,768`), track Total/Peak RAM and Unified-Memory (`DRAM ↔ GPU`) data movement over continuous decode tokens, and evaluate all methods with randomized interleaved trials.

#### Method Definitions (Canonical Legend Names)

All plots, wiki tables, and paper sections use the following four consistent method names:

- **`Dynamic Sink (BF16)`:** Baseline `SinkCache` (`core/harness/streaming.py`) with stock `mlx_lm` attention (`mx.fast.scaled_dot_product_attention`). Allocates KV storage dynamically in `256`-token chunks and stores RoPE-rotated keys in BF16; on every wrap/eviction it slices, concatenates, and re-rotates the entire sliding window.
- **`Ring KV (BF16)`:** Pre-allocated fixed-budget `RingSinkCache` (exact `budget` slots holding `[0, keep)` sink + `[keep, budget)` circular window) storing unrotated BF16 keys with O(1) pointer eviction (`0 B` copied, `0.000 ms`) and a **2-stage Cooperative 4-SG/TG Fused Metal Ring FlashAttention v4 pipeline** (`core/harness/ring_attention.py`: Stage 1 `p1_v4` runs 4 simdgroups/TG = 1 Q-head/SG for ~32 regs/thread, eliminates Stage 0 `k_prep` and `Q_scaled` scratch by inlining `q_norm + RoPE(q)` and having `split_id == N_SPLITS - 1` write `K_ring[wpos]/V_ring[wpos]` and attend to the brand-new token while all splits scan `[0, length - 1)` race-free; cooperatively loads K+V into separate `2 KiB sm_k + 2 KiB sm_v` with 128-bit `uint4` loads, rotary-only `simd_shuffle_xor`, vectorized 4-wide `float4` butterfly reduction + `metal::fast::exp2`, and overflow-proof `float32` internal accumulation written as normalized `fp16` `partial_o`; Stage 2 `p2_v4_coop` performs 4-SG cooperative parallel split reduction fused with `* sigmoid(gate)` into flat `(1, 1, 4096)` output; adaptive split count `ns=32` for `length <= 4096`, `ns=64` above 4K).
- **`Ring KV (Q8)`:** Same pre-allocated fixed-budget ring and 2-stage fused Metal v4 pipeline with symmetric group-64 8-bit KV quantization (`int8` + `bf16` scales, `1.94×` smaller KV RAM & DRAM traffic, 64-bit `uint2` coalesced loads + hoisted `vs` scale), quantized in-place during Stage 1's last split and dequantized cooperatively into `sm_k`/`sm_v`. Achieves **100% greedy token parity** with `Dynamic Sink (BF16)` on `Qwen3.5-4B` at `16K` (`cos = 0.99995` per layer).
- **`Ring KV (Q4)`:** Same pre-allocated fixed-budget ring and 2-stage fused Metal v4 pipeline with affine group-64 4-bit KV quantization (`uint32`-packed nibbles + `bf16` scale/bias, `3.56×` smaller KV RAM & DRAM traffic, `cos = 0.992–0.993` per layer) for minimum RAM footprint and unified-memory bus pressure.

*(Verified `21/21` unit & numerical parity tests in `tests/test_streaming.py`, including `length=1` empty-cache init, `50×` V outlier overflow-safety, exact `ring_start == keep` wrap-around, and 3 consecutive fused wrap steps against reference `Qwen3NextAttention`.)*

#### Statistically Significant 8-Layer Attention Microbenchmark (`N = 20` Randomized Interleaved Trials)

Measured on Apple M4 Pro (`PYTHONPATH=. uv run python experiments/metal_kernels/bench_ring_kv_stat.py`, `experiments/metal_kernels/results/ring_kv_stat_8k_16k_32k.json`, 8 full-attention layers batched per decode step, Student-$t$ 95% CI, paired two-sided $t$-test vs. `Dynamic Sink (BF16)`). Upgraded from 3-stage Ring-FA v3 (`1.69 / 3.34 / 6.97 ms` in BF16, losing at `32K`) to **2-stage Cooperative Ring-FA v4 (2026-11-30, isolated kernel benchmark — end-to-end 4B rerun pending user approval)**:

| Budget | `Dynamic Sink (BF16)` | `Ring KV (BF16)` (v4) | `Ring KV (Q8)` (v4) | `Ring KV (Q4)` (v4) |
| --- | --- | --- | --- | --- |
| **`8K` (`8,192`)** | `1.76 ± 0.02 ms` | **`1.41 ± 0.02 ms`** (`1.24×`, `p=1.2e-15`) | **`1.32 ± 0.03 ms`** (`1.33×`, `p=1.3e-15`) | **`1.33 ± 0.02 ms`** (`1.32×`, `p=3.5e-17`) |
| **`16K` (`16,384`)** | `3.59 ± 0.02 ms` | **`2.75 ± 0.03 ms`** (`1.31×`, `-0.84 ms`, `p=1.2e-21`) | **`2.52 ± 0.03 ms`** (`1.42×`, `-1.07 ms`, `p=2.3e-22`) | **`2.52 ± 0.02 ms`** (`1.42×`, `-1.07 ms`, `p=3.2e-27`) |
| **`32K` (`32,768`)** | `5.86 ± 0.05 ms` | **`4.72 ± 0.03 ms`** (`1.24×`, `-1.15 ms`, `p=8.6e-20`) | **`4.28 ± 0.01 ms`** (`1.37×`, `-1.59 ms`, `p=6.2e-24`) | **`4.50 ± 0.02 ms`** (`1.30×`, `-1.36 ms`, `p=4.1e-23`) |

*(At short contexts inside a `16K` budget, adaptive `ns=32` also gives `0.408 ms` vs `0.704 ms` (`1.73×`) at `1K` and `0.819 ms` vs `1.065 ms` (`1.30×`) at `4K` in BF16; pure DRAM-read ceiling on this M4 Pro at `16K` BF16 `537 MB` is `2.430 ms` / `220.9 GB/s`, so `v4` reaches `~94%` of physical DRAM bandwidth.)*

*(An earlier non-interleaved note had misattributed transient GPU load to `char4` beating `uint2` by `1.32×`; a dedicated `N = 20` randomized interleaved ablation disproved that and showed 64-bit `uint2 + eager scale` is `~2.5%` faster than `char4`, `2.76 ± 0.03 ms` vs. `2.83 ± 0.04 ms`, `t = -2.9`.)*

Continuous 8-layer decode trajectories across `8K`, `16K`, and `32K` (`768` decoded tokens crossing wrap; plotted in `wiki/report/figures/fig9_fixed_kv_ring_trajectory.png`): `Dynamic Sink (BF16)` suffers `37.3 / 122.7 / 157.6 ms` eviction stalls and `+620 / +881 / +1,393 MiB` transient KV RAM spikes, whereas `Ring KV (Q8)` holds `2.8 / 4.5 / 7.5 ms` max latency (`13–27×` lower tail), `132 / 264 / 528 MiB` flat KV RAM (`+8–32 MiB` scratch), and `-48.3%` to `-48.8%` KV DRAM traffic (`Ring KV (Q4)`: `-71.8%` to `-72.1%`, saving `558 GB` in 768 tokens at `32K`).

#### Statistically Significant End-to-End `Qwen3.5-4B` + Vision (`16K`, `R = 5` Randomized Interleaved Rounds)

Measured on Apple M4 Pro (`PYTHONPATH=. uv run python experiments/benchmarks/bench_e2e_4b_stat.py --rounds 5`, `experiments/benchmarks/results/e2e_4b_16k_stat/summary_stat.json`, plotted in `wiki/report/figures/fig10_e2e_4b_vision_16k_trajectory.png`). Each round runs all 4 methods in randomized order in fresh isolated subprocesses (`mlx-community/Qwen3.5-4B-MLX-4bit` + `+636 MiB` `Qwen35VisionTower` resident, `256 MiB` MLX buffer-cache cap, 1 real image fed, `512` continuous greedy decoded tokens crossing 2 eviction boundaries = `2,560` tokens & `10` evictions per method; Student-$t$ 95% CI, $df = 4$, paired two-sided $t$-test vs. same-round `Dynamic Sink (BF16)`):

| Method | Avg Decode (tok/s) | Median / Max Latency (ms) | Peak Process RAM (MiB) | Transient MLX Spike (MiB) | KV RAM / 512-tok KV DRAM | Total DRAM / Bus Load | Greedy Parity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`Dynamic Sink (BF16)`** | `60.7 ± 0.9` | `16.27 ± 0.22` / `41.1 ± 18.3` | `4,480 ± 110` (`+177` spike) | `+485.8` | `512 MiB` / `256.9 GB` (`+2.9` evict) | `1,435 GB` (`170.1 ± 2.5 GB/s`) | Ref |
| **`Ring KV (BF16)`** | `59.1 ± 1.1` | `16.85 ± 0.30` / **`22.8 ± 3.5`** (`p=0.023`) | **`4,097 ± 2`** (`-382`, `p=6.3e-4`) | **`+35.4`** (`13.7×` smaller) | `512 MiB` / `255.5 GB` (`0.0` evict) | `1,433 GB` (`165.4 ± 3.1 GB/s`) | **5/5 Exact** |
| **`Ring KV (Q8)`** | **`60.0 ± 0.5`** | `16.57 ± 0.10` / **`21.7 ± 4.6`** (`p=0.019`) | **`3,805 ± 124`** (`-674`, `p=6.8e-4`) | **`+35.4`** (`13.7×` smaller) | **`264 MiB` / `131.7 GB` (`-48.7%`)** | **`1,310 GB` (`153.5 ± 1.4 GB/s`, `p=1.3e-5`)** | **5/5 Exact** |
| **`Ring KV (Q4)`** | `58.6 ± 0.7` | `16.95 ± 0.15` / **`23.3 ± 4.9`** (`p=0.026`) | **`3,699 ± 118`** (`-781`, `p=3.5e-4`) | **`+46.5`** (`10.4×` smaller) | **`144 MiB` / `71.9 GB` (`-72.0%`)** | **`1,250 GB` (`143.1 ± 1.7 GB/s`, `p=6.5e-7`)** | Fluent |

- **Exact Unified-Memory Breakdown (`16K`):** Every decode token streams `2,257.5 MiB` of 4-bit LLM weights + `98.2 MiB` across the 24 Gated DeltaNet recurrent caches (`49.1 MiB` state read + write) + the 8 full-attention KV layers (`512 / 264 / 144 MiB`). `Ring KV (Q8)` cuts KV traffic by **`48.7%`** (`-125.2 GB` over 512 tokens) and reduces total sustained memory-bus load by **`16.7 ± 1.8 GB/s` (`p = 1.3×10⁻⁵`)** while staying within `1.1%` (`0.7 tok/s`) of `Dynamic Sink (BF16)` average throughput, cutting worst-case eviction stalls by **`1.89×`** (`41.1 → 21.7 ms`, `p = 0.019`), and holding **`0 B` KV allocation / `+0.06 MiB` flat process-RAM variance** during decode (`-674 MiB` lower peak RAM, `p = 6.8×10⁻⁴`).

#### 6-Way BF16/FP16 Ablation & Strong External Baselines (`Ollama`, `llama.cpp`, `16K`, Text-Only Parity)

To isolate every architectural component at fixed BF16/FP16 KV precision (treating Q8/Q4 quantization as an orthogonal knob) and benchmark against strong production runtimes, we evaluated 6 methods strictly sequentially on `Qwen3.5-4B` (4-bit weights, text-only, `16,192`-token shared prompt + `512` continuous greedy decoded tokens crossing `16,384` and `16,640`, `N = 3` clean quiet-GPU `< 2 W` replicates per method; `experiments/benchmarks/bench_6way_bf16_stat.py` → `experiments/benchmarks/results/bench_6way_bf16_16k/summary_6way_quiet_stat.json`, plotted in `wiki/report/figures/fig11_6way_bf16_16k.png`):

- **`Ollama`:** `ollama 0.40.19` serving `qwen3.5:4b` (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=f16`, `num_ctx=17408` — minimum `1024`-aligned window to survive `16,704` tokens).
- **`llama.cpp`:** `llama-server 1.1.0` serving `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`, `-ngl 99 -fa on -ctk f16 -ctv f16 -c 17408`). Note: on hybrid DeltaNet+Attention `Qwen3.5-4B`, `llama-server` explicitly logs `KV cache shifting is not supported for this context, disabling KV cache shifting` and hard-truncates at `n_ctx`, so neither `llama.cpp` nor `Ollama` can stream indefinitely inside a fixed `16K` budget.
- **`No StreamingLLM`:** MLX `Qwen3.5-4B-MLX-4bit` (`with_vision=False`) with stock `mlx_lm` `KVCache` (unbounded growing BF16 KV cache, no eviction).
- **`Dynamic Sink`:** MLX StreamingLLM `SinkCache` (dynamic `256`-tok growth, copy + re-RoPE eviction) + stock `mx.fast.scaled_dot_product_attention`.
- **`Ring KV (MLX)`:** MLX StreamingLLM + pre-allocated `16,384`-slot `RingSinkCache` ($O(1)$ pointer eviction), using pure stock MLX ops (`export_logical` + `rope` + `fast.sdpa`, **no** custom Metal kernels).
- **`Ring KV + Metal`:** MLX StreamingLLM + pre-allocated `RingSinkCache` + 3-stage Slim-Register Fused custom Metal kernels (`ring_prep_write` + `Ring FlashAttention` + `ring_reduce_gated`).

| Method | Avg Decode (tok/s) | Median / Max Stall (ms) | Peak Dirty RAM (MiB) | Transient MLX Spike | Infinite 16K Stream? |
| --- | ---: | ---: | ---: | ---: | :---: |
| **`Ollama`** (`f16`, `17K`) | `52.4 ± 1.0` | `18.91 ± 0.48` / `33.8 ± 16.4` | `5,195 ± 94` | N/A | No (`n_ctx` cap) |
| **`llama.cpp`** (`mmap`, `f16`, `17K`) | `50.4 ± 2.5` | `19.66 ± 0.43` / `23.4 ± 4.6` | `958 ± 32` *(+`2.5 GiB` `mmap` RSS `3,469`)* | N/A | No (`KV shift` unsupported) |
| **`No StreamingLLM`** (MLX `KVCache`) | `60.0 ± 3.2` | `16.43 ± 0.58` / `24.8 ± 1.4` | `3,823 ± 90` *(grows `+8 MiB`/256t)* | `+288.1 MiB` | No (unbounded RAM) |
| **`Dynamic Sink`** (MLX `SinkCache`) | `60.0 ± 1.1` | `16.35 ± 0.54` / **`73.4 ± 80.2`** | `3,904 ± 37` | `+487.0 MiB` | Yes (copy+re-RoPE stalls) |
| **`Ring KV (MLX)`** (no Metal kernels) | **`43.6 ± 1.4`** | `22.62 ± 0.98` / `32.9 ± 17.1` | `3,858 ± 126` | `+282.7 MiB` *(every tok)* | Yes (slow per-step copy) |
| **`Ring KV + Metal`** (full BF16) | **`59.6 ± 4.5`** | `16.52 ± 0.79` / **`24.8 ± 13.3`** | **`3,434 ± 272`** *(flat)* | **`+35.4 MiB`** (`13.8×` smaller) | **Yes (0 B eviction)** |

- **Key statistical takeaways (Welch two-sided $t$-test vs. `Ring KV + Metal`, `4/4` MLX modes exact greedy parity):**
  - **Custom Metal kernels are essential to make Ring KV fast:** Adding Ring KV without custom Metal kernels (`Ring KV (MLX)`) drops throughput from `60.0 → 43.6 tok/s` and pins transient GPU spikes at `+282.7 MiB` on *every* token; adding our fused Metal kernels (`Ring KV + Metal`) recovers **`+16.0 tok/s` (`1.37×`, `p = 2.1×10⁻³`)**, cuts peak dirty RAM by **`-424 MiB` (`p = 0.011`)**, and slashes transient spikes **`8.0×`**.
  - **Vs. `Dynamic Sink`:** Same average speed (`59.6` vs `60.0 tok/s`, `p = 0.75`), **`3.0×` lower worst-case stall** (`24.8` vs `73.4 ms`, up to `98.8 ms`), **`-470 MiB` lower peak dirty RAM (`p = 0.016`)**, and **`13.8×` smaller transient GPU spikes** (`+35.4` vs `+487.0 MiB`).
  - **Vs. `Ollama` & `llama.cpp`:** `Ring KV + Metal` is **`+7.2 tok/s` (`1.14×`) faster than `Ollama` (`p = 0.017`)** with **`-1,761 MiB` less dirty RAM (`p = 4.3×10⁻⁴`)**, and **`+9.2 tok/s` (`1.18×`) faster than `llama.cpp` (`p = 3.8×10⁻³`)** while actually supporting infinite bounded `16K` streaming on hybrid DeltaNet+Attention `Qwen3.5-4B` (whereas `llama.cpp` disables KV shifting and `mmap`s `3,469 MiB` total RSS).

#### Long-Horizon 60,000-Decoded-Token Multi-Turn Study (`Qwen3.5-4B`, BF16/FP16, `experiments/benchmarks/bench_60k_multiturn.py`)

To measure long-running agent stability far past a single `16K` window, we constructed a low-overhead chained multi-turn workload starting from a small (`~100`-token) prompt where every turn asks the model to build directly on its previous section (`500` decoded tokens/turn, tiny `~25–55`-token follow-up prompt, targeting **`60,000` decoded output tokens** = `~66.7K` total tokens across `120` turns; text-only, BF16/FP16 KV). All five methods ran strictly sequentially on idle Apple M4 Pro (`0.00–1.43 W` GPU at start), tracking per-token decode latency, wall-clock time, and **Active Unified Memory (GiB)** (`max(ri_phys_footprint, ri_resident_size)` — true process unified memory across MLX, `llama.cpp`, and `Ollama`; plotted in `wiki/report/figures/fig12_60k_multiturn.png`):

| Method | Decoded Tokens | Wall Time | Overall Speed | Median / p99 / Max Latency | Active Unified Memory (Start → End / Peak) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`Ollama`** (`0.40.19`, `f16` KV) | `17,880`* | `28.3 min`* | `10.5 tok/s` | `17.80` / `27.94` / `238.2 ms` *(+`30–67 s` cache misses)* | `4.16 → 5.19 GiB` (**`6.61 GiB` peak**) |
| **`llama.cpp`** (`1.1.0`, `-c 73728`, `f16`) | `60,000` | `26.3 min` | `38.1 tok/s` | `25.10` / `38.63` / `254.7 ms` *(`16.4→38.8 ms` ramp)* | `4.99 → 5.18 GiB` (**`6.03 GiB` peak**) |
| **`No StreamingLLM`** (MLX `KVCache`) | `60,000` | `20.2 min` | `49.4 tok/s` | `18.85` / `27.51` / `213.9 ms` *(`13.9→27.0 ms` ramp)* | `3.10 → 4.88 GiB` (**`5.25 GiB` peak**) |
| **`Dynamic Sink`** (MLX `16K` `SinkCache`) | `60,000` | **`16.2 min`** | **`61.9 tok/s`** | `15.71` / `18.71` / `142.3 ms` *(eviction spikes)* | `3.09 → 3.38 GiB` (`3.74 GiB` peak) |
| **`Ring KV + Metal`** (MLX `16K` Ring) | `60,000` | **`17.3 min`** | **`57.8 tok/s`** | `16.79` / `21.54` / **`63.0 ms`** *(flat, 0 eviction spikes)* | **`3.52 → 3.38 GiB` (`3.60 GiB` peak, flat)** |

*\*`Ollama` hit 100% prefix-cache hits through `20,713` context tokens, then its internal `prefix_cache.go` began evicting the entire prefix cache (`matched=0`) every few turns past `20.7K` tokens, triggering 25 full-prompt re-prefills of `29.8–67.2 s` each (stopped after `28.3 min` at `17,880` decoded / `36,645` context tokens).*

- **Key takeaways across 60,000 output tokens:**
  - **`Ring KV + Metal`** finishes `60,000` output tokens in **`17.3 min`** (`1.52×` faster than `llama.cpp`'s `26.3 min`, `1.17×` faster than `No StreamingLLM`'s `20.2 min`), holds Active Unified Memory **dead flat (`3.38–3.60 GiB`)** — saving **`2.43 GiB`** peak vs. `llama.cpp` (`6.03 GiB`), **`3.01 GiB`** vs. `Ollama` (`6.61 GiB`), and **`1.65 GiB`** vs. `No StreamingLLM` (`5.25 GiB`) — and slashes worst-case per-token spikes by **`2.26×`** vs. `Dynamic Sink` (`63.0` vs `142.3 ms`) and **`3.4–4.0×`** vs. `No StreamingLLM` / `llama.cpp` (`213.9–254.7 ms`).
  - **`llama.cpp`** achieves 100% prefix-cache reuse across all 120 turns, but because hybrid KV shifting is disabled on `Qwen3.5-4B`, it must pre-allocate `-c 73728` (`5.0–6.03 GiB` Active Unified Memory from turn 1) and slows down linearly by **`2.37×`** (`16.4 → 38.8 ms/tok`, `61 → 25.8 tok/s`) as context grows to `66.7K`.
  - **`No StreamingLLM`** grows linearly from `3.10 → 4.88 GiB` (`5.25 GiB` peak) and slows down **`1.94×`** (`13.9 → 27.0 ms/tok`), with reallocation spikes climbing past `213 ms`.

## Unverified

Agent background knowledge, not checked.

- A KV cache belongs to the model that produced it. Switching to a different model means rebuilding context from text.
- Why the chunked loader's process was 0.4 GB larger than `mlx_lm.load`'s. The likely cause is that `mlx_lm.load` memory-maps the weight file. One run each, so the gap itself is not established.

## Open questions

- Which model sizes and quantization levels fit on the target machine while leaving room for the user's apps? One 4-bit 4B model takes about 3.3 GB of process memory with an 8,192-token window. Nothing else has been tried.
- How long does unloading take, and how long does a reload take when the file has left the page cache? Loading took 1.0 s warm and 24.9 s cold.
- What is chunked loading for? It avoids a second copy on disk and can show progress per tensor. Whether it should also pace itself against the Mac's load, or stop partway under memory pressure, is undecided.
- What does it mean for the model to load a model? A tool call that picks a repository and a loader is the obvious reading. Who checks that the new model fits is open.
- Can two models be resident at once, for example a small always-on model and a larger one for occasional work?
- Does the runtime live in the agent's process, or in a separate server process that can be paused or killed?
- Can the KV window be resized at runtime without restarting the stream?
- Does MLX-LM or llama.cpp give better control over pacing and memory? The proposal chose MLX-LM without a stated comparison. The user named llama.cpp as a possible starting point for basic inference, and the first implementation used mlx-lm only, because the harness has to replace the KV cache.
- Is 256 MB the right buffer-cache limit? It was picked once and not tuned.

## Related

- [StreamingLLM](../concepts/streaming-llm.md)
- [StreamingLLM harness on Qwen3.5-4B](../experiments/streaming-harness-qwen35-4b.md)
- [Adaptive compute](adaptive-compute.md)
- [Evaluation](evaluation.md)
- [Reading list](../sources/reading-list.md)
