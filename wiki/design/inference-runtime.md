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
