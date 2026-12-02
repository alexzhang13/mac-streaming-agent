---
title: Custom Metal kernel profiling & prototyping (Phases 1 & 2) on M4 Pro
type: experiment
status: draft
updated: 2026-11-29
---

# Custom Metal kernel profiling & prototyping (Phases 1 & 2) on M4 Pro

Low-RAM single-layer hotspot profiling (Phase 1) and custom Metal shader prototyping via `mx.fast.metal_kernel` (Phase 2) targeting `Qwen3.5-4B-MLX-4bit` (`mlx 0.32.5`, `mlx-lm 0.32.2`) on this M4 Pro. Every run instantiated one layer at a time (`< 510 MB` peak footprint, zero full-model loads) so it remained safe under macOS Memory Pressure 2.

## Setup

- **Machine:** Apple M4 Pro (`applegpu_g16s`), 14-core CPU (10P + 4E), 20-core GPU, Metal 4, 24 GiB unified memory, 273.1 GB/s peak bandwidth, AC power (`powermode 2`).
- **Software:** macOS 26.5.2, Python 3.15.2 under `uv`, MLX 0.32.5, `mlx-lm` 0.32.2.
- **Model shapes:** Exact `Qwen3.5-4B-MLX-4bit` config (`H=2560, I=9216, V=248320`, 4-bit affine `group_size=64`, `bfloat16` activations/scales/biases, 24 Gated DeltaNet layers `Hk=16, Dk=128, Hv=32, Dv=128, conv_k=4`, 8 FullAttention layers `Hq=16, Hkv=4, D=256`, partial NeoX RoPE 64 dims `base=1e7`).
- **Scripts & Commands:**
  - `PYTHONPATH=. uv run python experiments/metal_kernels/profile_ops.py` → `experiments/metal_kernels/results/phase1_op_profile.json`
  - `PYTHONPATH=. uv run python experiments/metal_kernels/ring_sdpa.py`
  - `PYTHONPATH=. uv run python experiments/metal_kernels/fused_gdn.py`
  - `PYTHONPATH=. uv run python experiments/metal_kernels/fused_mlp.py`

## Phase 1: Quiet-GPU Single-Layer Hotspot Profile

Single-layer sequential-chain timings (`profile_ops.py`) on a quiet GPU matched the real full-model measurements (`15.1 ms` @ 2K, `16.1 ms` @ 8K) within ~9%:

| Block | Count | Per-Layer Baseline | Projected Total | Share @ 8K | Key Finding |
| --- | ---: | ---: | ---: | ---: | --- |
| **SwiGLU MLP + Norm + Res** | 32× | `217.5–247.8 us` | `6.96–7.93 ms` | **39.6%** | 6 dispatches/layer (`rms_norm`, `gate`, `up`, `swiglu`, `down`, `res_add`); `~161–183 GB/s` |
| **GatedDeltaNet** | 24× | `270.3 us` | `6.49 ms` | **36.9%** | `mx.fast.gated_delta_update` is bit-identical (`0.00e+00`) to `mlx_lm`'s Python kernel; packed `in_proj` + native GDN already cut layer time `1.45×` (`186.5 us`) |
| **FullAttention @ 8K** | 8× | `310.8 us` (`215.5–292 us` SDPA) | `2.49 ms` (`1.47 ms` @ 2K) | **14.1%** | `mlx_lm`'s unfused Q8/Q4 SDPA is *slower* than `bf16`; `SinkCache.evict_for_space(256)` stalls **`4.97 ms`** across 8 layers (`621 us/lyr`) while copying 256 MiB |
| **Tied LM Head** | 1× | `1,639.0 us` | `1.64 ms` | **9.3%** | `357.6 MB` @ **`218.2 GB/s`** (80.0% of 273.1 GB/s peak) |
| **Sum @ 2K / @ 8K** | 32L | — | **`16.56 ms` / `17.57 ms`** | 100% | Real full-model measured: `15.1 ms` (66.4 tok/s) / `16.1 ms` (61.9 tok/s) |

*(Note: an intermediate run while another foreground process held the GPU at 99.8% / 36.4 W confirmed live via `core.monitor.sensors.SensorMonitor` showed the exact GPU contention behavior characterized in [Comprehensive adaptive LLM study on M4 Pro](m4-pro-adaptive-llm-study.md); all numbers above were re-measured on a quiet GPU.)*

## Phase 2: Verified Custom Metal Kernels (`mx.fast.metal_kernel`)

### Kernel 1: Fused StreamingLLM Ring-Buffer GQA-4 Attention (`experiments/metal_kernels/ring_sdpa.py`)

Pre-allocated ring buffer `[1, 4, 8192, 256]` storing **unrotated** keys. Eviction is O(1) scalar pointer increment (**0.000 ms, 0 B copied, 0 RoPE drift**). Occupancy-tuned v3 design: 2 Q heads per 32-lane simdgroup (~48 regs/thread), contiguous 8-element/lane vectorized loads (`bfloat4` / `char4` / 32-bit packed `uint32` Q4), on-the-fly NeoX partial RoPE on dims `[0..63]` via 1-cycle `simd_shuffle_xor(k, 4)`, branchless ring wrap, and 1-`exp2` fast online softmax.

Measured @ 8K wrapped ring (`length=8192, ring_start=5131, keep=11`, 8-layer pipelined median):

| Kernel | 8-Layer 8K KV RAM | Latency / Layer | 8 Layers Total | vs. MLX `bf16` | vs. `mlx_lm` Quant | Max / Mean Err vs. Ref |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MLX `fast.sdpa` (`bf16` baseline) | `256.0 MiB` | `215.5 us` | `1.72 ms` | `1.00×` | — | reference |
| `mlx_lm` unfused Q8 SDPA | `~142 MiB` | `262.7 us` | `2.10 ms` | `0.82×` | `1.00×` | — |
| `mlx_lm` unfused Q4 SDPA | `~75 MiB` | `286.7 us` | `2.29 ms` | `0.75×` | `1.00×` | — |
| **Custom `ring_sdpa_bf16` (32 splits)** | `256.0 MiB` | **`203.2 us`** | **`1.63 ms`** | **`1.06×`** | — | `0.00024 / 0.000027` |
| **Custom `ring_sdpa_q8` (32 splits)** | **`132.0 MiB` (1.94× smaller)** | **`209.2 us`** | **`1.67 ms`** | **`1.03×`** | **`1.26×`** | `0.00058 / 0.000135` |
| **Custom `ring_sdpa_q4` (64 splits)** | **`72.0 MiB` (3.56× smaller)** | **`208.1 us`** | **`1.67 ms`** | **`1.04×`** | **`1.38×`** | `0.01115 / 0.001939` |

### Kernel 2: Fused Gated DeltaNet Decode (`experiments/metal_kernels/fused_gdn.py`)

> **Correction (2026-11-30):** `fused_gdn.py` builds `GatedDeltaNet` without `.eval()`, so its "stock" baseline runs mlx-lm's training-mode path (`use_kernel=not self.training`). On the M5 the speedup falls from 1.44–1.51x to 1.07–1.11x once the baseline is in eval mode. The 1.70x below likely carries the same inflation; see [M5 neural-accelerator kernels](m5-nax-kernels.md).

Replaces ~13 separate MLX ops per GDN layer with offline-packed 4→1 `in_proj` + two custom Metal kernels:
1. `fused_gdn_prep`: `conv_state` shift + depthwise `Conv1d(k=4)` + `SiLU` + in-register `normalize_qk` (`simd_sum`) + `beta`/`g` gates in **1 dispatch**.
2. `fused_gdn_step_norm`: GDN single-token recurrence fused directly with `RMSNormGated(out, z)` in threadgroup SRAM (512 B) in **1 dispatch**, supporting both `fp32` and `fp16` state storage with `fp32` register math.

Measured (12-layer sequential chain median):

| Variant | Per-Layer | 24 Layers Total | Speedup | 24-Layer State RAM (Bus/tok) | Out Max / Mean Err | State Mean Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock `mlx_lm` GatedDeltaNet (`fp32`) | `269.9 us` | `6.48 ms` | `1.00×` | `49.1 MiB` (`98.2 MiB/tok`) | reference | reference |
| **Custom Fused GDN (`fp32` state)** | **`158.6 us`** | **`3.81 ms`** | **`1.70×`** | `49.1 MiB` (`98.2 MiB/tok`) | `0.00195 / 0.000381` | `0.000012` |
| **Custom Fused GDN (`fp16` state)** | **`157.5 us`** | **`3.78 ms`** | **`1.71×`** | **`24.5 MiB` (`49.1 MiB/tok`)** | `0.00195 / 0.000375` | `0.000012` |

### Kernel 3: Native 4-Bit Affine QMV + Fused RMSNorm-Gate-Up-SwiGLU & Down+Residual (`experiments/metal_kernels/fused_mlp.py`)

Reads the exact `Qwen3.5-4B-MLX-4bit` packed `uint32` weights + `bf16` scales/biases directly (zero weight conversion). Replaces 6 MLX dispatches per MLP (`rms_norm`, `gate_proj`, `up_proj`, `swiglu`, `down_proj`, `res_add`) with **2 Metal dispatches**:
1. `fused_rmsnorm_qmv4_swiglu`: cooperative `RMSNorm` into 10 KB threadgroup SRAM + shared-activation `gate/up` 4-bit GEMV using `s * sum(q*x) + b * sum(x)` factoring + inline `SiLU(gate)*up`.
2. `fused_qmv4_residual`: general 4-bit affine GEMV + fused residual add.

Measured (16-layer sequential chain median, `39.8 MB/layer`):

| Variant | Dispatches / Layer | Per-Layer | 32 Layers Total | Effective BW | Speedup | Max / Mean Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock MLX SwiGLU MLP | 6 | `247.8 us` | `7.93 ms` | `160.7 GB/s` | `1.00×` | reference |
| **Custom Fused Metal MLP** | **2** | **`207.8 us`** | **`6.65 ms`** | **`191.6 GB/s`** | **`1.19×`** | `0.01562 / 0.000448` |

## Combined Projected Gain & Next Step (Phase 3)

Summing all three verified custom kernels on Qwen3.5-4B @ 8K context:
- **Latency:** `~17.8 ms` → **`~13.7 ms`** (`−4.1 ms/tok`, **~1.30× faster** even inside MLX, plus **0.000 ms** eviction instead of `4.97 ms`).
- **Memory:** `−124` to `−184 MiB` KV (`Q8`/`Q4` ring buffer), `−24.6 MiB` GDN state (`fp16`), and zero eviction copies.
- **Phase 3 (Native Zero-Allocation Metal Runner):** Moving these exact verified `.metal` shaders into a standalone Swift/ObjC++ Metal runner with `mmap` safetensors (`newBufferWithBytesNoCopy`), one static scratch arena, in-place GDN state + ring-KV mutation, and 1 Metal command buffer per token removes MLX's remaining `256 MB–1.6 GB` buffer cache & `48 MiB/tok` `state_out` allocator churn (~80–85+ tok/s at ~2.45–2.6 GB flat RSS) and enables sub-layer (<0.5 ms) adaptive GPU yielding.

## Related

- [Inference runtime](../design/inference-runtime.md)
- [StreamingLLM harness on Qwen3.5-4B](streaming-harness-qwen35-4b.md)
- [Comprehensive adaptive LLM study on M4 Pro](m4-pro-adaptive-llm-study.md)
