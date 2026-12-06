---
title: M5 neural-accelerator kernels for ring-buffer chunk prefill
type: experiment
status: draft
updated: 2026-11-30
---

# M5 neural-accelerator kernels for ring-buffer chunk prefill

Custom Metal kernels that use the GPU neural accelerators ("NAX") of the Apple M5 for the StreamingLLM harness. The production result is `core/harness/ring_prefill.py`, used by `RingSinkCache.attend` for chunk prefill (L > 1). Development history and rejected variants are in `experiments/m5_kernels/`.

## Setup

- **Machine:** Apple M5, `Mac17,2`, `applegpu_g17g`, 10-core GPU, 32 GiB, macOS 26.7.2, on battery (Low Power Mode off). This is a different machine from the M4 Pro of the earlier kernel pages.
- **Software:** MLX 0.32.5, mlx-lm 0.32.2, Python 3.15.2 under uv. Only CommandLineTools; kernels compile at runtime through `mx.fast.metal_kernel`.
- **Model:** none loaded. Qwen3.5-4B is not in this machine's HF cache, so every number uses synthetic tensors with exact Qwen3.5-4B-MLX-4bit shapes (full attention Hq=16, Hkv=4, D=256, partial NeoX RoPE 64 dims, base 1e7; GDN layers and 4-bit affine weights at group 64 via `mlx_lm` `DecoderLayer` in eval mode). Peak process memory stayed under 0.75 GiB.
- **Ring:** 16K capacity (other capacities where stated), keep=256, filled past capacity so it is wrapped (3 physical segments).
- **Other load:** another Claude session ran `experiments.cu_demo.agent` (remote LLM API) during part of the work. Timings drifted by up to about 20% between runs, so the final numbers come from interleaved, randomized trials (attention: 21 trials × 8 calls; model: 7 trials × 4 calls), reported as medians with IQR.
- **Commands:**
  - `PYTHONPATH=. uv run python experiments/m5_kernels/bench_m5_suite.py --sections attn,ring,evo --trials 21`
  - `PYTHONPATH=. uv run python experiments/m5_kernels/bench_m5_suite.py --sections model --trials 15`
  - `uv run --with matplotlib python experiments/m5_kernels/plot_m5_suite.py` (figures 14–18, copied to `report/figures/`)
  - `PYTHONPATH=. uv run python experiments/m5_kernels/nax_dtype_peak.py`
  - Tests: `uv run pytest tests/test_ring_prefill.py` (14 pass).

## Real-model end-to-end results (Qwen3.5-4B-MLX-4bit, approved by the user 2026-12-01)

The user approved downloading `mlx-community/Qwen3.5-4B-MLX-4bit` and `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`) for these runs. (user, 2026-12-01) One model was resident at a time, under a 7 GiB process guard; peak footprint was 3.6 GiB. The eval session agreed not to overlap GPU runs during these measurements.

**Fairness protocol** (written after scrutinizing the first pass):
- Every condition gets an untimed warm-up at its chunk length. The first pass showed rep 0 slowed by one-time Metal pipeline compilation (199 vs 330 tok/s).
- ON and OFF run on the same continuing stream, interleaved in alternating order, 5 reps × 1024 tokens; medians are reported with min/max.
- The ring is full and wrapped at 16384 for every measurement.
- The stock mlx-lm baseline (bf16 `KVCache`, no ring) is rebuilt per chunk length so its timed segments span the same depths (14K–19K, centred on 16K). The first pass had measured its L=16 runs at 12K, which was unfair.
- llama.cpp: `llama-bench -d 16384 -p 1024 -b L -ub L -fa 1 -ngl 99 -r 3` with KV types f16 / q8_0 / q4_0 against our bf16 / Q8 / Q4, `-n 128` for decode, and the same 16K depth.
- Weights differ: MLX affine 4-bit g64 is about 4.5 bpw, Q4_K_M about 4.8 bpw. Both are the standard 4-bit release of the same model for each runtime.

**Ingest throughput at 16K context, tok/s** (`e2e_real_4b.py`, `e2e_llamacpp.sh`; fig19):

| KV | L | ours (ring + NAX) | ring, old prefill | llama.cpp | stock mlx-lm |
| --- | ---: | ---: | ---: | ---: | ---: |
| bf16 / f16 | 16 | **499** | 343 | 201 | 436 |
| | 64 | **902** | 767 | 495 | 885 |
| | 256 | **1019** | 919 | 750 | 977 |
| Q8 / q8_0 | 16 | **531** | 167 | 160 | — |
| | 64 | **1010** | 475 | 468 | — |
| | 256 | **1066** | 775 | 735 | — |
| Q4 / q4_0 | 16 | **519** | 285 | 150 | — |
| | 64 | **952** | 704 | 471 | — |
| | 256 | **1029** | 904 | 737 | — |

Ours is faster than llama.cpp by 2.5–3.5x at L=16, 1.8–2.2x at L=64 and 1.36–1.45x at L=256; faster than the old ring path by 1.11–3.17x; and faster than stock mlx-lm by 1.02–1.22x. Stock mlx-lm's cache grows without bound, while the ring stays at 16K. Rep spread is within about ±2%. MLX peak memory: Q8 2.57 vs 2.79 GiB (ours vs old path at L=16); bf16 at L=256, 3.28 vs 3.19 GiB, because the pre-rotated scratch and split partials outweigh the saved materialization once weights dominate.

**Decode at 16K, tok/s** (`e2e_decode.py`, 3 interleaved reps × 256 tokens; fig21): ours Q8 40.8, Q4 40.7, bf16 38.5; stock mlx-lm 38.7; llama.cpp 34.6 / 35.0 / 35.4. The decode path is the existing ring v4 kernel plus MLX GEMVs; nothing new here. A one-shot 128-token decode in the first pass (Q8 31.6, Q4 27.6) was a measurement artifact and is superseded.

**Quality** (`e2e_quality.py`; fig20). Teacher-forced over 24.6K tokens (L=256) and 18.4K tokens (L=16) of repo code plus wiki text, through a wrapped 16K ring. Four lockstep streams: ours, the old path, the old path again (determinism control), and an fp32-attention reference (materialized ring, fp32 SDPA).

| KV, L | KL(ref ‖ ours) | KL(ref ‖ old) | PPL ours / old / ref | top-1 vs ref, ours / old |
| --- | ---: | ---: | --- | --- |
| bf16, 256 | **0.0016** | 0.0021 | 3.849 / 3.851 / 3.844 | 99.12 / 99.19% |
| Q8, 256 | **0.0017** | 0.0022 | 3.861 / 3.848 / 3.851 | 99.11 / 99.10% |
| Q4, 256 | **0.0110** | 0.0127 | 3.784 / 3.771 / 3.777 | 97.14 / 96.99% |
| bf16, 16 | **0.0014** | 0.0023 | 3.903 / 3.897 / 3.899 | 99.18 / 99.12% |
| Q8, 16 | **0.0015** | 0.0027 | 3.900 / 3.888 / 3.904 | 99.08 / 99.01% |
| Q4, 16 | **0.0100** | 0.0105 | 3.862 / 3.851 / 3.850 | 97.40 / 97.29% |

The old path is exactly deterministic (control KL = 0). The NAX kernel is closer to the fp32 reference than the old path in all 6 configurations. Perplexity of both stays within ±0.42% of the reference. Greedy-continuation agreement (21–29 of 64 tokens) turned out to be an unsuitable metric: two equally valid numerical paths diverge after about 20 tokens on this copy-like text. It is kept in `e2e_real_4b.json` but not used as evidence.

## Hardware findings

- **NAX is reachable from `mx.fast.metal_kernel`:** `#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>` and `mpp::tensor_ops::matmul2d` at simdgroup scope, using cooperative tensors in MLX's `BaseNAXFrag` lane layout. int8 operands use the same layout (`nax_smoke.py`, `nax_int8_smoke.py`).
- **Register-resident MMA throughput** (`nax_dtype_peak.py`):

| Operands → accumulator | 16×32×16 | 32×32×32 |
| --- | ---: | ---: |
| fp16 × fp16 → f32 | 15.9 TFLOPS | 16.3 |
| bf16 × bf16 → f32 | 15.9 | 15.9 |
| fp16 × int8 → f32 | 15.9 | 16.3 |
| **int8 × int8 → int32** | **28.3 TOPS** | **32.3** |

- Streaming DRAM read reaches about 130 GB/s (512 MB `sum`). A single `mx.eval` sync costs about 0.5 ms.
- MLX 0.32.5 already ships NAX kernels (`qmm_t_nax`, `qmv_nax`, `gated_delta_fused_nax`, `steel_attention_nax`), so the M5 baselines below are NAX baselines. MLX's 4-bit GEMM reaches 13.4–15.5 TFLOPS at M = 64–256, about 96% of the fp16 peak.

- **No fp8 operands on NAX (checked 2026-12-02, not run).** The type table in the SDK header `MetalPerformancePrimitives.framework/Headers/MPPTensorOpsMatMul2d.h` lists `half`, `bfloat`, `float`, `int8_t`/`uint8_t` and `int4b_format`/`uint4b_format` operands. It lists no fp8 (e4m3/e5m2) type. MLX 0.32.5 has only the conversions `mx.to_fp8`/`mx.from_fp8`. On the M5, fp8 can therefore only be a storage format: it is the same bytes as int8 but must be decoded to half before the MMA, so it cannot beat the int8 paths in the table above. Native `int8_t × int4b_format → int32_t` is listed but untested here.

## The kernel (v5, production)

For a chunk of L new tokens, `RingSinkCache.attend` used to:
1. materialize the logical ring per full-attention layer: dequantize Q8 to bf16 and concatenate the wrapped segments;
2. RoPE every key again;
3. call MLX SDPA.

The fused kernel reads the ring in place:
- **Operands into NAX:**
  - bf16 rings: Q and K go straight into NAX as bf16.
  - Q8 rings: int8 K/V go straight in. Per-(key, 64-dim) key scales are applied to S, and value scales are folded into P.
- **RoPE:** only the 64 RoPE dims of K are staged, rotated at their logical position. cos/sin come from two small tables by angle addition.
- **Split-D simdgroup pairs:** a threadgroup is 4 GQA heads × 2 head-dim halves. Partial S is exchanged with the partner simdgroup in fragment order, which keeps the accumulator at 64 registers.
- **Rescaling and splits:** FA4-style lazy rescaling (only when a row max grows by more than 2^8). Flash-decoding splits plus a reduce pass when the chunk is too short to fill the GPU.
- **Ordering:** the ring-write dependency token is an input to the kernel, which removes one CPU sync per layer per chunk. Consequence: anything else that reads the ring must come after the kernel's output has been evaluated; the test documents this.

### Attention per FA layer, 16K wrapped ring (fig14)

| L | bf16: harness / MLX-ideal / ours (ms) | Q8: harness / MLX-ideal / ours (ms) | transient MiB, Q8: harness / ours |
| ---: | --- | --- | --- |
| 16 | 2.98 / 1.75 / **1.02** (2.9×) | 9.04 / 2.00 / **0.93** (9.7×) | 267 / 5 |
| 32 | 3.57 / 2.23 / **1.64** | 9.76 / 2.50 / **1.50** (6.5×) | 275 / 5 |
| 64 | 4.83 / 3.40 / **2.96** (1.6×) | 11.22 / 3.74 / **2.61** (4.3×) | 292 / 6 |
| 128 | 7.35 / 5.85 / **5.62** | 13.54 / 5.97 / **4.62** (2.9×) | 326 / 6 |
| 256 | 12.57 / 11.43 / **10.19** (1.2×) | 19.07 / 11.56 / **9.17** (2.1×) | 394 / 8 |
| 512 | 15.57 / 13.84 / 19.24 (**0.81×**) | 21.80 / 14.05 / 17.18 (1.27×) | 262 / 12 |

"MLX-ideal" is MLX's NAX SDPA on an already-rotated contiguous bf16 copy. It is a speed reference that would need an extra resident bf16 rotated cache (64 MiB per layer at 16K, about 512 MiB over 8 layers).

The fused kernel is fastest for every L ≤ 256, which covers every chunk the harness produces (`SinkCache.block = 256`). At L = 512, MLX's barrier-free NAX attention reaches about 9.7 TFLOPS and wins: the fused kernel is 0.72–0.82× of MLX-ideal, and on the bf16 ring also 0.81× of the harness. The fused kernel reaches 4.2–7.9 TFLOPS, about 26–50% of the fp16 NAX peak. Max error vs an fp32 reference is 2–4e-4, at or below the harness path.

**llama.cpp baseline (kernel level).** `llama.cpp` (commit 5b1ba66) was built from source in the session scratchpad (`cmake` via `uv run --with cmake`, Metal, tensor API detected on the M5). `tests/test-backend-ops perf -o FLASH_ATTN_EXT` was run with added Qwen3.5 shapes; no model was needed. llama.cpp gets an easier problem: contiguous KV with no ring, no re-RoPE, and a full mask. Results are in `experiments/m5_kernels/results/llamacpp_fa_m5.json`, 16K KV, ms per FA layer:

| L | llama.cpp f16 / q8_0 / q4_0 | ours bf16 / Q8 / Q4 ring |
| ---: | --- | --- |
| 16 | 3.77 / 6.14 / 7.68 | **1.02 / 0.93 / 0.95** (3.7x / 6.6x / 8.1x) |
| 64 | 4.31 / 5.01 / 4.92 | **2.96 / 2.61 / 2.74** |
| 256 | 13.72 / 14.42 / 14.32 | **10.19 / 9.17 / 10.05** |
| 512 | 27.51 / 28.35 / 28.38 | **19.24 / 17.18 / 19.25** (1.43x / 1.65x / 1.47x) |

The fused kernel is faster than llama.cpp at every chunk length, including L=512.

**Q4 ring** (added after the first suite; affine group-64 nibbles fed to NAX as int8 0..15, with key-minimum and value-minimum correction terms), 16K, ms: harness 4.53 / 6.47 / 14.48 / 17.67 vs ours **0.95 / 2.74 / 10.05 / 19.25** at L = 16 / 64 / 256 / 512. That is 4.8x / 2.4x / 1.4x / 0.92x, with 5–12 MiB transient instead of 150–282 MiB. All 20 cases of `tests/test_ring_prefill.py` pass (bf16, Q8, Q4).

The ring-capacity sweep at L=64 (fig15): 1.5–1.8× (bf16) and 3.8–4.3× (Q8) faster than the harness at every capacity from 4K to 32K. Transient memory stays at 5.6 MiB while the harness's grows to 583 MiB at 32K Q8.

### Model-level projection (fig17)

Real `mlx_lm` DecoderLayers (4-bit, eval mode), timed per layer; projected forward = 24 GDN layers + 8 FA layers + the 4-bit tied head.

| L | Q8 ring: harness → fused (tok/s) | bf16 ring: harness → fused (tok/s) |
| ---: | --- | --- |
| 1 (decode) | 42 → 42 | 39 → 38 |
| 16 | 143 → **490 (3.43×)** | 320 → **484 (1.51×)** |
| 64 | 430 → **957 (2.23×)** | 704 → **905 (1.29×)** |
| 128 | 631 → **1074 (1.70×)** | 866 → **1019 (1.18×)** |
| 256 | 802 → **1130 (1.41×)** | 978 → **1085 (1.11×)** |
| 512 | 1016 → 1112 (1.10×) | 1135 → 1065 (0.94×) |

At L=256 on the Q8 ring, the 8 FA layers drop from 193 to 101 ms per chunk. The 24 GDN layers (about 123 ms) are now the largest part; they are mostly 4-bit GEMMs already at the NAX ceiling. Per-FA-layer transient memory at L=256 drops from 418 MiB to 34 MiB (Q8) and from 224 MiB to 34 MiB (bf16).

## Kernel evolution and rejected designs (fig16, Q8, 16K)

| Variant | L=16 | L=256 | What changed |
| --- | ---: | ---: | --- |
| v1 register-direct | 1.39 | 22.81 | per-simdgroup scalar loads, dequant + sincos RoPE in registers |
| v2 TG-staged dequant | 1.24 | 19.73 | K/V tile dequantized once per threadgroup |
| v3 int8 into NAX | 1.08 | 15.19 | half × int8 MMA; scales on S and P |
| v3 + lazy rescale | 0.93 | 13.09 | FA4 lazy rescaling |
| v4 permuted 16 B loads | 1.22 | 16.67 | rejected: register pressure |
| **v5 split-D pairs** | **0.71** | **8.55** | 64-register accumulator; production |
| v6 int8 QK^T (Sage-style) | 0.78 | 9.51 | rejected: issue-bound, not NAX-bound; error 4–5e-4 |
| v7 barrier-free, pre-rotated scratch | 1.0 | 16.9–22.2 | rejected: 128-float accumulator under runtime compile |
| v9 pre-rotated scratch + double-buffered exchange (1 barrier/block) | bf16 0.95 / Q8 0.81 | bf16 **8.31** / Q8 8.50 | adopted for **bf16 at L ≥ 64** (`PREROT_MIN_L`): 4–9% faster than v5 there; Q8 slower |
| v9b Q8 with logical-order scales from the pre-pass | 0.82 | 8.28 | rejected: still slower than v5 for Q8 |
| v11 128-thread TG (2 heads x 2 halves), finer scheduling | 0.76 | 8.43 | rejected: occupancy is not the limiter |
| v12 independent MMA accumulator chains (QK 4×2, PV 4 per key half) | 1.56 | 23.2 | rejected: 2.6× slower; extra accumulators exhaust registers (`ring_prefill_v12_chains.py`) |
| v12b S-exchange buffer 16 → 8 KB (half, or two float rounds) | 0.73 | 8.54–8.62 | rejected: 1–3%, within noise; threadgroup memory is not the occupancy limit, registers are |
| v13 split-D quarters (16 simdgroups, 32-float O, 2 QK chains, Q in registers) | 0.93 | 13.0 | rejected: correct (max diff vs v5 2.4e-4) but 1.25–1.5× slower; the 4-way S exchange and extra barrier cost more than the freed registers gain (`ring_prefill_v13_quarterd.py`) |
| v8 two query tiles/TG, one-way pair exchange | 1.31 | 9.49 | rejected: pair serialization costs more than the halved staging (L=512: 18.2 vs 16.9) |

Also rejected:
- **RoPE table vs. angle addition:** no measurable difference.
- **Split count:** within ±5%.
- **Prefetch of the next block's staging inputs:** 1–2%, within noise.
- **Q in registers:** no change.
- **Self-drafting from a layer-skipped copy of the same 4B** (`self_draft_probe.py`, measured 2026-12-01; no extra weights). The draft runs a subset of sublayers on copies of the GDN states, with no full-attention sublayer, and is compared teacher-forced with plain greedy on two free-text tasks (96 tokens each).

  | draft path | agreement with full model | draft cost per token |
  | --- | --- | ---: |
  | everything except FA attention | 29–41% | 20–21 ms |
  | GDN + every other MLP | 6–18% | 15 ms |
  | first half of the layers | 0–1% | 12 ms |
  | GDN only | 0% | 9 ms |

  A full step costs 25 ms. Every configuration loses after the verify cost, so this is rejected. Free-text speculation needs a separately trained draft model (a download; not done without the user's approval).
- **Chunk-staged GDN recurrence** (`gdn_prefill.py`): q/k/v/g/beta staged into threadgroup memory in chunks, double-buffered, shared by 2–8 simdgroups. Output is bit-identical to MLX's packed kernel. Timed with 24 calls per sync (Qwen3.5-4B shapes):
  - T=16: 0.065 vs 0.145 ms (2.2×);
  - T=64: 0.128 vs 0.133 ms;
  - T=256: 0.466 vs 0.426 ms (0.91×).
  At ingest chunk size the recurrence is serial-compute bound, not load-latency bound, so the variant is rejected. A chunked (WY) form could save at most about 10 ms of a 233 ms 256-token chunk (about 4%). That bound uses `ingest_component_profile.py`: GDN 52.4 ms minus projections 34.6 ms, of which the recurrence kernel is about 10 ms and the conv and norm glue the rest.
- **W4A8 int8 GEMM for prefill projections** (`w4a8_gemm.py`): 0.66–0.87× of MLX `qmm`, with relative error 1.5e-2 vs 3e-3.
- **W4A8 v2** (`w4a8_gemm_v2.py`, 64×64 tile, 2×2 simdgroups, double-buffered int8 weight tile, prefetched packed words): 0.60–0.90× of MLX `qmm` at M = 64–512 on all four 4B projection shapes, relative error 1.5–1.9e-2 vs 2.3–3.5e-3 (`bench_w4a8.py 64,256,512 2`, results/w4a8_gemm_m5.json). Ablation at M=256, 2560→9216 (`w4a8_ablate.py`): full 1.159 ms (10.4 TOPS); without the per-group scale epilogue 0.780; also without weight restaging 0.673; MMA only (no loads) 0.635 ms (19.0 TOPS); MLX `qmm` 0.795 ms. Measured 2026-12-01, M5, MLX 0.32.5. Even a free epilogue and free loads would bound this design at 1.25× MLX on the GEMM, about 1.1× on ingest, and quantizing activations to int8 per 64-group costs about 6× the GEMM error. **The W4A8 route is closed** for MLX's group-64 affine format. It would need a per-channel second-level weight scale (QServe-style re-quantization of the model), which is outside this project's scope.

Partial unrolling (`#pragma unroll(2)`) of loops that index the accumulator array made the index dynamic and pushed the array out of registers; full unrolling is required.

## Decode (L=1) and GDN findings

- **Decode attention is close to bandwidth:** the existing harness ring decode kernel reaches 119 GB/s on bf16 (92% of the DRAM floor) and 91 GB/s on Q8 (`decode_probe.py`). At most about 0.9 ms/token is left there.
- **Decode GEMVs are near the ceiling:** `mx.compile` over a 4-layer GDN decode step gains 2% (0.600 → 0.587 ms per layer). The repo's fused MLP is 1.01x vs stock on the M5; MLX's 4-bit GEMV already reads about 113 GB/s of a ~130 GB/s ceiling. Decode stays bandwidth-bound on the 2.36 GB of 4-bit weights per token. The projected 24.5 ms/token is about 78% of the ~19 ms roofline, so kernel work alone can add at most about 20–28%.
- **Projected decode:** 39–42 tok/s here (24.5 ms/token) against a weight-bandwidth floor of about 18 ms. The M5's memory bandwidth is about half the M4 Pro's 273 GB/s.
- **Correction to [Phases 1 & 2](metal-kernels-phase1-2.md):** synthetic `mlx_lm` modules default to `training=True`, and the GDN forward passes `use_kernel=not self.training`. Benchmarks that never call `.eval()` therefore time the Python per-token reference path. Measured here:
  - GDN prefill at L=256: 31 ms per layer in training mode vs 2.3 ms in eval mode.
  - `fused_gdn.py`: 1.44–1.51× against its committed training-mode baseline, but only **1.07–1.11×** against an eval-mode baseline on this M5.
  - The M4 Pro "1.70×" figure in Phases 1 & 2 came from the same script and likely carries the same inflation; not re-measured on the M4 Pro.
  - Production loading calls `model.eval()` (`core/runtime/loading.py`), so the harness itself is unaffected.

## Decode: where the remaining time goes (measured 2026-12-01)

On the real model at 16K (Q8 ring) a decode token takes 24.85 ms (`decode_overhead_probe.py`):
- **CPU is not the bottleneck.** Python graph construction is 0.43 ms and GPU execution 24.2 ms. Pipelining with `async_eval` and a lazy next token gains only 1 tok/s (41.3).
- **GEMV bandwidth is not the bottleneck.** MLX's 4-bit GEMV streams at 151 GB/s (about 98% of the M5's ~153 GB/s) when calls overlap, and 141 GB/s in a dependent chain (`dep_chain_probe.py`). A custom bandwidth-oriented GEMV (`qmv4.py`) reached 131–140 GB/s and is rejected.
- **The gap is many small dependent kernels.** Weight and KV streaming at 151 GB/s gives a floor of about 17.4 ms (57 tok/s). The remaining ~7 ms is spread over about 800 small dependent kernels per token: a dependent tiny elementwise kernel costs about 3.9 µs (`dep_chain_probe.py`), and the GDN layer runs at 0.60 ms against a 0.38 ms weight floor.
- **Next step (not done):** per-layer decode megafusion, which caps out at about 1.3x. The pieces:
  - rmsnorm folded into a packed in-projection GEMV, with the depthwise conv, gates and conv-state update in its epilogue (all per channel);
  - one kernel for the q/k l2-norm + gated-delta step + RMSNormGated;
  - gate+up packed with a SwiGLU epilogue;
  - residual adds folded into the down/out GEMVs.

This was deferred because the eval session froze the harness files for its paper matrix (2026-12-01).

**Tested later the same day (short GPU slot): dispatch reduction does not close the gap.** The opt-in module `core/harness/fused_decode.py` (not installed by default) packs the GDN in-projections and MLP gate|up and fuses the GDN decode glue into 2 kernels, cutting a GDN layer from about 28 to about 11 dispatches. `tests/test_fused_decode.py` passes (2 tests). On the real model at 16K, Q8 ring, measured with `e2e_fused_decode.py`:

| | stock | fused |
| --- | ---: | ---: |
| decode | 40.40 tok/s | 40.95 tok/s (**+1.4%**) |
| perplexity (64 teacher-forced steps) | 2.549 | 2.554 |

The fused path is correct: KL mean 5e-4 and top-1 agreement 100% over 64 teacher-forced steps. The ~7 ms gap to the streaming floor is therefore **not** mostly per-dispatch overhead; MLX already overlaps the small kernels. Its source is still unlocated: GPU-side profiling (Instruments/Xcode, not installed here) is needed before more decode work. The decode roofline estimate (~57 tok/s at 151 GB/s) also assumes perfect overlap of every weight read, which a dependent layer chain cannot achieve.

**Per-component decode profile (measured 2026-12-01, `decode_component_profile.py`, fig27).** Real 4B, full 16K Q8 ring, each component run alone over all its layers for 32 chained tokens per sync. Full step 23.6 ms.

| component | ms/token | MB read | GB/s | floor at 151 GB/s |
| --- | ---: | ---: | ---: | ---: |
| MLP ×32 | 10.68 | 1274 | 119 | 8.44 |
| GDN ×24 (weights + recurrent/conv state read+write) | 6.48 | 673 | 104 | 4.46 |
| full attention ×8 (weights + 277 MB Q8 ring) | 4.40 | 442 | 100 | 2.93 |
| LM head (tied 4-bit embedding) | 2.82 | 358 | 127 | 2.37 |

The gap (about 5.7 ms) is spread over every component; no single kernel holds it.

**Gap attribution without a GPU profiler (measured 2026-12-01, `qmv_shape_probe.py`, results/qmv_shape_probe.json).** Each 4B decode projection shape was run alone with random 4-bit weights, as a dependent chain. Background `mediaanalysisd` load was present, so treat about ±10% between shapes as noise.

| shape | µs/call | MB | GB/s |
| --- | ---: | ---: | ---: |
| mlp_gate (2560 → 9216) | 94.2 | 13.3 | 141 |
| mlp_down (9216 → 2560) | 98.7 | 13.3 | 135 |
| gdn_in_qkv (2560 → 8192) | 91.6 | 11.8 | 129 |
| gdn_in_z / gdn_out (5.9 MB each) | 51 | 5.9 | 116 |
| lm_head (2560 → 248320) | 2887 | 357.6 | 124 |

- **GEMVs at these rates add up to about 18.6 ms** of the 23.6 ms step, so GEMV efficiency (116–141 vs 151 GB/s) accounts for about 2.5 ms of the gap.
- **Glue, GDN state and attention account for the other ~2.5 ms.**
- **Neither half has a lever left.** The custom GEMV (`qmv4.py`, 131–140 GB/s) does not beat MLX, and fusing the glue gave +1.4%.
- **Packing gate|up into one GEMV is slower per byte** (119 GB/s for 26.5 MB vs 141 for two 13.3 MB calls), which is why `fused_decode.py` did not pay.
- **Conclusion:** at batch 1, 16K, decode is within about 1.25x of what this hardware and MLX's GEMV allow. Further gains require changing what is read, which changes outputs and needs the user's decision: fewer weight bits, or a bf16 GDN state (about 0.35 ms). A Q4 KV cache is already measured as no gain: 40.7 vs 40.8 tok/s for Q8 (`e2e_decode.py` above). Closing all of it would give at most about 1.3x decode. This motivated the change of lever below.

**What limits the production attention kernel (measured 2026-12-02, M5, MLX 0.32.5, synthetic wrapped 16K Q8 ring, no model).**
- **Ablation** (`fa_ablate.py`, v5 Q8, ms at L = 64 / 256):

  | variant | L = 64 | L = 256 |
  | --- | ---: | ---: |
  | full kernel | 2.47 | 8.65 |
  | no QK MMAs | 1.33 | 4.80 |
  | no PV MMAs | 1.27 | 4.50 |
  | no exp | 2.34 | 8.63 |
  | no S exchange | 2.33 | 8.12 |
  | no K loads | 2.07 | 7.73 |
  | no V loads | 2.09 | 7.99 |
  | no Q loads | 2.18 | 8.20 |

  The matrix-unit calls are the limiter. Each set runs at about 7.6 TFLOPS, half the peak; softmax, the exchange and the loads cost 0–10% each.
- **Why** (`nax_occ.py`, 16×32×16 half × int8): a dependent chain of MMAs reaches 2.8 TFLOPS with 80 threadgroups of 8 simdgroups. It needs 320 threadgroups to reach 13.9, while 4 independent accumulators reach 14.3 already at 80. Copying the accumulator into and out of the cooperative tensor per call costs nothing (`nax_copy_cost` probe, 15.1–15.7 TFLOPS either way).
- **Consequence:** MMA latency has to be hidden by independent chains or by occupancy, and both cost registers that the 64-register output accumulator already holds. v7 (128-float accumulator), v11 (smaller threadgroups) and v12 (more chains) each hit this wall from a different side. Faster attention at 16K would need a lower-register formulation, for example a two-pass design with S in threadgroup memory. The ingest bound below caps that at about 1.15x.

**Status (2026-12-05):** the user declined the calibrated 3-bit download (user, 2026-12-05). No 16K route remains open, and the kernels below are final for this model and machine.

**Ingest ceiling at 16K (derived 2026-12-02 from `results/ingest_component_q8_L256.json`, no new run).** A 256-token chunk takes 233 ms: MLP 77, GDN 52.4 (projections 34.6), FA 78.3 (projections 10.5), head 2.9.
- **GEMMs:** 122 ms already run at 14.3–15.0 TFLOPS, against a 16.3 peak.
- **FA attention core (about 68 ms over 8 layers):** runs at 26–50% of NAX peak, after nine kernel versions. Taking it to 90% of peak would save about 30 ms, which is about 1.15x ingest.
- **Bound:** even with free attention and free GDN recurrence, the GEMM floor caps 16K ingest at about 1.6x the current time. Getting "much faster" at 16K ingest would need fewer FLOPs, which means a different model or chunk policy, not a faster kernel.

## Speculative decoding verified by the ring-prefill kernels (measured 2026-12-01)

**Breakthrough decision:** stop pushing the single-token decode step (bandwidth-bound, at most about 1.3x left) and amortize it instead. The NAX ring-prefill kernels make one forward over L tokens at a full 16K ring nearly as cheap as one decode step, so a drafted continuation can be verified almost for free.

**Price of a verify step** (`verify_cost.py`, real 4B, Q8 ring at 16K, median of 5 interleaved reps; llama.cpp via `llamacpp_verify_cost.sh`, `llama-bench -d 16384 -p L -b L -ub L`, q8_0 KV, flash attention):

| tokens per forward | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ours (ms) | 25.0 | 27.0 | 28.4 | 29.3 | 30.7 | 42.6 | 66.3 |
| llama.cpp (ms) | 28.5 | 34.5 | 43.9 | 55.9 | 99.9 | 126.9 | 136.6 |

A 16-token verify costs 1.23× one decode step for us and 3.5× for llama.cpp. Stock mlx-lm cannot speculate on Qwen3.5 at all: `generate.py` requires a trimmable cache, and the GDN `ArraysCache` is not trimmable.

**Method** (`experiments/m5_kernels/spec_decode.py`; greedy, lossless, no draft model, no extra weights):
- **Draft:** prompt lookup. The most recent 4-gram (else 3-gram) ending at the current token is found in an incremental index over the stream (sink + window + reply), and the tokens that followed it become the draft. Draft length adapts: it doubles after a fully accepted draft and drops to accepted + 1 after a partial one. Two zero-accept verifies in a row pause drafting for 16 tokens.
- **Verify:** one forward over `[next, d1..dk]` through the normal harness, which takes the ring-prefill NAX kernels. The longest prefix matching the greedy predictions is accepted.
- **Rollback without a second forward.**
  - Ring layers rewind `offset` and `write_pos` by the rejected count.
  - GDN layers record their recurrence inputs during the verify: q, k, v, a, b, the prior state and the conv input. On a partial accept the gated-delta recurrence is replayed for the accepted prefix only, which reads no weights, and the conv state is sliced from the recorded conv input. The replay is lazy and fuses into the next forward's graph.
- **Caveat (experiment script only):** when the ring is full, this script's verify step evicts k+1 old tokens, so after a rejection the window is temporarily up to k tokens shorter. The harness version below restores those slots exactly.

**End to end** (`bench_spec_decode.py` and `bench_llamacpp_spec.py`, fig22).
- **Setup:**
  - About 14.4K tokens of context: 10K tokens of `wiki/experiments/*.md` plus the source of `core/harness/fused_decode.py`. It stays under the 16K budget, so nothing is evicted and every mode sees the same context.
  - Four agent-style tasks, greedy, up to 256 tokens, Q8 KV.
  - Ours: plain and K = 15/31/63, interleaved, 3 reps, the first a warm-up; each run is rolled back to the same mark.
  - llama.cpp `llama-server` (5b1ba66, Q4_K_M, q8_0 KV, flash attention) gets the identical prompt token ids, dumped from our stream.
- **Fairness fix:** llama.cpp's `ngram-mod` keeps its draft table across requests, so every measured request runs on a fresh server after a warm-up on an unrelated prompt. A first attempt that repeated requests on one server, with prompts rendered in thinking mode, is kept as `results/llamacpp_spec_INVALID_leaky_thinking.json` and not used.

| task | llama.cpp | llama.cpp ngram-simple (n3, m64) | llama.cpp ngram-mod | ours plain | ours spec K=15 | K=31 | K=63 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rewrite a source file (copy-heavy) | 35.4 | 368.9 | 200.7 | 41.0 | 396.7 | 666.6 | **844.7** |
| quote rejected variants from notes | 35.5 | 32.0 | 35.6 | 41.0 | 44.6 | 44.6 | 43.7 |
| summarize notes in own words | 35.6 | 30.6 | 35.4 | 40.9 | 40.6 | 41.1 | 40.6 |
| short poem (nothing to copy) | 35.7 | 30.8 | 35.6 | 41.0 | 40.6 | 40.4 | 40.0 |

Decode tok/s, median.

- **Copy-heavy reply:** 20.6× our plain decode and 2.3× llama.cpp's best speculation (845 vs 369 tok/s). The output is token-identical to plain greedy (256/256 tokens).
  - The model reproduced the file nearly verbatim, so this is the upper end of the range.
  - The advantage over llama.cpp is the verify price: llama.cpp drafts the same tokens but pays 137 ms per 64-token forward against our 66 ms.
- **Little or nothing to copy:** ours costs at most 3% against our plain decode. llama.cpp's ngram-simple loses up to 14% against its own plain decode.
- **Agreement with plain greedy:** where the two outputs diverge, plain decoding's top-2 log-probabilities differ by 0.0–0.125, which is bf16 quantization. The divergence comes from the different floating-point paths of the L = 1 decode kernel and the L > 1 prefill kernel, not from the speculation. Those paths were checked against an fp32 reference earlier (KL table above).
- **Limits:**
  - Greedy only in this experiment script; the harness version below adds lossless sampling and is wired into `StreamingLLM.respond`.
  - Peak memory 3.23 GB, the same as plain decoding.

### In the harness: `core/harness/speculative.py` (opt-in, measured 2026-12-01)

Speculation is now part of the agent's real decode path, and **on by default since 2026-12-01** (see the next section): `StreamingLLM(...)` with the default sampler, or with `sampling=`, makes `respond()` use it.

- **Sampling is lossless as well.** The harness samples at temperature 0.7 with top-p 0.8 and top-k 20.
  - A deterministic draft token d is accepted with probability p(d).
  - On rejection the token is drawn from p with d removed and renormalized; after a fully accepted draft a bonus token is drawn.
  - This is the standard speculative-sampling rule for a point-mass draft, so every token has exactly the sampler's distribution.
  - The target p is the same chain as mlx-lm: top-p on the untempered log-probs, then top-k, then temperature. Top-p is computed inside the top-k set, which avoids sorting the 248K vocabulary for up to 64 rows.
  - `tests/test_speculative.py` checks the rule statistically, the top-p/top-k equivalence, and that the GDN rewind equals feeding only the accepted prefix.
- **Copy pointer.** After an accepted draft, the next draft continues the same source span. Without it, a fresh n-gram lookup often lands on a recent unrelated repeat, for example the reply's own earlier `self.`, and gets rejected.
  - Code edit, greedy, before the fix: 243 of 306 drafted tokens accepted in 11 verifies.
  - After: 248 of 248 in 6 verifies.
- **Adaptive draft length.**
  - It starts at 16, since a 17-token verify costs about 1.2× a step.
  - It doubles on full acceptance up to 63, and becomes max(16, 2 × accepted) after a partial accept.
  - After a zero-accept verify it probes with 2 tokens; two misses in a row pause drafting for 16 tokens.
- **Measurement method** (`bench_spec_respond.py`, fig28):
  - About 20.4K tokens are streamed into a 16K Q8 ring, so it wraps and evicts (the steady state). The stream is saved once.
  - Every run restores that exact state, feeds the task as a user turn and calls `respond(max_tokens=256)`.
  - Plain and speculative runs are interleaved; 1 warm-up plus 3 reps; seed = rep.

| task | sampled: plain → spec (tok/s) | speedup | greedy: plain → spec | speedup |
| --- | --- | ---: | --- | ---: |
| rewrite a source file | 39.0 → 482.6 | **12.4×** | 40.3 → 625.6 | **15.5×** |
| quote rejected variants | 39.0 → 60.8 | 1.56× | 40.3 → 70.9 | 1.76× |
| summarize in own words | 39.0 → 39.8 | 1.02× | 40.3 → 40.8 | 1.01× |
| short poem | 38.9 → 38.5 | 0.99× | 40.2 → 39.7 | 0.99× |

- **Greedy agreement:** the code-edit output is token-identical (263/263). The other tasks diverge at bf16 ties, as in the table above.
- **History of the sampled code-edit result,** from earlier versions of this run:
  - full-vocabulary sort, draft starting at 63: 440 tok/s;
  - draft starting at 16, no copy pointer: 334 tok/s;
  - copy pointer: 483 tok/s.
- **Exact window with a full ring (added later on 2026-12-01).** Before a verify evicts up to k+1 of the oldest tokens, their ring slots are copied out (`evict_and_snapshot`). After a rejection, the tokens plain decoding would still hold are written back in place by a small Metal kernel, and `ring_start`/`offset` are restored (`restore_evicted`). The attention window is now exactly the one plain decoding would have, which removes the earlier caveat.
  - `tests/test_speculative.py` checks bit-equality of the logical ring against a ring that only received the accepted tokens. It covers Q8 and bf16, a full ring, a partially full ring, and n/S of 3/17, 1/64, 2/17 and 30/33.
  - Re-measured `bench_spec_respond.py` with the restore: speed unchanged. Code edit: 481 tok/s sampled (12.4×), 622 tok/s greedy (15.6×). Notes: 1.56× sampled, 1.50× greedy. Free text: 0.99–1.03×. Greedy code edit is token-identical.
  - fig28 now shows this run.
- **Remaining cost:** the sampled path stays below greedy (483 vs 626 tok/s with identical verify counts). The per-verify top-k, softmax and synchronization over up to 64 × 248K logits cost about 20 ms per verify.

### Default on; draft model and int8 re-quantization measured (2026-12-01, all three approved by the user)

The user approved three follow-ups (user, 2026-12-01): a small draft model, re-quantizing for int8 NAX ingest, and speculation on by default. Results and decisions:

- **Speculation is on by default (`speculative=None`, "auto").** It turns on when two things hold: the ring cache is in use, and the sampler's distribution is known, i.e. the default sampler or one built from `sampling=`. A custom `sampler=` without `sampling=` keeps it off silently; explicit `speculative=True` in that case still raises. The reason is the table above: lossless, 12–16× on copy-heavy replies, 0.99–1.03× on free text.
  - The paper harness pins `speculative=False` explicitly so the matrix stays reproducible: `streaming_suite/__init__.py` (kv-only stream), `profile_context.py` and `vending_bench.py`. It also always passes a greedy `sampler=`, so its other paths stay off under auto too. This was coordinated with the eval session.
- **Rejected as a default: Qwen3.5-0.8B as a draft model** (`DraftModel` in `core/harness/speculative.py`, opt-in via `StreamingLLM(draft_model=...)`; `bench_spec_draft.py`, results/spec_draft_q8.json).
  - **Model.** `mlx-community/Qwen3.5-0.8B-MLX-4bit` (625 MB) has the 4B's tokenizer (identical md5) and vocabulary.
  - **Design.** The draft runs only when prompt lookup has nothing to copy, and drafts greedily (a point mass, so `speculative_accept` stays exact). It uses stock mlx-lm caches: rollback is `KVCache.trim` plus keeping the immutable GDN state arrays per draft step. Its window is bounded to 4K, and it catches up lazily.
  - **Correctness.** `tests/test_speculative.py` checks that a commit after a partial accept equals feeding only the accepted tokens. At 16K the greedy outputs diverge from plain at token 27; the 4B's two candidates there differ by 0.06 nats (−1.9375 vs −2.0), a near-tie between the L=1 and L>1 kernels, not a rollback error.
  - **Speed, small context.** 1.10× and 1.12× (2 prompts).
  - **Speed, at the 16K steady state (fig28 protocol, 2 reps).** Free text, configs (adaptive k and confidence thresholds 0.3/0.5/0.7): 0.77–1.26×, with no consistent winner.
  - **Why it fails.** The draft costs 5.1 ms per token (about 1/5 of a 4B step). Acceptance is 0.2–0.5 tokens per drafted token, about 0.5 tokens per verify. At about 1.5 tokens per (1.4 × 5 ms + 28.5 ms verify), the bound is about 1.05×.
  - Background `mediaanalysisd` load (about 140% CPU) was present during this sweep, so absolute numbers are noisier than in fig28. The bound above does not depend on them.
  - Figure: `report/figures/fig30_m5_draft_model.png`. Its 1.21× for lookup on sampled summary comes from one slow plain cell (31 tok/s vs about 39 elsewhere), so read it as noise.
  - A useful draft for this model needs much higher agreement, for example a trained head. That is outside this project.
- **Rejected without a GPU run: re-quantizing the 4B for int8 NAX ingest.** The ingest profile (233 ms per 256-token chunk at 16K) has the GEMMs at 52%.
  - The W4A8 ablation above measured the int8 MMA alone, with no loads and no epilogue, at only 1.25× MLX's 4-bit `qmm` on the MLP shape (0.635 vs 0.795 ms).
  - So even a perfect per-channel int8 model would bound ingest at about 1.1×. It would also cost about +1.7 GB of weights, against the low-memory goal, and change the model's numerics.

### Fewer weight bits: 3-bit re-quantization measured and rejected (2026-12-01)

- **Run:** `lowbit_probe.py 3` (results/lowbit_3.json). The 4-bit weights were dequantized and re-quantized to 3-bit (group 64) in memory; no download.
  - Quality: teacher-forced on 2,047 held-out wiki tokens after a 14K-token stream.
  - Speed: 16K Q8 steady state, 3 interleaved reps after a warm-up.
  - Peak 6.1 GB, with both models resident.

| | 4-bit | 3-bit |
| --- | ---: | ---: |
| decode, tok/s | 38.9 | 47.6 (1.22×) |
| ingest, 1,024-token turn at a full ring, tok/s | 1,049 | 1,040 |
| perplexity | 7.08 | 11.77 (+66%) |
| top-1 agreement with 4-bit | — | 62.7% |
| weights | 2.37 GB | 1.84 GB |

- **Bound confirmed.** The decode gain is the predicted byte-reduction bound (about 1.2×). Ingest is compute-bound and does not move.
- **Rejected on quality.** Naive re-quantization changes about one in three greedy tokens. A calibrated 3-bit model (AWQ/GPTQ-style) might lose less, but needs the bf16 checkpoint (about 8 GB download) and a calibration run, and the speed bound stays about 1.2×.

### Summary figure: the 16K regime against the hardware ceilings (fig31)

`report/figures/fig31_m5_limits.png` (`plot_spec_decode.py`, from the result files above) puts every measured 16K decode configuration against the bandwidth ceiling, and the ingest GEMMs against the fp16 NAX peak.

- **Decode** (16K, batch 1, tok/s):
  - llama.cpp 35.0, stock mlx-lm 38.7, ours 40.8 (Q8) / 40.7 (Q4);
  - 3-bit weights 47.6, rejected on quality;
  - ceiling 57 = 17.4 ms of bytes per token at the 151 GB/s MLX GEMV peak measured here.
- **Ingest GEMMs** reach 88–92% of the 16.3 TFLOPS fp16 peak.

## Long streams: llama.cpp added to the context sweep (measured 2026-12-01)

The agent's stream is endless, so the regime that matters is the one after many tokens.
- **llama.cpp setup:** commit 5b1ba66, `Qwen3.5-4B-Q4_K_M.gguf`, flash attention on (`-fa 1`), all layers on GPU. It keeps the whole growing KV cache.
- **Command:** `llamacpp_long_context.sh` runs `llama-bench -d <depth> -p 256 -n 64 -b 256 -ub 256 -r 2 -o jsonl` with `-ctk/-ctv` set to q8_0 or f16.
- **Results:** `results/llamacpp_long_context.jsonl`. The 16K points come from `e2e_llamacpp.jsonl` (decode there is `-n 128`).
- **Memory:** phys_footprint_peak was sampled with `footprint` every 3 s (`llamacpp_long_context_footprint.log`). Each run first plateaus at a single-context level, then roughly doubles in its last samples: the process peak is about 2× the plateau. The likely cause, not verified, is that llama-bench creates the second test's context (`-n 64`) before freeing the first (`-p 256`); a server holding one context would sit at the plateau. The mmapped 2.73 GB GGUF weights are clean file-backed pages, so they are excluded; MLX footprints include the weights. At 128K q8_0, plateau plus weights is about 5.3 GB, against about 3.5 GB for our ring and 7.9 GB for stock mlx-lm bf16. Correction (2026-12-01): this table first gave the plateaus as "peak"; the eval session spotted it.
- **MLX series:** from the eval session's context sweep (`experiments/benchmarks/results/streaming_suite/paper/context_sweep/`, `profile_context.py`).

| stream depth | ours: 16K Q8 ring + NAX kernels, decode / ingest | llama.cpp q8_0 KV, decode / ingest (footprint: single-context plateau / process peak) | llama.cpp f16 KV | stock mlx-lm bf16 KV, decode |
| --- | --- | --- | --- | --- |
| ~16K | 40.9 / ~1,100 | 35.0 / 735 | 34.5 / 750 | 37.7 |
| ~32K | 41.0 / ~1,080 | 30.9 / 533 (787 MB plateau; 1,406 MB process peak) | | 32.1 |
| ~64K | 40.9 / ~1,080 | 23.9 / 356 (1,323 / 2,533 MB) | | 23.7 |
| ~128K | 41.0 / ~1,090 | 15.0 / 203 (2,415 / 4,789 MB) | 10.9 / 207 (4,338 / 8,631 MB) | 14.7 |

Units: decode tok/s and 256-token-chunk ingest tok/s.

- **At 128K streamed tokens:** 2.7× llama.cpp's decode and 5.3× its ingest, and 2.8× / 4.6× stock mlx-lm. The gap keeps widening with stream length.
- **The win is the bounded ring plus our kernels.** The same bounded ring with stock MLX attention decodes at 12.8 tok/s and ingests at about 800 tok/s.
- **Caveats:**
  - The ring attends only to the last 16K tokens; the growing caches attend to everything. Quality at long horizon is studied in `experiments/longhorizon-ablation.md`.
  - Q4_K_M is not weight-identical to MLX 4-bit (group 64).
  - The MLX ingest numbers are per 3.2K-token turn fed in 256-token chunks; llama.cpp's are one 256-token chunk at that depth.
- **Figure:** `report/figures/fig29_m5_long_stream.png`.

## macOS 27.2.1 broke the kernel build (found 2026-12-05)

- **Symptom:** after the restart on 2026-12-05, macOS 27.2.1 (build 26B131, installed 20:07 per `softwareupdate --history`) was running. Every Ring-KV q8 cell failed at its first chunk with `Unable to build metal library from source`: `no matching member function for call to 'get_destination_cooperative_tensor'` (in `nax_mma_b`). This was measured in `paper2/ext/mab_lru/{no_repl,full}/run.log` (since deleted when those cells were rerun).
- **Cause:** our helpers passed `decltype(ca)`, which carries the `thread` address space. The new MetalPerformancePrimitives header's `__is_cooperative_tensor_type_v` check no longer accepts the qualified type.
- **Fix:** `metal::remove_addrspace_t<decltype(ca)>`, the same spelling MLX 0.32.5 uses in `steel/gemm/nax.h`. It changes only the type, not the code.
  - Applied to `core/harness/ring_prefill.py` and the 6 probe scripts in `experiments/m5_kernels/`.
  - `tests/test_ring_prefill.py` passes (20 tests, including the reference comparisons), and so does `tests/test_fused_decode.py`.
- **Not re-measured:** kernel speed after the OS update.

## Open questions

- An end-to-end run with the real Qwen3.5-4B checkpoint (download + load) to confirm the projected prefill speedups and the greedy-token parity. It has not been done: AGENTS.md requires the user's agreement for a specific model run.
- llama.cpp was compared at the kernel level only; an end-to-end llama.cpp/Ollama run needs a GGUF model download.
- Pushing NAX utilization above about 50% at L ≥ 512 without per-block barriers.

## Related

- [Inference runtime](../design/inference-runtime.md)
- [Custom Metal kernel profiling & prototyping (Phases 1 & 2)](metal-kernels-phase1-2.md)
- [StreamingLLM](../concepts/streaming-llm.md)
