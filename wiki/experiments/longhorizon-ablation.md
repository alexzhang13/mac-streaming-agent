---
title: Long-horizon ablation vs full-context ReAct (paper analysis)
type: experiment
status: draft
updated: 2026-12-02
---

# Long-horizon ablation vs full-context ReAct (paper analysis)

Asked for by the user (2026-12-01): a complete analysis for the paper that compares and ablates TinyJarvis's features against a basic full-context ReAct agent, with overall performance on at least 3 benchmarks plus a fair memory profile and decode speed over time.

## Setup

- **Machine:** Apple M5 (Mac17,2, 10 cores), 32 GiB, macOS 26.7.2, Python 3.15.2, mlx 0.32.5, mlx-lm 0.32.2, repo at `9430ba1` plus uncommitted changes. This is not the 24 GB M4 Pro used for the earlier [streaming-suite numbers](../design/evaluation.md). Other load: the user's desktop apps and a `d-macs` cluster process (16–20 GiB in use before a model loaded). The kernel session (`m5-nax-kernels`) did not use the GPU during any run reported here: GPU slots were coordinated by message, and `core/harness/{streaming,ring_prefill,ring_attention}.py` were frozen. Their md5 sums are in `experiments/benchmarks/results/streaming_suite/paper_kernel_md5.txt`. After the matrix finished (2026-12-01), the kernel session changed `streaming.py` (md5 `da0a3eb6…` → `07e4ef8f…`). It added opt-in `speculative=False` and `sampling=None` kwargs. `speculative.py` is imported lazily, only when `speculative=True`, so its GatedDeltaNet patch never loads on the default path, and the kernel session says the defaults behave exactly as before. That claim comes from the kernel session and was not re-measured here. `ring_prefill.py` and `ring_attention.py` still match. A bit-exact reproduction of these numbers needs the matrix-time `streaming.py`; it was never committed, so this repo cannot recover it.
- **Model:** `mlx-community/Qwen3.5-4B-MLX-4bit`, text only, greedy (`temp=0`), `HF_HUB_OFFLINE=1`. The model has 8 full-attention layers (4 KV heads × 256 dims) and 24 GatedDeltaNet layers, so a bf16 KV cache grows by 32 KiB per token.
- **Benchmarks** (`experiments/benchmarks/streaming_suite/`; data regenerated 2026-11-30, see [evaluation](../design/evaluation.md)):
  1. **EMemBench-Crafter:** 200 questions across 7 memory axes, 4 seeds × 500 game steps, streamed causally. Questions are asked at their query-horizon step, and the KV state is rolled back after each question.
  2. **ProAgentBench:** 200 causal checkpoints (100 positive / 100 negative) over 5 real participants' desktop streams. The longest session (p013) is about 277K tokens.
  3. **Vending-Bench (local):** 30 days × 3 seeds (42, 43, 44); final net worth.
- **Conditions:** one process per (condition, benchmark), run sequentially by `paper_matrix.py`.

| Condition | KV cache | MemoryFolder | Python REPL | Prompt |
|---|---|---|---|---|
| `react_unbounded`: **baseline**, full-context ReAct | growing stock `mlx_lm` `KVCache`, bf16, stock attention | – | – | short ReAct prompt; Vending keeps its environment tools |
| `kv_only` (+Ring-KV) | 16K Ring-KV, q8, custom kernels (ring v4 decode, NAX ring prefill) | – | – | short prompt |
| `no_repl` (+Memory) | 16K Ring-KV q8 | search/read/write | – | TinyJarvis agent prompt |
| `full` (TinyJarvis) | 16K Ring-KV q8 | ✓ | ✓ | TinyJarvis agent prompt |
| `full_unbounded` (TinyJarvis − Ring-KV) | growing stock bf16 | ✓ | ✓ | TinyJarvis agent prompt |

## Fairness controls (what makes the memory and speed numbers comparable)

- **Same code path:** every condition streams through `StreamingLLM` with the same 256-token prefill chunks, the same observation formatting, and the same `mx.set_cache_limit(256 MB)`.
- **Fresh process per cell:** no MLX cache or compiled-kernel state carries over between conditions.
- **Timing excludes pacing:** a per-step timer (`install_feed_timer`) times each model call plus `mx.eval` and excludes the agent's pacing sleeps. Decode is reported as the median per-token step, prefill as tokens per second over the 256-token chunks.
- **Memory reported four ways:** OS `phys_footprint` (what the user's Mac feels), MLX live memory, the MLX peak between samples (transients such as materialized attention scores), and cache bytes. Cache bytes are the sum of `nbytes` over every layer cache, so the constant GatedDeltaNet state is counted in every condition. Ring-KV preallocates its 16K buffer, so it starts higher than a near-empty growing cache.
- **Separating eviction from quantization from kernels:** a controlled sweep (below) adds stock q8 (growing) and Ring-KV with stock attention.
- **Memory guard:** a run stops if the process exceeds 12 GiB or the host exceeds 28.5 GiB used or swaps out at more than 50 MB/s. Questions after a stop are scored as failures, and the report also gives an answered-only comparison.

## Controlled context sweep (measured 2026-12-01)

The same real ProAgentBench desktop text is fed in ~3.2K-token user turns to each configuration, one process each, up to about 132K tokens. At each checkpoint the script decodes 64 greedy tokens (median of the last 48 reported) and then rolls back. Command: `uv run python -m experiments.benchmarks.streaming_suite.paper_matrix --phase sweep`. Results are in `experiments/benchmarks/results/streaming_suite/paper/context_sweep/`.

Cells: cache MB / process footprint MB / decode tok/s.

| Config | ~4K | ~16K | ~32K | ~64K | ~96K | ~128K |
|---|---:|---:|---:|---:|---:|---:|
| stock KV bf16, growing (baseline) | 153 / 3,204 / 43.8 | 644 / 3,937 / 37.7 | 1,154 / 4,621 / 32.1 | 2,146 / 5,346 / 23.7 | 3,150 / 7,375 / 18.2 | 4,142 / 7,947 / 14.7 |
| stock KV q8, growing | 104 / 3,155 / 43.8 | 365 / 3,582 / 32.6 | 636 / 4,274 / 25.4 | 1,163 / 4,438 / 16.6 | 1,696 / 5,701 / 12.3 | 2,223 / 6,077 / 9.8 |
| Ring-KV 16K bf16 | 561 / 3,610 / 44.9 | 561 / 3,713 / 39.0 | 561 / 3,853 / 38.9 | 561 / 3,672 / 38.9 | 561 / 3,883 / 39.0 | 561 / 3,782 / 36.9 |
| **Ring-KV 16K q8 (TinyJarvis)** | 313 / 3,379 / 45.4 | 313 / 3,462 / 40.9 | 313 / 3,594 / 41.0 | 313 / 3,424 / 40.9 | 313 / 3,597 / 41.0 | 313 / 3,529 / 41.0 |
| Ring-KV 16K q4 | 193 / 3,258 / 45.3 | 193 / 3,356 / 40.8 | 193 / 3,433 / 40.8 | 193 / 3,308 / 40.9 | 193 / 3,468 / 40.9 | 193 / 3,383 / 40.6 |
| Ring-KV 16K q8, stock attention | 313 / 3,369 / 30.5 | 313 / 3,588 / 12.8 | 313 / 3,543 / 12.8 | 313 / 3,599 / 12.8 | 313 / 3,716 / 12.8 | 313 / 3,732 / 12.6 |

- The baseline's cache grows linearly (32 KiB/token). Its footprint more than doubles (3.2 → 7.9 GB), and the MLX peak between checkpoints reaches 9.2 GB at 132K: stock attention materializes scores during prefill. Decode falls 3.0× (43.8 → 14.7 tok/s) and prefill 6× (1,465 → 234 tok/s).
- Quantizing a growing cache halves its bytes but makes it **slower**: stock q8 decodes at 9.8 tok/s at 128K versus 14.7 for bf16, because MLX's quantized SDPA is slower than bf16 SDPA here.
- Bounding the cache alone (Ring-KV with stock attention) fixes memory but not speed: it decodes at 12.8 tok/s at every length, slower than the baseline until about 90K. The custom ring kernels are what make the bounded cache fast: 41 tok/s flat, with prefill flat at about 1,080 tok/s.
- Ring-KV q4 saves 120 MB more than q8 at the same speed. Its quality effect was not measured in this run.
- Limitation: the baseline and +Ring use a short prompt, while the memory conditions use the TinyJarvis agent prompt, so prompt and tools change together in the +Mem step. One model, one machine, and 3 Vending seeds.

Figure: `wiki/report/figures/fig26_context_sweep.png`.

### External reference: llama.cpp at the same depths (measured by the kernel session, 2026-12-01)

The kernel session (`m5-nax-kernels`) ran llama.cpp on the same machine while this session was idle. Their full table, command and figure are in [m5-nax-kernels](m5-nax-kernels.md), and the figure is `fig29_m5_long_stream.png`.
- **Setup:** commit 5b1ba66, Qwen3.5-4B Q4_K_M, `-fa 1 -ngl 99`, `llama-bench -d D -p 256 -n 64 -b 256 -ub 256 -r 2`.
- **Decode / 256-token ingest at 128K:** q8_0 KV 15.0 / 203 tok/s; f16 KV 10.9 / 207 tok/s.
- **Decode / 256-token ingest at 32K and 64K (q8_0 KV):** 30.9 / 533 and 23.9 / 356.
- **Comparison:** at the same depths, llama.cpp sits close to the stock mlx-lm bf16 baseline above (14.7 tok/s at 128K) and well below Ring-KV q8 with our kernels (41.0).

How comparable these numbers are (checked here against their raw files):
- **Different quantization.** Q4_K_M is not weight-identical to MLX 4-bit g64.
- **Different decode statistic.** llama-bench reports the mean over 64 tokens; this sweep reports the median of the last 48.
- **Weights are not in their footprint.** Their footprint leaves out the mmapped GGUF weights (2.73 GB file), whereas the MLX footprints above include the weights.
- **Their footprint log has two plateaus per run, and the published figures use the lower one.** In `llamacpp_long_context_footprint.log`, each run holds one level and then roughly doubles in its last samples. The doubling was seen here but its cause was not diagnosed. Plausibly llama-bench allocates a second context for the decode test; that is unverified.

| Depth, KV | First plateau (MB) | Process peak (MB) |
|---|---:|---:|
| 32K, q8_0 | ~808 | 1,406 |
| 64K, q8_0 | ~1,388 | 2,533 |
| 128K, q8_0 | ~2,552 | 4,789 |
| 128K, f16 | ~4,473 | 8,631 |

The kernel session now reports both numbers in [m5-nax-kernels](m5-nax-kernels.md), as a "single-context plateau / process peak" pair. Their process peaks match the table above exactly. Their plateau values (787 / 1,323 / 2,415 / 4,338 MB) are 3–5% below the top of each plateau in the raw log. They probably summarize the plateau differently, for example as a mean; not checked.

Adding the weights back to the first plateau gives roughly 5.3 GB for llama.cpp q8_0 at 128K. For comparison: 3.5 GB for Ring-KV q8 and 7.9 GB for the stock bf16 baseline. That 5.3 GB is derived arithmetic, not a measurement.

## Benchmark matrix (measured 2026-12-01)

Command: `uv run python -m experiments.benchmarks.streaming_suite.paper_matrix --phase main`, about 9 h of GPU time in total. Report: `uv run --with matplotlib python -m experiments.benchmarks.streaming_suite.paper_report --phase main`. Full tables (per-axis, paired differences, per-seed, efficiency) are in `experiments/benchmarks/results/streaming_suite/paper/main/report/tables.md` and `stats.json`. Figures 23–26 are in `wiki/report/figures/`. Paper section: `wiki/report/sections/04b_longhorizon_ablation.tex`.

### Quality

95% bootstrap CIs; Vending is mean ± s.d. over 3 seeds.

| Condition | EMem acc. (n=200) | ProAgent F1 (n=200) | Pro precision / recall / false alarm | Vending net worth |
|---|---:|---:|---:|---:|
| ReAct-FC (baseline) | 67.0% [60.7, 72.9] | 0.624 [0.469, 0.651] | 0.786 / 0.518 / 0.133 | $506 ± 115 |
| +Ring | 35.4% [28.9, 42.1] | **0.678** [0.594, 0.756] | 0.817 / 0.580 / 0.130 | $655 ± 89 |
| +Ring+Mem | 52.3% [45.4, 58.9] | 0.673 [0.593, 0.740] | 0.677 / 0.670 / 0.323 | **$863** ± 209 |
| **TinyJarvis** | 76.8% [71.1, 82.5] | 0.437 [0.333, 0.526] | 0.647 / 0.330 / 0.186 | $839 ± 364 |
| TJ−Ring | **78.1%** [72.3, 83.6] | 0.539 [0.390, 0.573] | 0.603 / 0.488 / 0.314 | $651 ± 347 |

Paired bootstrap differences (2,000 resamples):

| Comparison | EMem (points) | ProAgent (F1) |
|---|---|---|
| +Ring − baseline | −31.7 [−37.9, −25.0] | +0.114 [+0.032, +0.203], p=0.009 |
| +Ring+Mem − +Ring | +16.9 [+9.5, +24.2] | −0.005 [−0.087, +0.083] |
| TinyJarvis − +Ring+Mem | +24.5 [+17.0, +32.1] | −0.236 [−0.350, −0.131] |
| **TinyJarvis − baseline** | **+9.8 [+2.2, +17.3], p=0.016** | −0.127 [−0.257, +0.005], p=0.057 |
| TinyJarvis − TJ−Ring | −1.3 [−8.0, +5.5], p=0.71 | −0.051 [−0.183, +0.077], p=0.41 |

EMem accuracy by memory axis:

| Condition | Single-Hop | Multi-Hop | Induction | Spatial | Temporal | Logical | Adversarial |
|---|---:|---:|---:|---:|---:|---:|---:|
| ReAct-FC | 75% | 54% | 29% | 76% | 57% | 77% | 100% |
| +Ring | 19% | 4% | 14% | 27% | 32% | 54% | 100% |
| +Ring+Mem | 78% | 18% | 7% | 71% | 39% | 52% | 96% |
| TinyJarvis | 97% | 57% | 71% | 74% | 64% | 71% | 100% |
| TJ−Ring | 81% | 75% | 68% | 93% | 57% | 71% | 100% |

Vending per seed (net worth): baseline $639 / $440 / $440. +Ring $611 / $757 / $597. +Ring+Mem $994 / $623 / $973. TinyJarvis $577 / $1,254 / $686. TJ−Ring $442 (day 29) / $1,052 / $460 (day 20). The two TJ−Ring episodes used up the shared 240-turn budget after 318 and 255 tool calls.

### Cost during the runs

| Bench | Condition | Peak footprint | MLX transient peak | Max context | Decode tok/s (all / last 25%) | Prefill tok/s | Wall |
|---|---|---:|---:|---:|---:|---:|---:|
| EMem | ReAct-FC | 6.93 GB | 6.80 GB | 86,339 | 24.3 / 24.0 | 492 | 667 s |
| EMem | TinyJarvis | 3.58 GB | 3.50 GB | 16,384 | 41.3 / 41.4 | 966 | 3,075 s |
| EMem | TJ−Ring | 6.72 GB | 7.08 GB | 87,446 | 23.9 / 20.4 | 455 | 4,731 s |
| ProAgent | ReAct-FC | 12.66 GB (guard stop) | 14.39 GB | 232,425 | 19.1 / 15.3 | 313 | 2,179 s |
| ProAgent | +Ring | 3.89 GB | 3.94 GB | 16,384 | 41.0 / 41.0 | 1,023 | 818 s |
| ProAgent | TinyJarvis | 3.66 GB | 3.65 GB | 16,384 | 40.2 / 40.2 | 957 | 2,976 s |
| ProAgent | TJ−Ring | 12.77 GB (guard stop) | 14.45 GB | 233,532 | 25.3 / 16.3 | 303 | 4,846 s |
| Vending | ReAct-FC | 3.77 GB | 3.66 GB | 21,812 | 41.3 / 38.7 | 777 | 696 s |
| Vending | TinyJarvis | 3.62 GB | 3.75 GB | 16,384 | 41.1 / 40.9 | 962 | 1,199 s |
| Vending | TJ−Ring | 5.39 GB | 6.24 GB | 75,772 | 32.6 / 26.5 | 487 | 2,980 s |

Every Ring-KV cell had a footprint of 3.6–3.9 GB and decoded at 40–42 tok/s. The full table is in `tables.md`. Both growing-cache conditions hit the 12 GiB process guard at about 232K tokens of participant p013, just under the model's 262K trained window. Their last 25 p013 checkpoints (15 positive) are scored as missed. On the 175 checkpoints every condition answered, F1 is: baseline 0.624, +Ring 0.667, +Ring+Mem 0.686, TinyJarvis 0.387, TJ−Ring 0.536.

### Findings

- **EMem: the REPL is what beats full context.** A bounded window alone loses old facts (Multi-Hop 4%). The memory folder recovers point lookups but not counting (Induction 7%). The REPL turns aggregation into exact log scans (Induction 71%). TinyJarvis beats the full-context baseline by 9.8 points. Removing Ring-KV from TinyJarvis makes no significant quality difference but doubles memory and takes 1.5× the time.
- **ProAgent: timing needs only the recent window, and the full tool loop over-abstains.** +Ring is the best condition and beats full context. TinyJarvis is the worst: 197/200 replies parse, but it answers "no" on 146 checkpoints, against 129 for +Ring and 100 for +Ring+Mem. +Ring+Mem uses the same agent prompt, so it is the REPL tool loop that makes the 4B conservative. This reproduces the M4 Pro observation in [evaluation](../design/evaluation.md) and supports the two-speed design: a tool-free trigger over the resident window, with tools only after a positive trigger.
- **Vending:** every Ring-KV condition beat the baseline on at least 2 of 3 seeds, and +Ring+Mem on all 3. Three seeds cannot separate the top conditions, so no significance is claimed. 30 days streamed only 14–76K tokens, so this benchmark mainly tests tool use, not memory pressure.
- **Memory and speed:** the in-run curves (fig 25) follow the controlled sweep. Ring-KV conditions are flat; growing-cache conditions add about 32 KiB/token plus attention transients, and decode falls to about 15 tok/s by 230K tokens.

### Bugs fixed on the way (the baseline had never run)

- The `react_unbounded` stream's `cache_bytes` recursed forever.
- `agent.close()` tried to save the stock KV cache, and `save_stream` then stat-ed a file that was never written.
- `full_unbounded` (TinyJarvis − Ring) did not exist; `build_replay_agent` dropped memory tools whenever the cache was unbounded. All fixed in `experiments/benchmarks/streaming_suite/`; `core/` is unchanged.

## Unverified

- Absolute scores are not comparable to the M4 Pro streaming-suite table in [evaluation](../design/evaluation.md). `core/env/` is missing from this checkout, so the `[OBS]` formatter is a replay-only stand-in (`experiments/benchmarks/streaming_suite/_env_compat.py`) that is not byte-identical to the original. All conditions here use the same stand-in.

## Artifact availability checked 2026-12-02

Figures 23–26 are present under `wiki/report/figures/`; figure 23 includes Vending-Bench alongside EMemBench and ProAgentBench. Their local modification timestamps are 2026-12-02 10:19:28, which does not establish when they were generated. The documented raw-results directory `experiments/benchmarks/results/streaming_suite/paper/` is absent from this checkout, so freshness against raw runs cannot be verified here. These figures describe the previously recorded benchmark matrix; no rerun after today's note-reinjection change was performed in this session. (filesystem/source inspection, 2026-12-02)

## Paper-format figures (2026-12-02)

Asked for by the user (2026-12-02): copies of figures 23, 25 and 26 that look like plain matplotlib plots (white background, boxed axes, a standard framed legend, no cards or feature chips), with the sub-header "Qwen3.5-4B (4-bit MLX) on Apple M5". Code: `experiments/benchmarks/streaming_suite/paper_figs.py`, called from `paper_report.py`'s `main()`, which now also writes `fig23_longhorizon_quality_paper`, `fig25_inrun_memory_decode_paper` and `fig26_context_sweep_paper` as `.png` and `.pdf`. The original figures and the LaTeX section are unchanged.

**Condition names in these figures (user, 2026-12-02).** Every condition except the baseline is TinyJarvis with a different feature set; "Ring" is TinyJarvis's pre-allocated KV cache.

| Condition id | Old figure name | Paper-format name |
|---|---|---|
| `react_unbounded` | Baseline | ReAct, full context (baseline) |
| `kv_only` | +Ring | TinyJarvis + Pre-allocated KV |
| `no_repl` | +Ring +Mem | TinyJarvis + Pre-allocated KV + Search tools |
| `full` | TinyJarvis | TinyJarvis + Pre-allocated KV + Search tools + REPL |
| `full_unbounded` | TinyJarvis −Ring | TinyJarvis + Search tools + REPL, w/o StreamingLLM |

In fig26 the sweep configurations are named the same way: "Stock mlx-lm: growing KV" (bf16, 8-bit), "TinyJarvis: pre-allocated 16K KV" (8-bit default, bf16, 4-bit), and "Pre-allocated 16K KV, 8-bit, w/o our attention kernels".

**Decode-line endpoints in the paper-format fig25 (user, 2026-12-02).** Decode speed is a median per bin of fed tokens (2,048 wide, 8,192 for runs past 150K) and the original figure draws each median at its bin centre, so a decode line started half a bin after the footprint line and stopped short of it. The paper-format figure draws the first and last bin at the run's first and last fed token whenever the gap is under two bins; the values are unchanged. A longer gap is left as measured: on the EMemBench episode the decode lines start near 42–45K.

**Why EMemBench decode starts late and ProAgentBench does not (code inspection, 2026-12-02).** In these replays the model only generates inside `probe_without_polluting`; the agent's own turns are off (`think_interval_s=1e9`), so the stream between probes is prefill only and has no decode timing.
- **EMemBench** asks questions at two points per episode: step `min(250, steps // 2)` and the last step (`build_emembench_crafter_benchmark` in `emem_crafter.py`; the local `qa_200.jsonl` has 11 questions at step 250 and 39 at the end for seed 23). Step 250 of 500 is about 42K fed tokens, which is where the decode lines begin. The decode "curve" in fig25 is therefore two clusters of readings (around step 250 and at the end) joined by a line; nothing was measured in between.
- **ProAgentBench** asks at checkpoints spread over the whole session (locally, p013 has 107 checkpoints from event 43 to event 1397 with at most 75 events between two), so decode readings exist from near the start to the end.
- The token axis keeps advancing during question probes although the KV state is rolled back afterwards: `StreamingLLM.fed` is not decremented by `rollback`. That is why tool-using conditions extend further right at each question cluster.
- Not checked against the M5's raw timing rows, which are not on this machine. The local benchmark data is dated 2026-11-29, a day before the regenerated data the matrix used; the two-point question schedule comes from the generator code, which is the same.

**Status of the files.** The raw results are not on the M4 Pro where this was done, so:

- `wiki/report/figures/fig23_longhorizon_quality_paper.{png,pdf}` is drawn from the numbers recorded in the Quality table and the per-seed Vending line above (rounded as recorded there), not from the raw files.
- Figures 25 and 26 in paper format are **not** in `wiki/report/figures/` yet. Previews exist in `experiments/benchmarks/figures/paper_preview/` (gitignored). Their curves were traced from the pixels of the existing PNGs (`trace.py`, `preview.py` in that folder), so they are approximate and are for judging the styling only. The traced 128K values agree with the sweep table above (footprint 7.76 / 5.94 / 3.45 GiB, decode 14.7 / 9.8 / 41.0 tok/s), and curve starts hidden under other lines are estimated.
- To produce the real files, run the report command above on the M5, where `experiments/benchmarks/results/streaming_suite/paper/` exists. `paper_figs.py` reads the raw results there through the same extraction as the original figures. That path has only been exercised here with the traced data repacked into the raw schema.

## Related

- [Evaluation](../design/evaluation.md)
- [M5 NAX kernels](m5-nax-kernels.md)
- [Inference runtime](../design/inference-runtime.md)
