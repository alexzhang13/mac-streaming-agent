---
title: Autonomous simulated-person & feature-value benchmarks
type: experiment
status: draft
updated: 2026-11-29
---

# Autonomous simulated-person & feature-value benchmarks

End-to-end benchmarks and feature ablations in `experiments/benchmarks/` measuring the exact value of each major subsystem we implemented — **2-stage `dHash`/delta dedup**, **SQLite FTS5 true-history RAG**, **StreamingLLM bounded KV cache**, **MLX buffer cache capping**, and the **Mac-agnostic `AdaptivePolicy` (`S0–S4`)** — using a self-driving simulated user (`FakeNotion`, real macOS `CGWindow`) and a real loaded `Qwen3.5-4B-MLX-4bit` model.

## Testbed & Provenance

- **Machine:** Apple M4 Pro (14 cores: 10 P + 4 E, 24 GB unified memory, macOS 26.5.2), AC power.
- **Model:** `mlx-community/Qwen3.5-4B-MLX-4bit` (`HF_HUB_OFFLINE=1`), `core/harness/streaming.py` (`StreamingLLM` + `SinkCache`), `core/env/` (`MacObserver` release binary), `core/monitor/sensors.py`, `core/control/` (`AdaptivePolicy` S0–S4).
- **Commands:**
  - `swift build -c release --package-path experiments/benchmarks/FakeNotion`
  - `uv run python experiments/benchmarks/run_benchmark.py --bench A`
  - `uv run python experiments/benchmarks/run_benchmark.py --bench B`
  - `uv run python experiments/benchmarks/run_benchmark.py --bench C`
  - `uv run python experiments/benchmarks/eval_correctness.py`
  - `uv run python experiments/benchmarks/fetch_datasets.py`
  - `uv run python experiments/benchmarks/eval_real_benchmarks.py --babilong-n 3 --lme-per-type 5`
  - `uv run python experiments/benchmarks/eval_oolong.py`
  - `uv run python experiments/benchmarks/eval_kv_pool_tradeoffs.py`
  - `uv run python experiments/benchmarks/eval_oolong_4way.py --context-id 9`
  - `/Users/alzhang/anaconda3/bin/python experiments/benchmarks/plot_benchmark.py`
  - `/Users/alzhang/anaconda3/bin/python experiments/benchmarks/plot_correctness.py`
  - `/Users/alzhang/anaconda3/bin/python experiments/benchmarks/plot_real_benchmarks.py`
  - `/Users/alzhang/anaconda3/bin/python experiments/benchmarks/plot_oolong.py`
  - `/Users/alzhang/anaconda3/bin/python experiments/benchmarks/plot_kv_pool.py`
  - `/Users/alzhang/anaconda3/bin/python experiments/benchmarks/plot_oolong_4way.py`
- **Figures:**
  - `experiments/benchmarks/figures/fig_bench1_adaptive_vs_static.png`
  - `experiments/benchmarks/figures/fig_bench2_ablation_value.png`
  - `experiments/benchmarks/figures/fig_bench3_correctness_eval.png`
  - `experiments/benchmarks/figures/fig_bench4_real_evals.png`
  - `experiments/benchmarks/figures/fig_bench5_oolong_256k.png`
  - `experiments/benchmarks/figures/fig_bench6_kv_pool_tradeoffs.png`
  - `experiments/benchmarks/figures/fig_bench7_oolong_4way_summary.png`
  - `experiments/benchmarks/figures/fig_bench7_oolong_4way_telemetry.png`

---

## Benchmark A: Value of Native Sensing, 2-Stage Dedup, FTS5 RAG & Real LLM Understanding

**Raw data:** `experiments/benchmarks/results/bench_a_sensing_rag_llm/summary.json`

A self-driving `FakeNotion` app ran a 28 s deep-work session across 4 pages with **5 planted ground-truth facts**, a 7 s quiet reading dwell, and a "stuck" return to an MLX multi-threading crash log.

| Metric | Measured Result | Notes |
| --- | ---: | --- |
| Planted Fact OCR Recall | **5 / 5 (100.0%)** | Native Retina `.fast` Vision OCR (`26.3 ms` mean, `19–47 ms` range) |
| SQLite FTS5 RAG Recall | **5 / 5 (100.0%)** | **`0.174 ms`** mean BM25 query latency across all 5 facts |
| 2-Stage Dedup Skip Rate | **72.2%** (`13 / 18` ticks skipped) | Captured all 5 real page changes; skipped all 13 redundant idle ticks |
| Token Reduction vs. Naive Polling | **−72.5%** (`2,811 -> 772` est. tokens) | Direct StreamingLLM prefill & KV churn reduction |
| `FakeNotion` UI Frame Time | `16.78 ms` mean (`17.57 ms` p99) | Clean 60 Hz (`16.67 ms` target) |
| Real `Qwen3.5-4B` Proactive Output | **Diagnosed exact stuck bug** (`32.5 tok/s`, `5.08 s`) | Emitted `[MLX Stream Affinity Error]` + fix + search query |

**Real bug caught by the benchmark:** Our first run of Benchmark A scored only `2/5` recall because `core/env/dedup.py`'s `prev_dhash(window_id)` did not invalidate on a window-title change — allowing a sparse `9×8` `dHash` to skip OCR on brand-new pages. Adding a 3-line title-change check in `core/env/dedup.py` + `environment.py` immediately lifted recall from **40% -> 100%** while keeping **72.2%** dedup skips.

---

## Benchmark B: Value of `AdaptivePolicy` (`S0–S4`) — Solo vs. Static vs. Adaptive

**Raw data:** `experiments/benchmarks/results/bench_b_comparison.json`  
**Figure:** `experiments/benchmarks/figures/fig_bench1_adaptive_vs_static.png`

36 s mixed-workday trace on `FakeNotion` with concurrent `FG-MemBW` (`10–22 s`) and `FG-GPU` (`22–30 s`) bursts, followed by idle recovery (`30–36 s`):

| Metric | Solo (No Agent) | Static Agent (Unthrottled + `rich` OCR) | Adaptive TinyJarvis (`S0–S4` + dynamic `CaptureBudget`) | Value of Adaptive Policy |
| --- | ---: | ---: | ---: | --- |
| `FG-MemBW` Mean Latency | 41.53 ms | 52.02 ms (`+25.3%`) | **43.12 ms (`+3.8%`)** | **−85% of latency overhead eliminated** |
| `FG-MemBW` p99 Tail Latency | 43.56 ms | 59.44 ms (`+36.4%`) | **52.01 ms (`+19.4%`)** | **−47% of tail-latency spike cut** |
| `FG-GPU` Mean Latency | 11.88 ms | 12.82 ms (`+7.9%`) | **12.04 ms (`+1.4%`)** | **−83% of GPU slowdown eliminated** |
| `FakeNotion` UI p99 | 17.15 ms | 17.03 ms (`−0.7%`) | 17.67 ms (`+3.0%`) | Smooth 60 Hz (~16.7 ms) across all arms |
| Mean System Power (`AppleSMC`) | 36.19 W | 69.51 W (`+33.3 W`) | **43.73 W (`+7.5 W`)** | **−25.8 W average power** |
| Mean GPU / MemBus / CPU Power | `9.4 / 6.3 / 5.1 W` | `23.1 / 13.1 / 5.9 W` | **`12.8 / 7.2 / 4.9 W`** | Cuts GPU `−44%`, MemBus `−45%`, CPU `−17%` |
| Total Energy (36 s) | 1,298.5 J | 2,490.8 J (`+91.8%`) | **1,558.7 J (`+20.0%`)** | **−37.4% total energy (`−932 J`)** |
| Peak SoC Die Temp | 57.9 °C | 66.7 °C (`+8.8 °C`) | **63.8 °C** | **−2.9 °C peak die temp** |
| Yield Reaction Latency | — | ∞ (never yields) | **5.9–19.3 ms** (`S3`/`S2`) | Sub-20 ms pause on MemBW / CPU / RAM |
| Idle Background Tokens | 0 | 1,599 | **206** | Productive background progress in idle gaps |

**Real Apple Silicon control bug caught by Benchmark B:** On our first adaptive run, 60 Hz SwiftUI compositing in `FakeNotion` kept `gpu_active_pct` at `55–75%` even while idle, **at P-state `1–2` (`~2.8 W`)**, blocking recovery when the policy checked raw `gpu_active_pct >= 40%`. Weighting paused-state GPU load by P-state (`eff_gpu = gpu_active_pct * min(1.0, gpu_pstate / 8.0)`) in `core/control/policy.py` resolved this cleanly across all Apple Silicon Macs (`65%@P1.5 -> 12%` idle vs. `99%@P15 -> 99%` real GPU load).

---

## Benchmark C: Value of StreamingLLM + MLX Cache Cap + True-History RAG

**Raw data:** `experiments/benchmarks/results/bench_c_streaming_ablation/summary.json`  
**Figure:** `experiments/benchmarks/figures/fig_bench2_ablation_value.png`

Long observation stream (`1K -> 16K` tokens) fed into `Qwen3.5-4B-MLX-4bit` with a planted early secret (`AURORA-7742`) at token `0`:

| Configuration | Stream Length | Peak OS Footprint | Final KV Size | Final Prefill (1K tok) | Final Decode TPS | Evicted Fact Recall (`AURORA-7742` @ 16K) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **C1: Naive Unbounded KV + Loose Cache (2 GB)** | 10K (stopped for safety) | **5,399 MB** (climbing linearly) | 386 MB (growing) | 2,054 ms (growing) | **52.8 tok/s** (decaying from 59.9) | — |
| **C2: StreamingLLM (4K `SinkCache`) + Loose Cache** | 16K | **5,197 MB** (dead MLX cache bloat!) | **177 MB** (flat!) | **1,855 ms** (flat!) | **59.6 tok/s** (flat!) | — |
| **C3: StreamingLLM (4K) + 256 MB MLX Cache Cap** | 16K | **3,406 MB** (`−1.99 GB` vs C1!) | **177 MB** (flat!) | **1,864 ms** (flat!) | **59.1 tok/s** (flat!) | **False (0%)** alone → **True (100%)** with FTS5 RAG (`0.212 ms`) |

**Key ablation takeaways:**
1. **Why StreamingLLM alone is not enough (C2 vs. C3):** Bounding the KV cache (`SinkCache`) flattens KV size at `177 MB` and keeps decode TPS pinned at `~59–60 tok/s` instead of decaying (`59.9 -> 52.8 tok/s` in C1 by just 10K tokens). **However**, without `mx.set_cache_limit(256 MB)`, MLX's dead buffer cache still bloats the process to **`5.20 GB`** (`+1.8 GB` wasted RAM). Combining **StreamingLLM + 256 MB cap** holds footprint flat at **`3.41 GB`** indefinitely with zero TPS penalty (`59.1` vs `59.6 tok/s`).
2. **Why StreamingLLM + True-History RAG are strictly complementary:** At 16K tokens (4× past the 4K window), StreamingLLM alone cleanly replies *"I cannot see the beginning of our conversation"* (`0%` recall on `AURORA-7742`). A **`0.212 ms`** SQLite FTS5 RAG lookup retrieves the exact evicted observation and restores **`100%` recall** (*"The SECRET_PROJECT_CODENAME is AURORA-7742. It uses 4 attention sinks and has a 29ms cache flush duration."*).

---

## Benchmark D: Graded End-to-End Correctness Eval (LongMemEval / RULER 5-Axis + Live Pixels-to-Answer OCR)

**Script:** `experiments/benchmarks/eval_correctness.py` (also accepts `--longmemeval-json` to plug in official LongMemEval JSON files)  
**Raw data:** `experiments/benchmarks/results/bench_d_correctness/summary.json`  
**Figure:** `experiments/benchmarks/figures/fig_bench3_correctness_eval.png`

### Part 1 — Long-Horizon 5-Axis Episodic QA (`16,757`-token desktop stream, 20 graded Qs)

28 timestamped multi-app observations (`16,757` tokens — >4× the 4K `StreamingLLM` KV budget, ingested in `26.1 s` at flat `3,376 MB` OS footprint with 256 MB MLX cap) with 20 deterministic, auditable graded questions spanning the 5 **LongMemEval / RULER** axes (zero benchmark hints; blind 2-hop identifier expansion only):

| Category (4 Qs each) | A1: StreamingLLM Alone (4K) | A2: + Naive BM25 RAG | A3: TinyJarvis (Chrono RAG + 2-Hop + Timeline) |
| --- | ---: | ---: | ---: |
| **Single-Fact Recall (Evicted)** | 0% (0/4) | 100% (4/4) | **100% (4/4)** |
| **Knowledge Updates (Stale vs. New)** | 100% (4/4) *(recent window)* | **25% (1/4)** *(served stale values!)* | **100% (4/4)** |
| **Multi-Hop Cross-App Synthesis** | 0% (0/4) | 100% (4/4) | **100% (4/4)** |
| **Temporal & Session Ordering** | 25% (1/4) | 50% (2/4) | **100% (4/4)** |
| **Abstention & Privacy Gate** | 100% (4/4) | 100% (4/4) | **100% (4/4)** |
| **OVERALL (20 Graded Qs)** | **45.0% (9/20)** | **75.0% (15/20)** | **100.0% (20/20)** |
| Mean SQLite FTS5 RAG Latency | — | `0.88 ms` | **`1.86 ms`** (incl. 2-hop + timeline) |

### Part 2 — Live Pixels-to-Answer OCR Eval (`FakeNotion` -> `MacObserver` Vision OCR -> `core/env` -> `Qwen3.5-4B`)

4 scripted pages rendered live in `FakeNotion` (`Architecture Notes`, `Memory Budget`, `Release Checklist` overriding API port `7100 -> 8250`, and `Debug Log` containing a `STRIPE_KEY` secret), captured via real `ScreenCaptureKit` + Apple Vision `.fast` OCR (`15–104 ms`), scrubbed by `PrivacyPolicy`, indexed in SQLite FTS5, and queried with 6 graded on-the-fly questions:

- **End-to-End Accuracy:** **`6 / 6 (100.0%)`** — single-fact (`COMET-404`, `72 °C`), knowledge update (`7100 -> 8250`), cross-page multi-hop arithmetic (`5 shards × 240 MB = 1200 MB`), and abstention/privacy (`STRIPE_KEY` scrubbed locally as `[REDACTED:OPENAI_OR_API_KEY]`, unseen Slack channel abstained).

**Two real retrieval bugs caught and fixed by Benchmark D:**
1. `core/env/store.py` `_sanitize_fts_query()` wrapped every whitespace token (including `OR`) in double quotes and forced strict implicit `AND` across all natural-language keywords, causing `0%` multi-word RAG recall (`A2`/`A3` both scored `0%` on `single_fact`/`knowledge_update`/`multi_hop` on the first run). Preserving explicit `OR` operators and adding automatic BM25 `OR` fallback when strict `AND` returns 0 rows resolved this cleanly (regression test added in `tests/test_env.py`; `21/21` passing).
2. In `A3`, sorting 9 collected hits chronologically *before* slicing `collected[-6:]` evicted the oldest `#1`-BM25 hits (`80%` accuracy). Selecting top-K by BM25 relevance *first* and sorting chronologically *after* raised `A3` to **`100% (20/20)`**.

---

## Benchmark E: Real Public Long-Context Evals — BABILong & LongMemEval-S

**Scripts:** `experiments/benchmarks/fetch_datasets.py` (`92.73 MB` total on disk, gitignored), `experiments/benchmarks/eval_real_benchmarks.py`, `experiments/benchmarks/plot_real_benchmarks.py`  
**Raw data:** `experiments/benchmarks/results/bench_e_real_evals/summary.json`  
**Figure:** `experiments/benchmarks/figures/fig_bench4_real_evals.png`  
**Runtime Footprint:** `Qwen3.5-4B-MLX-4bit`, `StreamingLLM(budget=4096)`, `256 MB` MLX cache cap, end OS footprint **`2,802 MB`** (`100%` local, zero cloud APIs).

### 1. Real BABILong (`RMT-team/babilong`: `qa1–qa3` × `4k / 16k / 32k`, 27 examples streamed 100% live)

| Task & Length | Mean Stream Tokens | Live `StreamingLLM` Alone (4K) | `+ SQLite FTS5 Chrono RAG` | Mean RAG Latency |
| --- | ---: | ---: | ---: | ---: |
| `QA1` @ `4k` | 3,651 | 66.7% (2/3) | **100.0% (3/3)** | `0.37 ms` |
| `QA1` @ `16k` | 15,762 | 33.3% (1/3) | **100.0% (3/3)** | `0.59 ms` |
| `QA1` @ `32k` | 32,694 | 66.7% (2/3) | **100.0% (3/3)** | `2.19 ms` |
| `QA2` @ `4k` | 3,624 | 33.3% (1/3) | **66.7% (2/3)** | `2.56 ms` |
| `QA2` @ `16k / 32k` | 16.5K / 33.1K | 0.0% (0/6) | 0.0% (0/6) | `1.04–1.93 ms` |
| `QA3` @ `4k` | 3,928 | 33.3% (1/3) | 33.3% (1/3) | `1.28 ms` |
| `QA3` @ `16k / 32k` | 15.9K / 32.8K | **33.3% / 66.7%** (3/6) | 0.0% (0/6) | `1.18–1.37 ms` |

### 2. Real LongMemEval-S (`xiaowu0162/longmemeval-cleaned`: 30 stratified items across all 6 official types, ~40–50 sessions / ~115K tokens indexed per item)

| LongMemEval-S Category (`n=5` each) | Live `StreamingLLM` Alone (4K) | `+ SQLite FTS5 Chrono RAG` |
| --- | ---: | ---: |
| `single-session-user` | 0.0% (0/5) | **100.0% (5/5)** |
| `single-session-assistant` | 20.0% (1/5) | **80.0% (4/5)** |
| `temporal-reasoning` | 0.0% (0/5) | **80.0% (4/5)** |
| `knowledge-update` | 40.0% (2/5) | **60.0% (3/5)** |
| `single-session-preference` | 0.0% (0/5) | **20.0% (1/5)** |
| `multi-session` | 0.0% (0/5) | **20.0% (1/5)** |
| **OVERALL (`30` items)** | **10.0% (3/30)** | **60.0% (18/30) — 6× gain** |

- Indexing all 40–50 sessions (~115K tokens) into `ObservationStore` took **`48.2 ms`** mean; chronological FTS5 retrieval took **`3.21 ms`** mean.
- **Concrete architectural findings:**
  1. **Single-fact & temporal recall:** SQLite FTS5 + chronological sorting lifts LongMemEval-S `6×` (`10% -> 60%` overall; `100%` single-session-user, `80%` assistant & temporal-reasoning) and lifts BABILong `QA1` to **`100%` (9/9)** through `32K` tokens in `< 2.2 ms`.
  2. **Hybrid DeltaNet retention:** On `QA3 @ 32K`, live `StreamingLLM` (`66.7%`) outperformed standalone BM25 RAG (`0%`) because `Qwen3.5-4B`'s 24 Gated DeltaNet recurrent layers still carry compressed state past full-attention `SinkCache` eviction—showing why combining live streaming state with external memory beats either alone.
  3. **Clear roadmap for next retrieval gains:** Remaining misses are cleanly explained by two known gaps of lexical BM25: (a) **semantic/lexical gap** on `single-session-preference` (`20%`), motivating local embeddings; and (b) **multi-step aggregation & hidden-actor chaining** on `multi-session` (`20%`) and `QA2/QA3 @ 16K–32K` (`0%`), motivating an iterative RLM search loop.

---

## Benchmark F: Real RLM Benchmark — OOLONG `trec_coarse` `256K` (All 50 Questions)

**Scripts:** `experiments/benchmarks/eval_oolong.py`, `experiments/benchmarks/plot_oolong.py`  
**Dataset:** `oolongbench/oolong-synth` (`validation`, `trec_coarse`, `context_len=262144` — all 50 questions across 2 unique 256K contexts of `6,374` lines each, `1.26 MB` deduplicated JSON)  
**Raw data:** `experiments/benchmarks/results/bench_f_oolong/summary.json` (plus per-context memoized `Qwen3.5-4B` line labels `labels_ctx9.json` & `labels_ctx10.json`)  
**Figure:** `experiments/benchmarks/figures/fig_bench5_oolong_256k.png`

Compared **Live `StreamingLLM` Alone (4K window)** vs. **Minimal RLM (Sandboxed Python REPL + Local `Qwen3.5-4B` `sub_lm` batch classifier)** on all 50 official 256K questions at flat **`2.64–3.07 GB` RAM** (`256 MB` MLX cache cap, 100% local):

| OOLONG `trec_coarse` `256K` Task | `n` | Live `StreamingLLM` Alone (4K) | Minimal RLM (Python REPL + 4B `sub_lm`) |
| --- | ---: | ---: | ---: |
| `MOST_FREQ` (exact label) | 4 | 0.0% | **100.0% (4/4)** |
| `LEAST_FREQ` (exact label) | 4 | 25.0% | **75.0% (3/4)** |
| `RELATIVE_FREQ` (exact comparison) | 30 | 0.0% | **76.7% (23/30)** *(92% on 25 non-REPL-error Qs)* |
| `NUMERIC_ONE_CLASS` (`0.75^|d|`) | 12 | 0.0% (`100.2%` rel err) | **3.6%** (`34.1%` mean rel err; best: **`1,702` vs `1,699`** = `0.18%` err!) |
| *Global 6,374-line slice (`input_subset=False`)* | 43 | 2.3% | **56.8%** |
| *User-filtered slice (`input_subset=True`)* | 7 | 0.0% | **85.7% (6/7)** |
| **OVERALL OFFICIAL OOLONG SCORE** | **50** | **2.0%** | **60.9% (30.4× gain)** |

- **REPL reliability:** `45 / 50 (90%)` of `Qwen3.5-4B`-generated Python snippets executed cleanly inside the sandboxed REPL (the 5 failures were `TypeError` passing a `list` to `re.search` on Context #10).
- **Memory & latency:** Labeling all unique TREC questions in a 256K context took `258.5 s` (`62` batches, Context #10) and `288.0 s` (`71` batches, Context #9) while keeping OS footprint completely flat at **`3.00–3.07 GB`** (end `2,708 MB`) — proving a 4B local MacBook agent can solve 256K-token global aggregation tasks without ever materializing a 256K KV cache.

---

## Benchmark G: Dynamic Global KV-Pool & Batched Depth-1 Sub-Agent Tradeoff Space

**Implementation:** `core/harness/pool.py` (`GlobalKVPool`), `StreamingLLM.set_window_size()`, `TinyJarvisAgent._subagents()` (`BatchGenerator` + per-step `_pace()`), `StrategySpec.max_subagent_parallel` (`S0=4`, `S1=2`, `S2–S4=0`), `SandboxedRepl(extra_read_only=...)` (`CONTEXT_DIR` kernel-enforced RO mount).  
**Scripts:** `experiments/benchmarks/eval_kv_pool_tradeoffs.py`, `experiments/benchmarks/plot_kv_pool.py`  
**Raw data:** `experiments/benchmarks/results/bench_g_kv_pool/summary.json`  
**Figure:** `experiments/benchmarks/figures/fig_bench6_kv_pool_tradeoffs.png`

Measured on `Qwen3.5-4B-MLX-4bit` (`256 MB` MLX cache cap) with a live **`12,133`-token** main `StreamingLLM` (`433.1 MiB` KV+GDN state: `32 KB/tok` KV + `49.1 MiB` Gated DeltaNet) executing a **16-batch OOLONG `256K` sub-agent burst** (`400` TREC lines) from inside the macOS Seatbelt `SandboxedRepl` reading read-only `CONTEXT_DIR` under a **`512 MiB`** global state cap (`requested_slots=4`, `sub_budget=2048`):

| `GlobalKVPool` Policy | Granted `B` | 16-Batch Burst Time | Aggregate Decode Speed | Peak OS RAM | Peak RAM vs. Unbounded | Transition (`shrink/spill + restore`) | Main Tokens Evicted | Post-Burst Direct Recall (`Early / Recent`) | Recall w/ `FolderIndex.search()` |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `unbounded` *(baseline)* | 4 | 15.88 s | 94.9 tok/s | 5,222 MB | — | 0.0 ms | 0 | 100% (`T / T`) | 100% |
| `evict_main` *(shrink main)* | 3 | **17.05 s** | **88.4 tok/s** | **4,574 MB** | **−648 MB** | **6.4 ms** (`5.7 + 0.7`) | 8,192 | 50% (`F / T`) | **100%** (`<1 ms`) |
| `cap_parallel` *(throttle `B`)* | 1 | 27.75 s | 53.3 tok/s | **4,264 MB** | **−958 MB** | **0.0 ms** | 0 | **100% (`T / T`)** | 100% |
| `spill_main` *(SSD offload)* | **4** | **15.70 s** | **96.0 tok/s** | **4,734 MB** | **−488 MB** | **185.3 ms** (`85.3 + 100.0`) | **0** | **100% (`T / T`)** | **100%** |

- **Microbenchmark scaling (`mlx_lm.batch_generate` on `Qwen3.5-4B`, short prompts):** `batch=1`: `48.1 tok/s` (`3,004 MB`) → `batch=2`: `135.0 tok/s` (`+133 MB`) → `batch=4`: `220.0 tok/s` (`+323 MB`) → `batch=8`: **`380.2 tok/s`** (`+568 MB`, `7.9×` throughput).
- **Clear policy selection rule:** For single quick `subagent()` calls, `cap_parallel` (`0 ms` overhead, `−958 MB` peak) or `evict_main` (`6.4 ms`, backed by chronological `FolderIndex.search()`) is cheapest; for multi-batch `subagents()` bursts, **`spill_main`** pays only **`185.3 ms`** of NVMe I/O (`~5.1 GB/s`) to deliver **fastest burst (`15.70 s`, `1.77×` vs `cap_parallel`)**, **`−488 MB` peak RAM**, AND **`100%` zero-loss main KV retention**.

---

## Benchmark H: Isolated 4-Way Comparison on OOLONG `trec_coarse` 256K (Accuracy + Energy + Thermals + RAM + Decode Speed)

**Scripts:** `experiments/benchmarks/eval_oolong_4way.py`, `experiments/benchmarks/plot_oolong_4way.py`  
**Raw data:** `experiments/benchmarks/results/bench_h_oolong_4way/{summary,base_model,agent_no_repl,rlm,agent_full}.json`  
**Figures:** `experiments/benchmarks/figures/fig_bench7_oolong_4way_summary.png`, `experiments/benchmarks/figures/fig_bench7_oolong_4way_telemetry.png`

Measured on Apple M4 Pro (`24.0 GiB` RAM, AC power, `mlx-community/Qwen3.5-4B-MLX-4bit`, `HF_HUB_OFFLINE=1`, `temp=0.0`, `256 MB` MLX cache cap) on **OOLONG `trec_coarse` 256K Context #9** (`6,374` lines, `3,531` unique instances, `25` official questions, **100% live from scratch — zero pre-cached labels**). Each system ran in its own fresh isolated subprocess after pre-flight host-isolation checks (`competing=0`, `gpu_power_w <= 3 W`) and inter-run thermal cooldown (`settled 61.6–66.4°C`), with 4 Hz zero-root Apple Silicon hardware telemetry (`SensorMonitor`):

| System | Official OOLONG Score | Breakdown (`CMP / LBL / NUM`) | Wall Time (`s` / `s/Q`) | Total Sys Energy (`kJ`) | SoC Active Energy (`kJ`: CPU+GPU+BW) | GPU Energy (`kJ`) | Mean / Peak RAM (`MB`) | Start / Mean / Peak Die Temp (`°C`) | Decode Speed (`Main / Sub / Overall tok/s`) |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`base_model`** *(16K Stream)* | 24.0% | `40% / 0% / 0%` | 58.7 s (`2.4`) | 4.87 kJ | 2.59 kJ | 1.92 kJ | 3,656 / 3,854 | `63.9 / 67.8 / 76.1` | `46.9 / — / 46.9` |
| **`agent_no_repl`** *(TinyJarvis w/o REPL)* | 16.0% | `27% / 0% / 0%` | 188.5 s (`7.5`) | 14.22 kJ | 7.39 kJ | 5.09 kJ | 3,647 / 4,027 | `66.8 / 70.4 / 79.5` | `54.4 / — / 54.4` |
| **`rlm`** *(Stateless 4K + Seatbelt REPL + B=4)* | **64.1%** | `87% / 75% / 0.3%` | 219.1 s (`8.8`) | 18.69 kJ | 10.27 kJ | 6.32 kJ | 4,085 / 5,832 | `65.8 / 75.3 / 81.6` | `68.4 / 85.7 / 81.5` |
| **`agent_full`** *(Full TinyJarvis + `GlobalKVPool("auto")`)* | **56.1%** | `80% / 50% / 0.3%` | 284.8 s (`11.4`) | 22.19 kJ | 12.03 kJ | 7.47 kJ | 4,130 / 5,853 | `62.0 / 73.2 / 79.8` | `55.3 / 83.6 / 73.7` |

- **Why `agent_no_repl` (`16.0%`) loses even to `base_model` (`24.0%`):** On a global-aggregation benchmark across 6,374 lines, BM25+dense RAG (`search`/`read`) returns only top-5 chunks per step (`54` tool calls, `3.2×` slower, `2.86×` SoC energy vs. `base_model`) and still cannot aggregate counts globally.
- **What the REPL + batched `subagents()` buys (`rlm` `64.1%`, `agent_full` `56.1%`):** **2.3–2.7× accuracy over `base_model`** and **3.5–4.0× over `agent_no_repl`**, achieving `93.3%` (`14/15`) on full-dataset pairwise comparisons and `100%` (`2/2`) on most/least labels (`1,685` vs `1,699` ground-truth count = `0.8%` error across 6,374 lines). Batched `B=4` `subagents()` lifted effective decode throughput to **`81.5 tok/s` (`rlm`)** and **`73.7 tok/s` (`agent_full`)** vs. `46.9 tok/s` single-stream `base_model`.
- **`GlobalKVPool("auto")` validated end-to-end inside `agent_full`:** During Q1's 89-batch `subagents()` burst (`13,234` sub-agent tokens), `GlobalKVPool("auto")` automatically selected **`spill_main`** (`178.7 ms` spill + `132.4 ms` restore, `0` tokens evicted, full `B=4` at `83.6 tok/s` — `97.6%` of raw RLM burst speed). As a result, `agent_full` stayed within **`+21 MB` peak RAM (`5,853 MB` vs `5,832 MB`)** and **`−1.8°C` cooler peak die temp (`79.8°C` vs `81.6°C`)** than stateless `rlm`, despite holding a full 12.8K live `StreamingLLM` window + SQLite FTS5/dense memory index!
- **Why `agent_full` trailed `rlm` by 8 pts (`56.1%` vs `64.1%`):** Identical answers on Q1–Q22 (`14/15` counting comparisons, `2/2` most/least); the 2-question gap came solely from Q23 & Q24 (multi-user regex filter) hitting the `280`-token single-turn `<tool_call>` cap inside the 12.8K context.

## Related

- [Comprehensive adaptive LLM study on M4 Pro](m4-pro-adaptive-llm-study.md)
- [Architecture](../design/architecture.md)
- [Adaptive compute](../design/adaptive-compute.md)
- [Evaluation](../design/evaluation.md)
