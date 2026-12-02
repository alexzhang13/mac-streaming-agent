---
title: Environment sensing benchmarks
type: experiment
status: draft
updated: 2026-11-29
---

# Environment sensing benchmarks

First measurements of the TinyJarvis screen sensing environment (`core/env/` + compiled Swift `MacObserver` release binary), covering per-tier latency, Apple Vision OCR speed-vs-recall Pareto frontier, live 28-tick deduplication efficiency, memory reclaim, and SQLite FTS5 RAG query speed.

## Machine and setup

- **Hardware:** Apple M4 Pro, 24.0 GB unified memory, arm64
- **OS & Runtime:** macOS 26.5.2, Swift 6.3.3 (`swift build -c release`), Python 3.15.2 under `uv`
- **Model loaded:** None (environment sensing layer only; zero LLM weights loaded)
- **Permissions during run:** `CGPreflightScreenCaptureAccess = true`, `AXIsProcessTrusted = false`
- **Running apps:** Cursor, Notion, Safari, ChatGPT, iTerm2, Slack (masked via `PrivacyPolicy.metadata_only_bundle_ids`), System Settings, Finder, iPhone Mirroring
- **Commands:**
  ```bash
  swift build -c release --package-path core/env/native/MacObserver
  uv run python experiments/env/benchmark.py
  uv run python experiments/env/plot.py
  ```
- **Artifacts:** `experiments/env/results/benchmark_results.json`, `live_trace.csv`, `demo_history.db`, `demo_history.jsonl`, `latency_breakdown.svg/.png`, `ocr_pareto.svg/.png`, `live_trace_efficiency.svg/.png`

## 1. Latency and footprint by sensing tier

Measured on the live `Cursor` window (`1719×867 pt` / `3438×1734 px` Retina), median of 5–20 warm `--daemon` trials:

| Tier | Median Total | Capture | dHash | Vision OCR | Chars | Mean Conf | Observer RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Metadata snapshot (`--daemon`) | **1.29 ms** (0.79 ms unloaded) | — | — | — | — | — | **4.39 MB** |
| dHash skip (unchanged window) | **67.76 ms** | 56.5 ms | 2.6 ms | **0 ms** | — | — | 126 MB |
| Vision `.fast` @ `960px` | 73.5 ms | 50.0 ms | 3.0 ms | 15.3 ms | 79 | 0.50 | 128 MB |
| Vision `.fast` @ `1280px` | 120.2 ms | 47.5 ms | 3.0 ms | 66.8 ms | 2,730 | 0.50 | 114 MB |
| Vision `.fast` @ native Retina | **132.2 ms** | 54.8 ms | 14.0 ms | **59.3 ms** | **4,221** | 0.50 | **128 MB** |
| Vision `.accurate` @ `960px` | 664.0 ms | 58.6 ms | 3.0 ms | 549.9 ms | 4,006 | 0.95 | 215 MB |
| Vision `.accurate` @ `1280px` | **703.7 ms** | 56.0 ms | 3.0 ms | 643.1 ms | **4,190** | **0.95** | 234 MB |
| Vision `.accurate` @ native Retina | 674.3 ms | 61.1 ms | 14.0 ms | 650.5 ms | 3,909 | 0.91 | 255 MB |

**Daemon reset memory reclaim:** Switching to `CaptureBudget.preset("minimal")` restarted `MacObserver` in **74.72 ms**, dropping RSS from **255.33 MB → 3.80 MB** (**−251.53 MB reclaimed**).

## 2. OCR resolution vs speed and word recall (4 live apps)

Word-level recall measured against `accurate @ full Retina` as reference across `Cursor`, `Notion`, `Safari`, and `ChatGPT`:

| Mode & Width | Mean Word Recall (4 apps) | Cursor | Notion | Safari | ChatGPT | Typical Total Latency |
| --- | --- | --- | --- | --- | --- | --- |
| `.fast` @ `720px` | 2% | 0.0% | 1.5% | 6.0% | 0.5% | 73–94 ms |
| `.fast` @ `960px` | 7% | 0.0% | 1.9% | 19.2% | 6.5% | 75–94 ms |
| `.fast` @ `1280px` | 44% | 14.0% | 34.0% | 71.5% | 55.9% | 95–130 ms |
| `.fast` @ native Retina | **73%** (**93.7%** excl. Safari) | **90.8%** | **94.7%** | 9.3% | **95.7%** | **114–143 ms** |
| `.accurate` @ `720px` | 70% | 55.0% | 79.0% | 83.4% | 67.2% | 313–602 ms |
| `.accurate` @ `960px` | 92% | 85.5% | 93.1% | 94.7% | 97.9% | 336–616 ms |
| `.accurate` @ `1280px` | **96%** | **94.7%** | **97.0%** | **96.7%** | **97.9%** | **386–842 ms** |
| `.accurate` @ native Retina | 100% (ref) | 100% | 100% | 100% | 100% | 417–704 ms |

**Takeaway:** Downscaling destroys Apple Vision `.fast` accuracy. `balanced` was calibrated to `fast @ native Retina` (`max_width = 0`), and `rich` to `accurate @ 1280px`.

## 3. Live 28-tick trace and FTS5 RAG retrieval

Over a 28-tick multi-app session (`Notion` → `Cursor` → `Safari` → unchanged focus return → `minimal` budget):
- **OCR invocations:** 3 of 28 ticks (**89.3% reduction**; 21 ticks skipped via dHash).
- **StreamingLLM tokens:** **14,156** naive tokens → **1,367** emitted tokens (**90.3% reduction**).
- **Observer RSS:** Peaked at **141.92 MB** in `balanced`, dropped to **4.11 MB** in `minimal`.
- **SQLite FTS5 BM25 queries (`rlm_tools()["search_history"]`):** All 6 test queries (`TinyJarvis`, `StreamingLLM`, `Safari`, `sandboxing`, `inference`, `Cursor`) returned relevant hits in **0.074–0.551 ms**.

## Related

- [Activity sensing](../design/activity-sensing.md)
- [Memory and retrieval](../design/memory-and-retrieval.md)
- [Adaptive compute](../design/adaptive-compute.md)
- `DESIGN_LOG.md`
