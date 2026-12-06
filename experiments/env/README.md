# Environment Sensing & Local OCR Benchmarks (`experiments/env/`)

Reproducible benchmark suite for MacJarvis's local screen observation layer (`core/env/` + compiled Swift `core/env/native/MacObserver/`), written up in [`wiki/experiments/env-sensing-benchmarks.md`](../../wiki/experiments/env-sensing-benchmarks.md), [`DESIGN_LOG.md`](../../DESIGN_LOG.md), and Appendices B–C of `wiki/report/`.

## What Is Measured

1. **Tiered extraction latency & RSS (`tier_benchmarks`):** Warm `--daemon` metadata snapshots, 64-bit dHash skips, Apple Vision `.fast` and `.accurate` OCR across `960px`, `1280px`, and native Retina widths, plus daemon reset memory reclaim (`minimal` budget).
2. **Apple Vision OCR Pareto curve (`ocr_pareto`):** 2×4 grid (`fast`/`accurate` × `720px`/`960px`/`1280px`/native Retina) across up to 4 live desktop windows, measuring capture/OCR latency and word-level recall/F1 against `accurate @ native Retina`.
3. **Multi-app scraping, 28-tick live trace & FTS5 RAG (`demo`):** Live structured scraping across open apps (with private messaging apps masked via `PrivacyPolicy.metadata_only_bundle_ids`), 28-tick continuous polling trace measuring OCR and StreamingLLM token reduction plus RSS stability/reclaim, and SQLite FTS5 BM25 query latency via `rlm_tools()`.

## Reproducing

Requires macOS Screen Recording permission (`CGPreflightScreenCaptureAccess = true`). Accessibility (`AX`) is optional and auto-detected. Loads **no LLM weights** (peak RSS ~140–255 MB).

```bash
# 1. Build the native Swift release binary (one-time)
swift build -c release --package-path core/env/native/MacObserver

# 2. Run all benchmarks and generate results/benchmark_results.json, live_trace.csv, demo_history.db
uv run python experiments/env/benchmark.py

# 3. Generate SVG figures (stdlib-only Python)
uv run python experiments/env/plot.py

# 4. (Optional) Rasterize SVGs to 2x Retina PNGs for the LaTeX report
swiftc -O docs/diagrams/svg2png.swift -o /tmp/svg2png
/tmp/svg2png experiments/env/results/latency_breakdown.svg experiments/env/results/latency_breakdown.png 1120 490
/tmp/svg2png experiments/env/results/ocr_pareto.svg experiments/env/results/ocr_pareto.png 1160 520
/tmp/svg2png experiments/env/results/live_trace_efficiency.svg experiments/env/results/live_trace_efficiency.png 1140 650
```

## Outputs (`experiments/env/results/`)

- `benchmark_results.json` — Complete machine-readable results and host metadata.
- `live_trace.csv` — Per-tick trace of latency, dHash skips, naive vs. emitted tokens, and observer RSS.
- `demo_history.db` / `demo_history.jsonl` — Live SQLite WAL + FTS5 database and JSONL export.
- `latency_breakdown.svg/.png` — Per-tier latency and memory footprint chart.
- `ocr_pareto.svg/.png` — 4-app OCR speed vs. word recall Pareto curve.
- `live_trace_efficiency.svg/.png` — 3-panel live trace (latency, cumulative tokens, observer RSS).
