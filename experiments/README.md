# Reproducible Experiments (`experiments/`)

This directory holds all runnable benchmarks, instrumentation harnesses, raw CSV/JSON artifacts, and figure-generation scripts referenced in `wiki/experiments/` and the LaTeX report (`wiki/report/`).

> **Memory safety note (D8):** Every experiment that touches MLX or large allocations enforces hard safety guards and runs offline (`HF_HUB_OFFLINE=1`). Do not run overlapping LLM sessions on a 24 GB MacBook.

## Experiment Suites

| Directory | What It Measures | Loads LLM? | Primary Commands | Wiki & Report Reference |
| --- | --- | :---: | --- | --- |
| `experiments/study/` | End-to-end StreamingLLM (`Qwen3.5-4B-MLX-4bit`) profiling, multi-axis interference, QoS test, GPU DVFS pacing sweep, 8K memory mitigation waterfall, thermal boundary, and closed-loop adaptive controller vs. static baseline (Exps 1–6) | **Yes** (cached 4B, offline) | `uv run python experiments/study/run_study.py --exp {1..6}`<br>`python experiments/study/make_plots.py` (needs `matplotlib`, `pandas`, `numpy`) | [`wiki/experiments/m4-pro-adaptive-llm-study.md`](../wiki/experiments/m4-pro-adaptive-llm-study.md), Main Sections 4–5 & Appendix A |
| `experiments/env/` | Screen sensing latency by tier, 4-app Apple Vision OCR speed-vs-recall Pareto curve, 28-tick live dHash/token-dedup trace, daemon RSS reclaim, and SQLite FTS5 BM25 RAG latency | **No** (~4–255 MB) | `swift build -c release --package-path core/env/native/MacObserver`<br>`uv run python experiments/env/benchmark.py`<br>`uv run python experiments/env/plot.py` | [`wiki/experiments/env-sensing-benchmarks.md`](../wiki/experiments/env-sensing-benchmarks.md), `DESIGN_LOG.md`, Appendix B–C |
| `experiments/pressure/` | Pre-model pressure axes, `munmap` vs `free`/`malloc_zone_pressure_relief`, CPU thread QoS scaling, and synthetic MLX cache / `SinkCache` eviction timings | **No** | `uv run python experiments/pressure/run.py`<br>`uv run python experiments/pressure/mlx_knobs.py`<br>`uv run python experiments/pressure/plot_actions.py` | [`wiki/experiments/pressure-axes.md`](../wiki/experiments/pressure-axes.md), Appendix A |
| `experiments/bottlenecks/` | Early host-signal bottleneck probes (CPU hashing & memory-copy loads under tripwire guard, canary noise characterization) | **No** | `uv run python experiments/bottlenecks/run.py` | [`wiki/experiments/bottleneck-probes.md`](../wiki/experiments/bottleneck-probes.md), Appendix A |

## Syncing Figures to the LaTeX Report

After regenerating any plots, refresh `wiki/report/figures/` for Overleaf upload with:

```bash
bash wiki/report/sync_figures.sh
```
