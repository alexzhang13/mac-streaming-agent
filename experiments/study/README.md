# Comprehensive Adaptive Local LLM Study (Apple M4 Pro, 24 GB)

This directory contains the reproducible instrumentation, workloads, experiment harness, raw CSV/JSON measurements, and publication-quality plotting script for the real-model contention and mitigation study written up in [`wiki/experiments/m4-pro-adaptive-llm-study.md`](../../wiki/experiments/m4-pro-adaptive-llm-study.md).

## What is in this directory

- `telemetry.py` — Zero-root Apple Silicon hardware telemetry collector (`SystemMonitor`, `SafetyGuard`):
  - **14 on-die SoC temperature sensors** (`PMU tdie1`–`PMU tdie14`) + battery sensor via `IOHIDEventSystemClient` (`IOKit`).
  - **Fan RPM** (`F0Ac`, `F1Ac`) and **total system power** (`PSTR`, W) via `AppleSMC` IOKit user client.
  - **Per-subsystem power** (`CPU`, `GPU`, `DRAM`, `AMCC+DCS`, `ANE`) and **GPU / E-core / P-core active residency & P-states** via `libIOReport.dylib`.
  - **Mach VM counters** (`host_statistics64`), `vm.swapusage`, `kern.memorystatus_vm_pressure_level`, and process `ri_phys_footprint` (`proc_pid_rusage`).
  - Built-in hard failsafes (`SafetyLimits`) that immediately abort if `pressure >= 4`, peak die temp `>= 94 °C`, swap-out rate `>= 100 MB/s` sustained, swap growth `>= 1.5 GiB`, or agent footprint `>= 6 GB`.
- `agent_engine.py` — `BackgroundAgent` wrapping the real locally cached `mlx-community/Qwen3.5-4B-MLX-4bit` StreamingLLM (`core/harness/streaming.py`, `HF_HUB_OFFLINE=1`). All MLX operations run on a single dedicated MLX worker thread and expose live mitigations: instant pause/resume, continuous token pacing (`duty_cycle` 0.0–1.0), `mx.clear_cache()` + cache capping, live in-place `SinkCache` KV-window shrinking (`shrink_kv`), thread QoS switching, and full model unload + warm reload.
- `workloads.py` — Independent OS-process foreground user application proxies:
  - `fg_gpu`: 4× `2048×2048` FP16 Metal GEMMs per frame (~10.1 ms/frame solo).
  - `fg_membw`: 6× NumPy float32 triad passes over 144 MB + 2 MB `zlib` (~40.1 ms/batch solo).
  - `fg_cpu_ui`: 6 CPU worker threads + User-Interactive QoS (`0x21`) UI frame latency probe (~1.58 ms solo).
  - `fg_mem_burst`: Controlled anonymous `mmap` dirty-page burst (self-guarded at `pressure < 4`, guaranteed `munmap` on exit).
- `run_study.py` — Runs Experiments 1–6 and saves per-sample `samples.csv` and `summary.json` under `results/`.
- `make_plots.py` — Generates all 6 220-DPI matplotlib figures under `figures/`.

## Figures

- `figures/fig1_llm_baseline.png` — Exp 1: Reference load, full decode, instant pause (11.2 ms), and unload (95.6 ms).
- `figures/fig2_interference_and_qos.png` — Exp 2: Multi-axis foreground interference matrix and why OS thread QoS does not throttle MLX Metal GPU decode.
- `figures/fig3_pacing_pareto.png` — Exp 3: Superlinear power scaling via Apple Silicon GPU DVFS and agent-speed vs. foreground-latency Pareto frontiers.
- `figures/fig4_memory_waterfall.png` — Exp 4: Measured 8K-context memory mitigation waterfall and analytical 9B/14B scaling against a 24 GB unified RAM budget.
- `figures/fig5_thermal_mitigation.png` — Exp 5: Sustained heat-up (~94 W, 80.7 °C, 3,554 RPM), the thermal mitigation boundary, and `pmset -g therm` blindness.
- `figures/fig6_closed_loop_comparison.png` — Exp 6: Static unthrottled baseline vs. DVFS-aware closed-loop adaptive controller.

## Reproducing

Run one experiment at a time (requires the cached local model `mlx-community/Qwen3.5-4B-MLX-4bit`; uses `HF_HUB_OFFLINE=1`, zero network traffic):

```bash
uv run python experiments/study/run_study.py --exp 1
uv run python experiments/study/run_study.py --exp 2
uv run python experiments/study/run_study.py --exp 3
uv run python experiments/study/run_study.py --exp 4
uv run python experiments/study/run_study.py --exp 5
uv run python experiments/study/run_study.py --exp 6
```

Regenerate all 6 figures from the saved CSV/JSON results (uses system/conda Python with `matplotlib`, `pandas`, `numpy`; does not modify `pyproject.toml`):

```bash
/Users/alzhang/anaconda3/bin/python experiments/study/make_plots.py
```
