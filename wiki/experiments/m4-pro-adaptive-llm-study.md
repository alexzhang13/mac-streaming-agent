---
title: Comprehensive adaptive LLM contention & mitigation study on M4 Pro
type: experiment
status: draft
updated: 2026-11-29
---

# Comprehensive adaptive LLM contention & mitigation study on M4 Pro

This study replaces earlier synthetic, no-model probes ([Bottleneck probes](bottleneck-probes.md), [Pressure axes](pressure-axes.md)) with a full end-to-end empirical evaluation using a **real loaded StreamingLLM** (`mlx-community/Qwen3.5-4B-MLX-4bit`), **independent foreground user workloads**, **zero-root hardware telemetry** (die temperature, fan RPM, per-subsystem Watts, GPU P-states, unified memory), **live on-the-fly mitigations**, and a **closed-loop adaptive controller vs. static baseline**.

All raw traces (`samples.csv`), summaries (`summary.json`), scripts, and 220-DPI PNG figures live in `experiments/study/`.

## Testbed and Provenance

- **Machine:** Apple M4 Pro (14 CPU cores: 10 P-cores in 2 clusters + 4 E-cores; 24 GB unified memory), AC power (96 W adapter).
- **OS:** macOS 26.5.2 (build `25F84`).
- **Model & runtime:** `mlx-community/Qwen3.5-4B-MLX-4bit` (4-bit affine quantization, group size 64, hybrid Gated DeltaNet + attention layers, locally cached at `~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit`, run with `HF_HUB_OFFLINE=1`) via `core/harness/streaming.py` (`StreamingLLM` + `SinkCache`) under `uv run python` (MLX / `mlx-lm 0.32.2`).
- **Desktop baseline:** Normal daily workstation state already active before the study (~17–20 GiB memory used, ~8.0 GiB swap file used, `kern.memorystatus_vm_pressure_level` oscillating between 1 Normal and 2 Warning).
- **Safety failsafes:** Every run executed under `SafetyGuard` (`experiments/study/telemetry.py`), aborting automatically if `pressure >= 4`, peak die temp `>= 94 °C`, swap-out rate `>= 100 MB/s` for 3 consecutive samples, swap growth `>= 1.5 GiB`, agent footprint `>= 6,000 MB`, or host memory used `>= 23.2 GiB`. **Zero failsafe trips occurred across all 6 experiments.**
- **Commands:**
  - `uv run python experiments/study/run_study.py --exp N` (for `N = 1..6`)
  - `/Users/alzhang/anaconda3/bin/python experiments/study/make_plots.py`

## Zero-Root Hardware Telemetry Breakthrough

Earlier pages ([Resource monitoring](../design/resource-monitoring.md), [Pressure response](../design/pressure-response.md)) assumed die temperature, fan RPM, and GPU utilization required root (`powermetrics`). We verified in `experiments/study/telemetry.py` that **all of them are readable without root or sudo** on Apple Silicon:

| Telemetry domain | Non-root API used | Verified signals on M4 Pro |
| --- | --- | --- |
| On-die SoC temperature | `IOHIDEventSystemClient` (`PrimaryUsagePage=0xFF00, PrimaryUsage=5`, event type 15) | 14 SoC die sensors (`PMU tdie1`–`PMU tdie14`) + `gas gauge battery` (°C) |
| Fan speed & total power | `AppleSMC` IOKit user client (`IOConnectCallStructMethod`, selector 2) | `F0Ac`, `F1Ac` (1,350–5,777 RPM), `PSTR` (total system power, W) |
| Subsystem power & P-states | `libIOReport.dylib` (`IOReportCopyChannelsInGroup` / `CreateSubscription`) | `Energy Model` (`CPU`, `GPU`, `DRAM`, `AMCC+DCS`, `ANE` in W), `GPU Stats` (`GPUPH` 16 P-states -> GPU active % & weighted P-state 0–15), `CPU Stats` (per-core E-core and P-core active %) |
| Unified memory & footprint | `host_statistics64`, `sysctl vm.swapusage`, `kern.memorystatus_vm_pressure_level`, `proc_pid_rusage` v4 | App/Wired/Compressed/Cached GiB, compress/swap-out MB/s, pressure level, per-process `ri_phys_footprint` |

---

## Experiment 1: Reference Profile of a Real Loaded LLM (`fig1_llm_baseline.png`)

**Raw data:** `experiments/study/results/exp1_llm_baseline/`  
**Figure:** `experiments/study/figures/fig1_llm_baseline.png`

We loaded `Qwen3.5-4B-MLX-4bit` (1.85 s), prefilled 2,048 tokens (3.29 s), ran unthrottled StreamingLLM decode for 35 s, executed an instant pause, and then unloaded the model.

| Phase | System Power (W) | GPU Power (W) | DRAM + MemCtrl (W) | CPU Power (W) | GPU Active (%) / P-State | P-Core Active (%) | Peak Die Temp (°C) | Agent Footprint (MB) | Host Mem Used (GiB) | Decode Rate (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle (no model) | 14.19 | 0.33 | 2.23 | 1.46 | 26.5% / 1.1 | 12.0% | 39.0 | 77.8 | 20.16 | 0.0 |
| Full Decode (2K ctx) | **54.21** | **14.25** | **13.97** | 2.08 | **99.97% / 15.0** | 11.2% | **50.3** | 3,179.5 | 20.11 | **66.4** |
| Instant Pause (`11.2 ms`) | **13.54** | **0.40** | **1.77** | 0.85 | **19.8% / 1.5** | 6.3% | 47.8 | 3,131.4 | 20.52 | 0.0* |
| Unloaded (`95.6 ms`) | 9.61 | 0.16 | 1.88 | 1.22 | 21.9% / 1.0 | 9.5% | 47.2 | **177.8** | **18.08** | 0.0 |

\*Rolling 1 s counter decayed to 0 immediately after pause (`2.44` phase mean reflects the first boundary second).

**Key findings:**
1. **Unthrottled local LLM decode is a +40 W memory-bandwidth-bound GPU saturator.** It pins the M4 Pro GPU at `99.97%` active and maximum P-state `15.0/15`, while P-cores sit flat at `11.2%`. Crucially, **DRAM (`5.53 W`) + Memory Controller/Fabric (`AMCC+DCS = 8.43 W`) draw `13.97 W` — virtually equal to the GPU itself (`14.25 W`)** — proving unified memory bandwidth is the primary contested resource.
2. **Instant Pause (`11.16 ms`) immediately eliminates compute, bandwidth, and +40.7 W of heat** (`54.2 -> 13.5 W`, GPU `14.25 -> 0.40 W`, DRAM+MemCtrl `13.97 -> 1.77 W`) while keeping the model hot in RAM (`3.13 GB`).
3. **Full Unload (`95.62 ms`) immediately returns `2.95 GB` of physical OS footprint** (`3,131 -> 178 MB`; host memory used drops `20.52 -> 18.08 GiB`).

---

## Experiment 2: Multi-Axis Foreground Interference & Thread QoS Test (`fig2_interference_and_qos.png`)

**Raw data:** `experiments/study/results/exp2_interference/`  
**Figure:** `experiments/study/figures/fig2_interference_and_qos.png`

We measured three independent foreground user workloads running in separate OS processes, solo vs. concurrent with unthrottled `Qwen3.5-4B` decode, followed by a controlled test of macOS thread QoS classes (`QOS_CLASS_BACKGROUND 0x09`, `UTILITY 0x11`, `USER_INTERACTIVE 0x21`) on the MLX decode thread during `fg_gpu`.

### Multi-axis foreground interference

| Foreground Workload | Solo Mean / p99 | + Unthrottled LLM Mean / p99 | Latency Slowdown (Mean / p99) | System Power (Solo -> Both) | Peak Die Temp (Solo -> Both) | Fan 0 Peak (RPM) | Agent Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fg_membw` (144 MB NumPy triad + zlib) | 40.05 / 40.99 ms | **50.80 / 58.85 ms** | **+26.8% / +43.6%** | 20.4 -> **62.4 W** | 52.3 -> **62.8 °C** | **1,730** | 63.4 |
| `fg_gpu` (4× 2048² FP16 Metal GEMM) | 10.11 / 10.53 ms | **10.96 / 12.13 ms** | **+8.4% / +15.2%** | 63.5 -> **72.9 W** | 46.2 -> **52.6 °C** | 0 | **13.5** (4.6× collapse) |
| `fg_cpu_ui` (6-core CPU + UI probe) | 1.58 / 2.25 ms | 1.66 / 2.32 ms | +4.9% / +3.4% | 25.9 -> **70.3 W** | 55.6 -> **68.5 °C** | **1,366** | 69.0 |

### Crucial negative result: OS thread QoS does NOT throttle MLX Metal GPU decode

| Agent MLX Thread QoS (`pthread_set_qos_class_self_np`) | `fg_gpu` Mean / p99 (ms) | Agent Decode (tok/s) | GPU Active (%) / Power (W) | Fan 0 Peak (RPM) |
| --- | ---: | ---: | ---: | ---: |
| `QOS_CLASS_BACKGROUND` (`0x09`) | 10.80 / 11.41 ms | 12.07 | 99.95% / 29.57 W | 1,369 |
| `QOS_CLASS_UTILITY` (`0x11`) | 10.97 / 11.94 ms | 12.64 | 99.98% / 29.86 W | 1,676 |
| `QOS_CLASS_USER_INTERACTIVE` (`0x21`) | 10.99 / 12.44 ms | 12.39 | 99.99% / 30.12 W | 2,114 |

**Key findings:**
1. **Unified memory bandwidth contention (`fg_membw`) is the #1 user-visible slowdown**: `+26.8%` mean and `+43.6%` p99 tail latency degradation, with combined DRAM+MemCtrl power hitting `15.17 W` and spinning up the fans to `1,730 RPM`.
2. **CPU-heavy workloads (`fg_cpu_ui`) suffer hidden thermal/power stacking**: even though UI frame latency only nudged `+4.9%`, running the background LLM stacked `+44.4 W` (`25.9 -> 70.3 W`) and `+12.9 °C` peak die temperature (`55.6 -> 68.5 °C`), pushing the machine into active fan cooling.
3. **Setting `QOS_CLASS_BACKGROUND` on the agent thread does NOT yield the Apple Silicon GPU.** While earlier [Pressure axes](pressure-axes.md) proved Background QoS cuts pure CPU work ~6×, once MLX submits Metal command buffers, the GPU executes them at full `99.95%` utilization (`29.6 W`) regardless of thread QoS. **Explicit application-level token pacing or pausing is mandatory.**

---

## Experiment 3: Token Pacing Sweep & GPU DVFS Pareto Frontier (`fig3_pacing_pareto.png`)

**Raw data:** `experiments/study/results/exp3_pacing_sweep/summary.json` and `membw_pacing.json`  
**Figure:** `experiments/study/figures/fig3_pacing_pareto.png`

We swept inter-token duty cycle (`100% -> 50% -> 25% -> 10% -> 0%` paused resident) both solo and concurrently with `fg_gpu` and `fg_membw`.

| Duty Cycle | Solo Decode (tok/s) | Solo System Power (W) | Solo GPU Power (W) | Solo DRAM+MemCtrl (W) | Solo GPU P-State (0–15) | GPU Energy/tok (J/tok) | Concurrent `fg_gpu` Mean / p99 (ms) | Concurrent `fg_membw` Mean / p99 (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100% | 69.4 | 55.88 | 14.40 | 13.75 | 14.9 | 0.207 | 10.76 / 11.47 | 50.21 / 55.44 |
| 50% | 25.8 | 32.59 | 5.95 | 7.31 | 14.7 | 0.230 | 10.37 / 11.29 | 42.25 / 48.38 |
| 25% | 11.1 | 16.89 | 1.91 | 3.69 | **8.5** | **0.172** | 10.21 / 11.05 | 41.62 / 48.06 |
| 10% | 3.9 | **10.65** | **0.44** | **2.16** | **4.1** | **0.113** | **10.12 / 10.93** | — |
| 0% (Paused) | 0.0 | 8.22 | 0.045 | 1.18 | 1.0 | — | **10.10 / 10.88** | **39.87 / 41.47** |

**Key findings:**
1. **Superlinear power savings from Apple Silicon GPU DVFS:** Below `50%` duty cycle, macOS automatically drops the GPU P-state from `14.9` down to `8.5` (at 25% duty) and `4.1` (at 10% duty). Dropping to `10%` duty cuts GPU power by **97%** (`14.40 -> 0.44 W`) and makes each generated token **1.8× more GPU-energy-efficient** (`0.113 J/tok` vs `0.207 J/tok` at 100%, and `0.62 J/tok` incremental system energy vs `0.69 J/tok` at 100% — `50%` duty is actually the *least* energy-efficient point at `0.94 J/tok` because the GPU stays stuck at P-state `14.7`!).
2. **Smooth interference elimination:** On `fg_membw`, dropping from `100% -> 50%` cuts mean slowdown from `+25.9%` down to `+6.0%`, and `0%` pause restores full `39.87 ms` solo latency (`−43.0 W` system power). On `fg_gpu`, `10%` duty reduces frame overhead to just `+0.2%` (`10.12` vs `10.10 ms`).

---

## Experiment 4: Live 8K-Context Memory Mitigation Waterfall (`fig4_memory_waterfall.png`)

**Raw data:** `experiments/study/results/exp4_memory_mitigations/`  
**Figure:** `experiments/study/figures/fig4_memory_waterfall.png`

We prefilled `Qwen3.5-4B-MLX-4bit` to a full 8K context (`7,969` live tokens) with a loose `1.5 GB` MLX buffer cache cap, then applied every memory mitigation sequentially on the live model and measured OS `ri_phys_footprint`, MLX active/cache memory, KV bytes, and exact action latency.

| Step | Action Latency | Context Tokens | KV + Recurrent Cache (MB) | MLX Buffer Cache (MB) | Agent OS Footprint (MB) | Delta Footprint | Host Mem Used (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0. Before load | — | 0 | 0.0 | 0.0 | 75.5 | — | 18.51 |
| 1. Loaded (loose cap) | 1,764 ms | 0 | 0.0 | 0.0 | 2,885.6 | +2,810.1 MB | 19.54 |
| 2. Full 8K ctx (1.5 GB cap) | 12,353 ms | 7,969 | 320.0 | **1,607.1** | **4,589.0** | +1,703.3 MB | 21.08 |
| 3. **`mx.clear_cache()` + 64 MB cap** | **28.87 ms** | **7,969 (0 lost)** | 320.0 | **0.0** | **2,977.1** | **−1,611.8 MB** | **19.48** |
| 4. Live KV shrink `8K -> 2K` | **14.78 ms** | 1,825 | 111.3 | 57.7 | 2,826.4 | −150.7 MB | 19.56 |
| 5. Live KV shrink `2K -> 512` | **2.07 ms** | 425 | 65.4 | 68.7 | 2,791.5 | −34.9 MB | 19.31 |
| 6. **Full Model Unload** | **69.06 ms** | 0 | 0.0 | 0.0 | **181.7** | **−2,609.8 MB** | **16.65** |
| 7. Warm Reload (page cache) | **1,264.9 ms** | 512 | 68.3 | 270.2 | 3,269.8 | +3,088.0 MB | 19.37 |

**Key findings & 9B/14B scaling implication:**
1. **`mx.clear_cache()` + tight cache cap is the single best zero-loss emergency lever:** it returned **`1.61 GB` of real OS physical memory in `28.9 ms`** with zero context loss.
2. **Live `SinkCache` KV shrinking works smoothly** (`14.8 ms` for 8K->2K; verified model still decodes at `71.0 tok/s` immediately afterward with intact attention sinks and RoPE), **but only frees `185.6 MB` total** from 8K->512 on Qwen3.5-4B (due to hybrid Gated DeltaNet layers leaving a `~65 MB` fixed recurrent state floor and sparse attention KV).
3. **Full model unload frees `2.61 GB` in `69.1 ms`** and warm reload from macOS page cache takes only **`1.26 s`**.
4. **Analytical scaling to 9B/14B on 24 GB (Panel B of `fig4`):** On a workstation with ~17.5 GB already used by daily apps, a 4-bit 4B fits comfortably (`20.5 GB` total), a 4-bit 9B (~5.4 GB weights + ~0.55 GB 8K KV) hits `~23.8 GB` right at the 24 GB ceiling, and a 4-bit 14B (~8.4 GB weights + ~0.75 GB 8K KV) demands `~27.1 GB` — exceeding physical RAM even with a 512-token KV cache. **For 9B/14B models under memory pressure, KV shrinking cannot prevent swapping; fast model unload (`<100 ms`) or downsizing is mandatory.**

---

## Experiment 5: Sustained Heat-Up & The Thermal Mitigation Boundary (`fig5_thermal_mitigation.png`)

**Raw data:** `experiments/study/results/exp5_thermal_mitigation/`  
**Figure:** `experiments/study/figures/fig5_thermal_mitigation.png`

To test what happens when the laptop actually gets hot and loud, we ran `fg_gpu` + `fg_cpu_ui` + unthrottled `Qwen3.5-4B` together for 55 s (`~93.7 W` sustained), then triggered immediate background-LLM mitigation (pause in `46.8 ms` + `clear_cache()` in `11.0 ms`) while the user's `fg_gpu` + `fg_cpu_ui` continued running for 25 s, followed by full cooldown.

| Phase | System Power (W) | GPU Power (W) | DRAM+MemCtrl (W) | Peak Die Temp (°C) | Mean Die Temp (°C) | Fan 0 Peak (RPM) | `fg_gpu` Mean (ms) | `pmset -g therm` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1. Idle cool | 9.97 | 0.05 | 1.51 | 54.3 | 50.4 | 1,371 | — | No warning |
| 2. Sustained heat (User + LLM, 55 s) | **93.73** | 28.81 | 7.07 | **77.6** | 60.6 | **2,717** | 10.71 | **No warning** |
| 3. LLM Paused Only (User still active, 25 s) | **92.47** | 28.28 | **5.19 (−27%)** | **80.7** | 69.6 | **3,431** | **10.05 (100% restored)** | **No warning** |
| 4. Full cooldown (User stopped) | 21.96 | 1.52 | 3.35 | 72.1 -> 60.5 | 63.9 | 3,554 -> 2,890 | — | No warning |

**Key findings (crucial nuance — what CAN vs CANNOT be mitigated):**
1. **Speed and memory-bus relief are instant:** Pausing the background LLM immediately restored `fg_gpu` from `10.71 ms` to `10.05 ms` (full solo speed) and cut DRAM+MemCtrl power by **`−27%`** (`7.07 -> 5.19 W`) and agent footprint from `3,122 -> 2,771 MB`.
2. **The thermal mitigation boundary:** When the *user's own app* is an unbounded GPU workload (`fg_gpu`), pausing the background agent does **not** cool the Mac — the user's app immediately absorbs the freed GPU cycles (`gpu_power` stayed `28.3 W`, total power `92.5 W`), so peak die temp kept climbing to `80.7 °C` and fans hit `3,554 RPM`. Conversely, when the user's workload is CPU-bound (`fg_cpu_ui`), memory-bandwidth-bound (`fg_membw`), or idle, pausing the agent immediately cuts **40–44 W** of total heat (as shown in Exps 1, 2, 3, and 6).
3. **`pmset -g therm` is completely blind before severe throttling:** It reported `"No thermal warning level has been recorded"` throughout the entire run — even at **`80.7 °C` peak die temp, `93.7 W` draw, and `3,554 RPM` loud fans**. A real controller **must** use zero-root `IOHID` die temperatures, `AppleSMC` fan RPM / `PSTR`, and `IOReport` subsystem watts instead of `pmset` or `ProcessInfo.thermalState`.

---

## Experiment 6: Closed-Loop Adaptive Controller vs. Static Baseline (`fig6_closed_loop_comparison.png`)

**Raw data:** `experiments/study/results/exp6_closed_loop_static/` and `exp6_closed_loop_adaptive/`  
**Figure:** `experiments/study/figures/fig6_closed_loop_comparison.png`

We ran an identical 52-second scripted user scenario (`0–10 s` idle -> `10–24 s` `fg_gpu` -> `24–36 s` `fg_cpu_ui` + `1 GB fg_mem_burst` -> `36–52 s` idle recovery) under two policies: **Static Unthrottled** (`duty=100%`, 256 MB cache cap) vs. our **DVFS-Aware Closed-Loop Adaptive Controller** (`0.3 s` poll loop over `SystemMonitor`).

### Control-Theory Discovery: DVFS-Aware Contention Detection
An early controller prototype oscillated during idle recovery for two concrete physical reasons discovered during testing:
1. Triggering on raw total power (`PSTR >= 38 W`) tripped on the agent's *own* `54 W` solo decode!
2. At `35%` paced duty cycle, Apple Silicon GPU DVFS drops clock frequency, naturally lengthening single-token execution time from `14 ms` to `~27 ms` even with zero contention (`gpu_active = 28–37%`). A naive latency-only contention detector misread DVFS slowdown as external GPU contention and paused itself!

**Solution:** While the agent is running/paced, classify external GPU contention only when **both** `gpu_active >= 75%` **and** `recent_token_ms > 1.40 * solo_token_ms` (clearing the rolling token latency window upon resuming from pause). While paused, `gpu_active >= 40%` is purely external. Combine with `pcpu_active >= 35%`, compression `>= 250 MB/s` or `+1.0 GiB` delta memory, peak die temp `>= 72 °C`, and 2.5 s quiet hysteresis (`0% -> 35% -> 100%`).

### Head-to-head results (52 s scenario)

| Metric | Static Unthrottled | Adaptive Controller | Improvement |
| --- | ---: | ---: | ---: |
| `fg_gpu` Frame Time (Mean / p95) | 10.76 / 11.24 ms | **10.09 / 10.66 ms** | **Full solo speed restored** (`−6.2%` mean) |
| `fg_ui` Frame Time (Mean / p95 / p99) | 1.68 / 2.09 / 2.31 ms | **1.55 / 1.81 / 1.91 ms** | **−17.3% p99 tail latency** |
| Peak SoC Die Temperature | 69.47 °C | **62.84 °C** | **−6.63 °C lower thermal envelope** |
| Total Energy Consumed (52 s) | 3,407.3 J (65.7 W mean) | **2,236.0 J (43.5 W mean)** | **−34.4% total energy (−22.2 W)** |
| Peak VM Compression Rate | 1,395.0 MB/s | **1,033.8 MB/s** | **−25.9%** |
| Reaction Latency (Pause / Mem Relief) | ∞ (never yields) | **8.6–29.5 ms** | **Sub-30 ms mitigation** |
| Background Tokens Generated (idle windows) | 3,012 tok | **1,267 tok** | Preserved productive idle work |

In the adaptive trace (`actions_log`), a brief OS background spike at `t=4.3–4.9 s` (`dMem=+1.19 GiB`) triggered live memory relief (`pause + clear_cache + shrink_kv512`, `2,482 -> 434` tokens in `21.62 ms`), the controller immediately paused in `29.53 ms` at `t=10.61 s` upon `fg_gpu` launch, remained completely yielded through `fg_cpu_ui + 1 GB fg_mem_burst`, and executed a clean, oscillation-free hysteresis ramp (`35% -> 100%`) at `t=38.31 s` and `t=40.68 s` once the user finished.

---

## Summary Mitigation Scorecard

| Contention / Bottleneck | Best Zero-Root Early Signal | Effective Immediate Mitigation | Measured Latency | Measured Effect |
| --- | --- | --- | ---: | --- |
| **Memory bandwidth** (`fg_membw`) | `DRAM + AMCC+DCS` Watts (`>14 W`), `tok_ms` slowdown | Pause or pace `<= 25%` duty | **11.2 ms** | Restores `50.8 -> 39.9 ms` (100% solo), cuts `−43 W` |
| **GPU contention** (`fg_gpu`) | `gpu_active >= 75%` + `tok_ms > 1.4×` (DVFS-aware) | Pause (QoS fails on Metal!) | **11–30 ms** | Restores `10.8 -> 10.1 ms` (100% solo) |
| **CPU / UI + Thermal stacking** (`fg_cpu_ui`) | `PCPU active >= 35%`, `IOHID tdie >= 72 °C`, `AppleSMC` fan RPM | Pause (cuts `+44 W` stacked heat) | **11–30 ms** | `−17.3%` UI p99, `−6.6 °C` peak die, `−34.4%` energy |
| **Unified memory (moderate)** | `compress_mbps >= 250` or `+1 GiB` delta host mem | `mx.clear_cache()` + tight cap (64 MB) | **28.9 ms** | Frees **`1.61 GB`** immediately, 0 context lost |
| **Unified memory (minor / KV)** | Same | Live `SinkCache` shrink (`8K -> 512`) | **2.1–14.8 ms** | Frees only `185.6 MB` on 4B (useful secondary knob) |
| **Unified memory (severe / 9B–14B)** | Sustained compression / swap-out / `pressure >= 4` | Full model unload (+ warm reload later) | **69.1 ms** unload (`1.26 s` warm reload) | Frees **`2.61–2.95 GB`** immediately on 4B (projected 5–8 GB on 9B/14B) |
| **Unbounded user GPU heat** | `IOHID tdie`, `AppleSMC` fan RPM | Pause LLM (restores user speed; cannot cool user's own 92 W GPU loop) | **46.8 ms** | Restores user GPU speed (`10.71 -> 10.05 ms`), `−27%` DRAM/MemCtrl W; chassis cooling requires user workload to end |

## Related

- [Resource monitoring](../design/resource-monitoring.md)
- [Adaptive compute](../design/adaptive-compute.md)
- [Pressure response](../design/pressure-response.md)
- [Evaluation](../design/evaluation.md)
- [Roadmap](../project/roadmap.md)
