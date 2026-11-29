---
title: Evaluation
type: design
status: draft
updated: 2026-11-29
---

# Evaluation

This area is responsible for how we measure the system: the benchmarks that feed the cost model, the definition of interference, and the baselines the adaptive agent is compared against.

## What we know

From the [proposal](../sources/tinyml-project-proposal.md): benchmark several quantized models, study size, precision, context, and concurrent apps, and turn those runs into the cost model the [adaptive compute](adaptive-compute.md) controller uses.

A first interference probe, without the model, is written up in [Bottleneck probes](../experiments/bottleneck-probes.md). The stand-in for a foreground app is our own hash and our own 8 MB copy. At rest that copy already varies by 3×, so it did not separate the loads. Host CPU, thermal state, and the pressure level also stayed ordinary during the sample that stopped the run. The compression rate did not.

A full real-model interference and closed-loop benchmark suite is now built in `experiments/study/` and written up in [Comprehensive adaptive LLM study on M4 Pro](../experiments/m4-pro-adaptive-llm-study.md). It replaces synthetic no-model probes with:
- **Independent foreground app proxies (`workloads.py`):** `fg_gpu` (4× 2048² FP16 Metal GEMMs, `10.11 ms` solo), `fg_membw` (144 MB NumPy triad + zlib, `40.05 ms` solo), `fg_cpu_ui` (6-core CPU + interactive UI frame probe, `1.58 ms` solo), and guarded `fg_mem_burst` (1 GB anonymous dirty mmap).
- **Agent-side metrics:** real-time `tok/s`, per-token execution latency, OS `ri_phys_footprint`, MLX active/cache MB, KV bytes, load/reload/mitigation latencies, and total system energy (Joules via `AppleSMC PSTR`).
- **Static vs. Adaptive head-to-head (Exp 6):** Over a 52 s mixed workload, our DVFS-aware adaptive controller beat the static unthrottled baseline on every user and thermal metric: `fg_gpu` mean `10.76 -> 10.09 ms` (full solo speed), `fg_ui` p99 `2.31 -> 1.91 ms` (`−17.3%`), peak SoC die temp `69.5 -> 62.8 °C` (`−6.6 °C`), total energy `3,407 -> 2,236 J` (`−34.4%`), peak compression `1,395 -> 1,034 MB/s` (`−25.9%`), while still generating `1,267` background tokens during idle windows.

## Unverified

- **Quality side:** whether the notes and notifications are useful as compute and KV budget scale down. This is still unmeasured.
- **Multi-model comparison:** comparing 4B, 9B, and 14B (and multiple quantizations) on the same benchmark suite.

## Open questions

- What is the measurable definition of "not interfering"? See [Open questions](../project/open-questions.md).
- Which foreground workloads represent real use? Candidates are a compile, a video call, heavy browsing, and video export.
- How do we make runs repeatable on a machine that is also in daily use?
- How do we measure agent quality as compute goes down? The trade is only interesting if we can see both sides.
- What does "links" refer to in the profiling list? It appears in the single-device week, and may mean communication links for the distributed stretch goal.

## Related

- [Adaptive compute](adaptive-compute.md)
- [Resource monitoring](resource-monitoring.md)
- [Inference runtime](inference-runtime.md)
