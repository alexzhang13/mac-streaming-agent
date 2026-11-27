---
title: Evaluation
type: design
status: stub
updated: 2026-11-26
---

# Evaluation

This area is responsible for how we measure the system: the benchmarks that feed the cost model, the definition of interference, and the baselines the adaptive agent is compared against.

## What we know

All from the [proposal](../sources/tinyml-project-proposal.md).

- Benchmark several quantized, instruction-tuned LLMs on MLX-LM with StreamingLLM enabled.
- Study the effects of model size, precision, context length, and concurrent applications.
- Profile latency, memory, links, and foreground contention.
- Establish static baselines and load-aware benchmarks, and compare them to our implementation.
- Show demos under various workloads and several use cases.
- The benchmark results become the heuristic cost model used by the [adaptive compute](adaptive-compute.md) controller.

## Unverified

Candidate metrics. These are agent ideas and none has been tried.

- **Agent side:** tokens per second, time to first token, peak and steady-state memory, model load time, energy.
- **User side:** slowdown of a fixed foreground workload with the agent running compared with the agent off, memory pressure and swap events, and UI responsiveness.
- **Quality side:** whether the notes and notifications are useful. This is the hardest of the three to measure.

A static baseline would be a fixed model and fixed KV size that never adapts. The adaptive agent should match it when the Mac is idle and interfere less when the Mac is busy.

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
