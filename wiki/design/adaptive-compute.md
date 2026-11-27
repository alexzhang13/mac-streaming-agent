---
title: Adaptive compute
type: design
status: stub
updated: 2026-11-26
---

# Adaptive compute

This area is responsible for deciding how much compute and memory the agent may use at any moment. It takes load signals from [resource monitoring](resource-monitoring.md) and the user's power preference, and it sets the knobs of the [inference runtime](inference-runtime.md). It is the part of the project the user emphasized most.

## What we know

- The agent should use spare compute and set its compute so that it does not interfere with the user's other processes. (user, 2026-11-26)
- The user can ask it to be more powerful. (user, 2026-11-26)
- The [proposal](../sources/tinyml-project-proposal.md) calls this a scheduler and cost model. Benchmarks produce heuristic-based cost models, which are then used to change the KV size and other components.
- Knobs the proposal names: KV cache size, and which model is loaded (a weaker model, or a more heavily quantized one).
- The proposal says the allocation is made "under a cost model (or by the agent harness itself)".
- The proposal's abstract also names profiled performance models and a MILP for optimal placement under memory, communication, interference, and migration constraints.

## Unverified

Candidate knobs beyond the ones the proposal names. These are agent ideas and none has been tested.

- **Pacing.** Throttle the token rate, or run the model in bursts with idle gaps.
- **Pausing.** Stop generating entirely while the user's load is high, and catch up when the Mac is idle.
- **Unloading.** Release the model's memory under memory pressure, at the cost of a reload later.
- **Scheduling priority.** Run the agent at a background quality-of-service class so that macOS deprioritizes it.
- **Sensing rate.** Collect fewer signals, or collect them less often.
- **Deferral.** Queue expensive work, such as summarization and indexing, for idle periods.

The knobs differ in how fast they act and what they cost to reverse. Changing pacing is immediate. Swapping a model means a load from disk, and the KV cache from the old model cannot be carried over.

## Open questions

- What counts as "spare"? Spare CPU, spare GPU, spare memory, and spare memory bandwidth are different budgets, and unified memory ties several of them together.
- How fast must the agent yield when the user starts something heavy? This sets which knobs are usable for reacting and which are only usable for planning.
- How does the controller avoid thrashing, for example swapping models back and forth as load fluctuates?
- What does the user's preference look like? A few named modes, a slider, or a memory and CPU cap are all candidates.
- Is a MILP intended for a single device, or only for placement across devices? See [Open questions](../project/open-questions.md).
- Does the agent regulate itself with a tool, or does an external controller regulate it?
- Does the budget cover the whole agent or only the LLM? See [Architecture](architecture.md).

## Related

- [Resource monitoring](resource-monitoring.md)
- [Inference runtime](inference-runtime.md)
- [StreamingLLM](../concepts/streaming-llm.md), for what changing the KV size means
- [Evaluation](evaluation.md)
