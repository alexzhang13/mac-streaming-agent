---
title: Roadmap
type: project
status: draft
updated: 2026-11-29
---

# Roadmap

We explore one step at a time, and the user picks the next step. (user, 2026-11-26)

## Done

- **2026-11-26: Project setup.** Wrote `AGENTS.md`, defined the wiki structure, and ingested the [proposal](../sources/tinyml-project-proposal.md).
- **2026-11-26: First core implementation.** The user asked for the simplest core: a StreamingLLM chatbot in `core/`, two model loaders, and a temporary chat TUI in `tui/chat/`. Built and run on Qwen3.5-4B; see [StreamingLLM harness on Qwen3.5-4B](../experiments/streaming-harness-qwen35-4b.md). It covers parts of steps 1 and 2 below. Still open in those steps: other models and quantizations, repeated speed runs, a full chunked load over the network, and a stream longer than 24,000 tokens.

- **2026-11-29: Agent loop, memory folder and tools.** The user asked for a 16K window, a KV cache that persists, a capped memory folder with RAG and RLM tools, queries and notifications, and tests in debug mode. Built and unit-tested; see [Agent harness](../design/agent-harness.md) and [Memory and retrieval](../design/memory-and-retrieval.md). Still open: the live tests with the 4B (`experiments/agent/live.py`), a real embedding model, and plots in notifications.

## Exploration steps

The user has said there are a few steps to explore but has not listed them yet. The list below is an agent draft, derived from the design areas and the proposal's week 1 work. The order and the contents are the user's to change.

| # | Step | Question it answers | Design page | Status |
| --- | --- | --- | --- | --- |
| 1 | Local inference baseline | Which quantized models run on this Mac, and at what speed, memory, and load time? | [Inference runtime](../design/inference-runtime.md) | in progress: one model, single runs |
| 2 | StreamingLLM on the local runtime | Can we run a model indefinitely with a fixed-size KV cache, and does memory stay bounded? | [StreamingLLM](../concepts/streaming-llm.md) | in progress: bounded through 24,000 tokens |
| 3 | Resource monitoring | Which signals about the Mac's load can we read cheaply, and which need elevated permissions? | [Resource monitoring](../design/resource-monitoring.md) | strong progress: zero-root IOHID die temps (14 sensors), AppleSMC fan RPM & PSTR Watts, IOReport subsystem Watts & GPU/CPU P-states verified in `experiments/study/telemetry.py` |
| 4 | Measuring interference | How do we quantify the agent's effect on foreground work? | [Evaluation](../design/evaluation.md) | strong progress: real-model 6-experiment study on Qwen3.5-4B (`fg_membw`, `fg_gpu`, `fg_cpu_ui`, thermal soak) in [Comprehensive adaptive LLM study on M4 Pro](../experiments/m4-pro-adaptive-llm-study.md) |
| 5 | Adaptive controller | Which knobs do we turn, how fast do they take effect, and what policy turns them? | [Adaptive compute](../design/adaptive-compute.md) | strong progress: DVFS-aware closed-loop controller beats static baseline (−34.4% energy, −6.6 °C, full FG speed, 9–30 ms yield); 9B/14B live tests still open |
| 6 | Activity sensing | What does the agent observe about the user, and how does it reach the model? | [Activity sensing](../design/activity-sensing.md) | in progress: `core/env/` + Swift `MacObserver` built, 6 scrapers + fallback, SQLite FTS5 DB, [benchmarked](../experiments/env-sensing-benchmarks.md) |
| 7 | Harness and memory | What is the always-on loop, and how does the agent store and retrieve durable information? | [Agent harness](../design/agent-harness.md), [Memory and retrieval](../design/memory-and-retrieval.md) | not started |
| 8 | User interaction | How does the agent notify and ask, and how does the user set its power level? | [User interaction](../design/user-interaction.md) | not started |
| 9 | Baselines and benchmarks | Does the adaptive agent beat static configurations under load? | [Evaluation](../design/evaluation.md) | in progress: 4B static vs. adaptive completed (Exp 6); multi-model & real-app suite still open |
| 10 | Distributed inference (stretch) | Can several personal devices run a larger model together? | [Distributed inference](../design/distributed-inference.md) | parked |

Steps 1 to 5 cover the systems half of the proposal, and steps 6 to 8 cover the agent half. The draft puts the systems half first because the adaptive runtime is the part the user emphasized.

## The proposal's three-week plan

From the [proposal](../sources/tinyml-project-proposal.md). It does not state a start date.

- **Week 1.** Set up quantized inference and the local assistant harness. Profile latency, memory, links, and foreground contention. Try several models. Deliverable: a workable agent on a small model, with demos under various workloads.
- **Week 2.** Establish static baselines and load-aware benchmarks and compare them to our implementation. Deliverable: single-device benchmarks and a rough cost model.
- **Week 3.** Finalize the report and demos, and attempt distributed inference. Deliverable: final report, finished harness and agent, finished benchmarks and demos.

## Related

- [Open questions](open-questions.md)
- [Decisions](decisions.md)
