---
title: Roadmap
type: project
status: draft
updated: 2026-11-26
---

# Roadmap

We explore one step at a time, and the user picks the next step. (user, 2026-11-26)

## Done

- **2026-11-26: Project setup.** Wrote `AGENTS.md`, defined the wiki structure, and ingested the [proposal](../sources/tinyml-project-proposal.md).

## Exploration steps

The user has said there are a few steps to explore but has not listed them yet. The list below is an agent draft, derived from the design areas and the proposal's week 1 work. The order and the contents are the user's to change.

| # | Step | Question it answers | Design page | Status |
| --- | --- | --- | --- | --- |
| 1 | Local inference baseline | Which quantized models run on this Mac, and at what speed, memory, and load time? | [Inference runtime](../design/inference-runtime.md) | not started |
| 2 | StreamingLLM on the local runtime | Can we run a model indefinitely with a fixed-size KV cache, and does memory stay bounded? | [StreamingLLM](../concepts/streaming-llm.md) | not started |
| 3 | Resource monitoring | Which signals about the Mac's load can we read cheaply, and which need elevated permissions? | [Resource monitoring](../design/resource-monitoring.md) | in progress |
| 4 | Measuring interference | How do we quantify the agent's effect on foreground work? | [Evaluation](../design/evaluation.md) | not started |
| 5 | Adaptive controller | Which knobs do we turn, how fast do they take effect, and what policy turns them? | [Adaptive compute](../design/adaptive-compute.md) | not started |
| 6 | Activity sensing | What does the agent observe about the user, and how does it reach the model? | [Activity sensing](../design/activity-sensing.md) | not started |
| 7 | Harness and memory | What is the always-on loop, and how does the agent store and retrieve durable information? | [Agent harness](../design/agent-harness.md), [Memory and retrieval](../design/memory-and-retrieval.md) | not started |
| 8 | User interaction | How does the agent notify and ask, and how does the user set its power level? | [User interaction](../design/user-interaction.md) | not started |
| 9 | Baselines and benchmarks | Does the adaptive agent beat static configurations under load? | [Evaluation](../design/evaluation.md) | not started |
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
