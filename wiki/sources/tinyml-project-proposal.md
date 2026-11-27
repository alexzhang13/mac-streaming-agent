---
title: TinyML project proposal
type: source
status: draft
updated: 2026-11-26
---

# TinyML project proposal

**Title:** Designing Long-running, Private Agents on Consumer Apple Devices

**Authors:** Alex Zhang, Nuri Hong, Kendall Nakai, Zhening Li, Kevin Zhang (MIT)

**Format:** five-page course project proposal in NeurIPS 2026 style. Its references were accessed 2026-11-19.

**Original file:** `~/Downloads/TinyML_Project.pdf` on Alex's machine. It is not checked into the repo.

## Summary

The proposal explores the design space of a continuously running, fully private agent on consumer Apple Silicon devices. The agent has an adaptive runtime that allocates more or less compute and memory depending on user preferences, and it runs in the background without interfering with the user's other programs.

The agent is built around StreamingLLM, with tools and retrieval-augmented generation (RAG) added for memory.

## Motivation

- Model capability grows with model size, so stronger models are hard to run on consumer hardware.
- API-based models raise privacy and data-ownership concerns, and create reliance on closed models.
- Apple Silicon makes local LLM inference possible on MacBooks, a common daily-use device. External GPU clusters are expensive and depend on outside infrastructure.
- Local inference is hard because compute and memory are limited, especially when competing with everyday applications. The proposal cites Sereno (Xin et al., OSDI 2026) for this.
- Existing deployments treat consumer devices as dedicated processors for the agent. The proposal's position is that the device is still a consumer device in use, and the ideal agent does not affect the user's experience.

Target uses named: monitoring user workflows, continuous note-taking, and activity monitoring.

## The two components

**1. Agent harness.** A continuously running harness around StreamingLLM and RAG on one MacBook.

- The demo is a local note-taking assistant that incrementally processes user-provided work snippets and maintains a running summary, with no cloud APIs.
- StreamingLLM is chosen because it has bounded attention-cache (KV cache) use while running forever.
- The agent gets tools to manage context and to retrieve and store durable information on the system.
- Tools and RAG are meant to prevent stale context and add memory.

**2. Scheduler and cost model.** A way to estimate and control the compute and memory given to the model.

- Benchmark several quantized, instruction-tuned LLMs using MLX-LM with StreamingLLM enabled.
- Study the effects of model size, precision, context length, and concurrent applications.
- Use the results to define heuristic-based cost models. These are used by the internal harness, and by the agent itself, to change the KV size and other components. The example given is loading a weaker or more heavily quantized model.
- The abstract additionally names profiled performance models and a mixed-integer linear program (MILP) for estimating the optimal placement under memory, communication, interference, and migration constraints.

**3. Stretch goal: distributed inference.** Share compute across several trusted personal devices to run larger models, using MLX or Exo with existing parallelism strategies and communication primitives. The proposal cites benchmarked examples with RDMA over Thunderbolt 5.

## Plan and deliverable

The deliverable is a robust agent harness using StreamingLLM that runs in the background of an M-series MacBook and allocates compute under a cost model, or by the agent harness itself, depending on the desired model and workloads.

| Week | Work | Deliverable |
| --- | --- | --- |
| 1 | Set up quantized inference and the local assistant harness. Profile latency, memory, links, and foreground contention. Try several models of several sizes. | Workable agent on a small model running on a MacBook, with demos under various workloads. |
| 2 | Establish static baselines and load-aware benchmarks, and compare them to our implementation. Refine the implementation and prepare a runnable demo with several use cases. | Single-device benchmarks and a rough cost model. |
| 3 | Finalize the report and demos. Attempt distributed inference benchmarks and demos. | Final report, finished harness and agent, finished benchmarks and demos. |

The proposal does not state a start date.

## Specific figures and names in the proposal

- A MacBook Pro M5 has roughly 24GB to 64GB of unified memory.
- Inkling-2-Small (Thinking Machines Lab) is given as an example of a strong "small" model that is still far too large: 594B parameters, 394GB.
- Flash-MoE is cited for running a 397B-parameter model on a laptop.
- A 27B model from RadixArk is named as a model to try in week 1. The plan table spells it "DailyRose-27B"; the reference and its URL spell it "DaisyRose-27B".

## Related work it positions against

- **Always-on agents:** Headlong (thinks in a sleep cycle and stays active continuously), OpenClaw, Hermes Agent.
- **Long-running memory:** MemGPT, Recursive Language Models.
- **Inference on Apple Silicon:** MLX, Metal, llama.cpp.
- **Distributed inference on Apple hardware:** MLX and Exo, with RDMA over Thunderbolt 5.

The proposal says the harness will draw ideas from the always-on and memory works, composed with StreamingLLM.

## What this wiki takes from it

- The framing and hard constraints in [Vision](../project/vision.md).
- The initial technical choices in [Decisions](../project/decisions.md).
- The week plan in [Roadmap](../project/roadmap.md).
- Places where the proposal is ambiguous or differs from the current vision, in [Open questions](../project/open-questions.md).
- Its citations, in the [Reading list](reading-list.md).
