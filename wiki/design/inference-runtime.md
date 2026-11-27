---
title: Inference runtime
type: design
status: stub
updated: 2026-11-26
---

# Inference runtime

This area is responsible for running the local model: which framework executes it, which models and quantization levels are candidates, and which controls the runtime exposes to the [adaptive compute](adaptive-compute.md) controller.

## What we know

All from the [proposal](../sources/tinyml-project-proposal.md).

- Benchmarks will use MLX-LM with several quantized, instruction-tuned LLMs, with StreamingLLM enabled.
- The variables to study are model size, precision, context length, and concurrent applications.
- llama.cpp also supports inference on Apple GPUs. The proposal mentions it as related work.
- A MacBook Pro M5 has roughly 24GB to 64GB of unified memory, which bounds model size.
- A 27B model from RadixArk is named as one to try in week 1. Its name is spelled two ways in the proposal.
- Inkling-2-Small (594B parameters, 394GB) is the proposal's example of a model that does not fit on one laptop.

## Unverified

Agent background knowledge to check during the first exploration step.

- MLX-LM has had a rotating KV cache that keeps a fixed number of initial tokens and a bounded window of recent ones, exposed through a maximum KV size setting. If that is still there, it is close to StreamingLLM's cache policy and may be the starting point. See [StreamingLLM](../concepts/streaming-llm.md).
- MLX exposes controls for a memory limit and a cache limit, and counters for active and peak memory. These would matter for both the controller and the benchmarks.
- A KV cache belongs to the model that produced it. Switching to a different model means rebuilding context from text.

## Open questions

- Which model sizes and quantization levels fit on the target machine while leaving room for the user's apps?
- How long does loading and unloading a model take? This sets how expensive the "swap model" knob is.
- Can two models be resident at once, for example a small always-on model and a larger one for occasional work?
- Does the runtime live in the agent's process, or in a separate server process that can be paused or killed?
- Can the KV window be resized at runtime without restarting the stream?
- Does MLX-LM or llama.cpp give better control over pacing and memory? The proposal chose MLX-LM without a stated comparison.

## Related

- [StreamingLLM](../concepts/streaming-llm.md)
- [Adaptive compute](adaptive-compute.md)
- [Evaluation](evaluation.md)
- [Reading list](../sources/reading-list.md)
