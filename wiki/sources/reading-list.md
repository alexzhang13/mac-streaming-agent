---
title: Reading list
type: source
status: stub
updated: 2026-11-26
---

# Reading list

Works cited by the [proposal](tinyml-project-proposal.md) that bear on the design. None of them has been read for this wiki yet. The one-line notes are how the proposal describes each work.

When a work is ingested, give it its own page under `sources/` and remove it from this list.

General background citations (scaling laws, ChatGPT, coding agents, the Transformer paper) are left out. The full list is in the proposal PDF.

## Core technique

- **StreamingLLM.** Xiao et al., "Efficient Streaming Language Models with Attention Sinks", ICLR 2024. Fixed KV cache size while running forever. <https://openreview.net/forum?id=NG7sS51zVF>. See [StreamingLLM](../concepts/streaming-llm.md). The paper is still unread. Its code has been read: [StreamingLLM reference implementation](streaming-llm-repo.md).

## Interference and contention

- **Sereno.** Xin et al., "Inference in the Shadows: Taming Memory Bandwidth Contention in Mobile LLM Inference with Sereno", OSDI 2026. Cited for local inference competing with everyday applications. <https://www.usenix.org/conference/osdi26/presentation/xin>

## Inference on Apple Silicon

- **MLX unified memory docs.** <https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html>
- **Metal.** <https://developer.apple.com/documentation/metal>
- **llama.cpp.** Supports inference on Apple GPUs. <https://github.com/ggml-org/llama.cpp>
- **Flash-MoE.** Running a 397B-parameter model on a laptop. <https://github.com/danveloper/flash-moe>

## Models

- **DaisyRose-27B.** RadixArk, November 2026. Named as a model to try in week 1. <https://www.radixark.com/blog/daisyrose-27b>
- **Inkling 2 Small.** Thinking Machines Lab, November 2026. Example of a model too large for one laptop. <https://thinkingmachines.ai/news/inkling-2-small/>

## Always-on agents

- **Headlong.** Jalbert et al., August 2026. A microharness for persistent agents that thinks in a sleep cycle. <https://laude.org/updates/headlong-a-microharness-for-persistent-agents>
- **OpenClaw.** Assistant that runs and manages applications on your computer. <https://github.com/openclaw/openclaw>
- **Hermes Agent.** Nous Research. Same category as OpenClaw. <https://github.com/NousResearch/hermes-agent>

## Memory and context management

- **MemGPT.** Packer et al., 2024. <https://arxiv.org/abs/2310.08560>
- **Recursive Language Models.** Zhang, Kraska, Khattab, NeurIPS 2026. <https://openreview.net/forum?id=ColZtoh6As>
- **RAG.** Lewis et al., 2021. <https://arxiv.org/abs/2005.11401>
- **Toolformer.** Schick et al., 2023. Cited for external tools. <https://arxiv.org/abs/2302.04761>

## Distributed inference

- **MLX distributed inference with RDMA on Mac Studio.** Apple Machine Learning Research, October 2026. <https://machinelearning.apple.com/research/mlx-distributed-inference>
- **Exo.** <https://github.com/exo-explore/exo>
