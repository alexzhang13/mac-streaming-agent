---
title: Agent harness
type: design
status: stub
updated: 2026-11-26
---

# Agent harness

This area is responsible for the always-on loop around the model: what goes into the token stream, when the model generates, which tools it has, and how it keeps working across hours and days.

## What we know

All from the [proposal](../sources/tinyml-project-proposal.md).

- The harness is built around StreamingLLM, which gives bounded KV cache use while running forever.
- It adds RAG, memory, and an interface for monitoring and giving the user information.
- The agent gets tools to manage its context and to retrieve and store durable information on the system.
- The demo is a note-taking assistant that processes work snippets incrementally and maintains a running summary.
- The design will draw on Headlong (an agent that thinks in a sleep cycle and stays active continuously), OpenClaw, Hermes Agent, MemGPT, and Recursive Language Models, composed with StreamingLLM.
- The harness may also be the thing that adjusts the agent's compute. See [Adaptive compute](adaptive-compute.md).

## Open questions

- What is the stream? Candidates are raw activity events, the model's own notes, tool results, or an interleaving of all three.
- When does the model generate? On every event, on a timer, or only when the Mac is idle.
- Tokens that leave the streaming window are gone. What does the agent write to memory before that happens, and what triggers the write?
- Can a small quantized model call tools reliably enough? Which tool-call format do the candidate models support?
- When the controller pauses the agent or swaps the model, how does the harness resume? The KV cache does not survive a model swap.
- What state persists across a restart or a reboot?
- Does the agent get a tool for its own resource use, so that it can regulate itself?

## Related

- [StreamingLLM](../concepts/streaming-llm.md)
- [Memory and retrieval](memory-and-retrieval.md)
- [Activity sensing](activity-sensing.md)
- [User interaction](user-interaction.md)
- [Reading list](../sources/reading-list.md), for the always-on agent works
