---
title: Agent harness
type: design
status: draft
updated: 2026-11-26
---

# Agent harness

This area is responsible for the always-on loop around the model: what goes into the token stream, when the model generates, which tools it has, and how it keeps working across hours and days.

## What we know

From the [proposal](../sources/tinyml-project-proposal.md).

- The harness is built around StreamingLLM, which gives bounded KV cache use while running forever.
- It adds RAG, memory, and an interface for monitoring and giving the user information.
- The agent gets tools to manage its context and to retrieve and store durable information on the system.
- The demo is a note-taking assistant that processes work snippets incrementally and maintains a running summary.
- The design will draw on Headlong (an agent that thinks in a sleep cycle and stays active continuously), OpenClaw, Hermes Agent, MemGPT, and Recursive Language Models, composed with StreamingLLM.
- The harness may also be the thing that adjusts the agent's compute. See [Adaptive compute](adaptive-compute.md).

From the user (2026-11-26, 2026-11-29).

- The main goal is **MacJarvis**: an always-on background assistant with infinite context via StreamingLLM plus background retrieval over its **true history \(\mathcal{H}\)** via **RLM** (a sandboxed Python REPL with access to a sub-agent tool as a function + a RAG index). (user, 2026-11-29)
- For full privacy, the agent is **never given web-based search tools**; it may recommend searches for the user to run online, never execute them itself. (user, 2026-11-29)
- Its basic form tracks what the user has been doing over time, maintains a RAG-indexed chronological summary of work/history, and sends small notifications when it thinks the user is confused about something to help figure out what they are trying to do. (user, 2026-11-29)
- For now the implemented harness is StreamingLLM as a simple back-and-forth chatbot with the system prompt `You are a chatbot.`
- There is a true history of everything the model has seen. Prefixes other than the system prompt are evicted to hold the context at a budget, 8K tokens to start.
- Prompts live in `.md` files.

### What is built

`core/harness/streaming.py`, about 160 lines. No tools, no memory, and no loop of its own yet: it answers when it is called.

- `StreamingLLM(model, tokenizer, system_prompt, budget=8192)` holds `tokens`, the true history, and one cache per layer.
- `reply(text)` appends a user turn to the stream and yields the reply as it is generated. `reset()` starts a new stream.
- `window` gives the ranges of the history still in context, the sink and then the recent tokens. `context` is the number of tokens in the KV cache, and `cache_bytes` is its size.
- The stream is one sequence of tokens in the model's chat format. The system prompt is rendered once and is the sink. Each turn appends only the new tokens, so nothing is re-encoded.
- Eviction cuts at token boundaries in blocks of 256, so the oldest surviving turn is usually cut mid-message.
- Thinking is off (`enable_thinking=False`). Sampling is temperature 0.7, top-p 0.8, top-k 20.

How the cache works, and how it compares with the authors' code, is on the [StreamingLLM](../concepts/streaming-llm.md) page. The runs are in [StreamingLLM harness on Qwen3.5-4B](../experiments/streaming-harness-qwen35-4b.md).

## Open questions

- What is the stream? Candidates are raw activity events, the model's own notes, tool results, or an interleaving of all three.
- When does the model generate? On every event, on a timer, or only when the Mac is idle.
- Tokens that leave the streaming window are gone. What does the agent write to memory before that happens, and what triggers the write?
- Can a small quantized model call tools reliably enough? Which tool-call format do the candidate models support?
- When the controller pauses the agent or swaps the model, how does the harness resume? The KV cache does not survive a model swap.
- What state persists across a restart or a reboot?
- Does the agent get a tool for its own resource use, so that it can regulate itself?
- Does the agent get a tool to load a different model? The user wants the model to be able to do this eventually (2026-11-26). See [Inference runtime](inference-runtime.md).
- Should eviction cut at message boundaries? It cuts mid-message today, as the reference does.

## Related

- [StreamingLLM](../concepts/streaming-llm.md)
- [Memory and retrieval](memory-and-retrieval.md)
- [Activity sensing](activity-sensing.md)
- [User interaction](user-interaction.md)
- [Reading list](../sources/reading-list.md), for the always-on agent works
