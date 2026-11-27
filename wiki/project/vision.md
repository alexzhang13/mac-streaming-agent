---
title: Vision
type: project
status: draft
updated: 2026-11-26
---

# Vision

The goal of this project is to scope out local inference of local LLMs inside an always-running, personal background agent on a Mac. (user, 2026-11-26)

## What the agent does

- It is always collecting information about what the user is up to. (user, 2026-11-26)
- It may ping the user with a notification that carries helpful information, links, or things it remembers. (user, 2026-11-26)
- It may prompt the user with a question. (user, 2026-11-26)
- It takes notes and maintains a running summary of the user's work. ([proposal](../sources/tinyml-project-proposal.md))

## What makes it different: it is adaptive

The local LLM adapts to the constraints of the Mac it runs on. (user, 2026-11-26)

- It uses spare compute. It tracks the Mac's processes and sets its own compute so that it is not interfering with the user's other processes.
- The user can ask it to be more powerful.
- Being more powerful might also mean tracking more things. The user raised this as a possibility, not a requirement.

The proposal states the same idea as a position: a consumer device running an agent is still a consumer device in use, and should not be treated as a dedicated processor for the agent.

## Hard constraints

1. **No interference with the user's other processes.** This is the constraint the user stressed most.
2. **Fully private.** Everything runs locally, and no user data goes to cloud APIs. ([proposal](../sources/tinyml-project-proposal.md))
3. **Consumer Apple Silicon hardware.** The target is a MacBook in daily use. The proposal also mentions iPhones as a device class, but every concrete plan in it is for a MacBook.

## Scope for now

This is a scoping effort. We are exploring the design space step by step and recording what we find, before committing to an implementation. See the [Roadmap](roadmap.md).

Distributed inference across several devices is a stretch goal. See [Distributed inference](../design/distributed-inference.md).

## Related

- [Architecture](../design/architecture.md)
- [Open questions](open-questions.md)
