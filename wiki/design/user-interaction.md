---
title: User interaction
type: design
status: stub
updated: 2026-11-26
---

# User interaction

This area is responsible for everything the user sees and controls: the notifications the agent sends, the questions it asks, and the way the user tells it how much power to use.

## What we know

- The agent may ping the user with a notification to provide helpful information, links, or things it remembers. (user, 2026-11-26)
- The agent may prompt the user with a question. (user, 2026-11-26)
- The user can ask the agent to be more powerful. (user, 2026-11-26)
- The [proposal](../sources/tinyml-project-proposal.md) describes an interface for monitoring and for providing the user with information, without detail.

## Unverified

Candidate surfaces. These are agent ideas and none has been tried.

- macOS Notification Center, for pings.
- A menu bar item, for status, the power setting, and a pause control.
- A small chat window, for answering the agent's questions and asking it things.

## Open questions

- When is a notification worth the interruption? An agent that interferes with the user's attention fails the same constraint as one that interferes with their compute.
- How often may it notify? A budget or a quiet mode may be needed.
- How does the user answer a question, and how does the answer get back into the stream?
- What is the control for power: named modes, a slider, or explicit caps? See [Adaptive compute](adaptive-compute.md).
- Can the user see what the agent is tracking and what it has stored? See [Memory and retrieval](memory-and-retrieval.md).
- Can the user query the agent directly, or is it output-only?
- How do we judge whether a notification was helpful?

## Related

- [Agent harness](agent-harness.md)
- [Adaptive compute](adaptive-compute.md)
- [Evaluation](evaluation.md)
