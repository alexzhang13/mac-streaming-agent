---
title: Architecture
type: design
status: stub
updated: 2026-11-26
---

# Architecture

How the design areas fit together. This is a working sketch drawn by an agent from the [vision](../project/vision.md) and the [proposal](../sources/tinyml-project-proposal.md). The user has not confirmed it.

## Sketch

```mermaid
flowchart TD
    user([User and their apps])

    subgraph agent [Background agent]
        sensing[Activity sensing]
        harness[Agent harness]
        memory[Memory and retrieval]
        interaction[User interaction]
    end

    subgraph systems [Adaptive runtime]
        monitor[Resource monitoring]
        controller[Adaptive compute controller]
        runtime[Inference runtime]
    end

    user -- activity --> sensing
    sensing -- events --> harness
    harness <--> memory
    harness -- notifications and questions --> interaction
    interaction --> user
    user -- power preference --> controller
    user -- system load --> monitor
    monitor -- load signals --> controller
    controller -- model, KV size, pacing --> runtime
    harness <-->|tokens| runtime
```

## The two halves

The proposal divides the project into two components, and the sketch follows that split.

- **Background agent.** The harness around StreamingLLM, with sensing as its input, memory as its durable state, and notifications as its output.
- **Adaptive runtime.** The systems side: what the Mac is doing, how much the agent may use, and the model execution that obeys that budget.

The two halves meet at the inference runtime. The harness asks for tokens, and the controller decides how expensive those tokens are allowed to be.

## Design pages

- [Activity sensing](activity-sensing.md)
- [Agent harness](agent-harness.md)
- [Memory and retrieval](memory-and-retrieval.md)
- [User interaction](user-interaction.md)
- [Resource monitoring](resource-monitoring.md)
- [Adaptive compute](adaptive-compute.md)
- [Inference runtime](inference-runtime.md)
- [Evaluation](evaluation.md)
- [Distributed inference](distributed-inference.md)

## Open questions

- Is the controller a separate component, or does the agent regulate itself? The proposal allows both.
- Is this one process or several? A supervisor that can pause or kill the model process would be a strong guarantee against interference.
- Sensing, embedding for retrieval, and monitoring all cost compute too. Does the controller budget the whole agent, or only the LLM?

## Related

- [Vision](../project/vision.md)
- [Open questions](../project/open-questions.md)
