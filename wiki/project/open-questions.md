---
title: Open questions
type: project
status: draft
updated: 2026-11-26
---

# Open questions

Cross-cutting unknowns. Questions that belong to one design area live in the "Open questions" section of that area's page.

When a question is answered, move the answer to [Decisions](decisions.md) or to the relevant design page, and delete it here.

## Where the proposal and the current vision differ

- **Passive sensing or user-provided input?** The proposal's demo processes "user-provided work snippets". The user's description (2026-11-26) is an agent that is always collecting information about what the user is doing. See [Activity sensing](../design/activity-sensing.md).
- **How proactive is the agent?** The proposal describes an interface for monitoring and providing information. The user's description adds notifications and questions initiated by the agent. See [User interaction](../design/user-interaction.md).
- **Heuristics or MILP?** The proposal's methodology describes heuristic-based cost models. Its abstract names a MILP for optimal placement under memory, communication, interference, and migration constraints. Those constraints read like the multi-device setting. It is unclear whether a MILP is intended for the single-device controller. See [Adaptive compute](../design/adaptive-compute.md).
- **Who decides the allocation?** The proposal says compute is allocated "under a cost model (or by the agent harness itself)". An external controller and a self-regulating agent are different designs.

## Project-level

- **What are the exploration steps, and in what order?** The user has steps in mind that are not yet listed. The [Roadmap](roadmap.md) holds an agent draft.
- **What hardware are we targeting?** The development machine is an Apple M4 Pro with 24 GB and 14 cores (10 performance, 4 efficiency), on macOS 26.5.2. Measured 2026-11-26; see [Mac profiler sample](../experiments/mac-profiler-sample.md). Whether any other machine is in scope is still open. It bounds which models are candidates at all.
- **What does "not interfering" mean in measurable terms?** We need a definition before we can evaluate any controller. See [Evaluation](../design/evaluation.md).
- **What does "more powerful" change?** Candidates are a larger model, a larger KV window, more frequent thinking, or more signals tracked. The user raised the last one as a possibility.
- **What is the timeline?** The proposal has a three-week plan with no start date.
- **Which model is meant in week 1?** The proposal spells it both "DailyRose-27B" and "DaisyRose-27B".
- **What is the process model?** The core is Python under uv with MLX (D9 in [Decisions](decisions.md)), and the profiler in `profiling/` is Swift. How the always-on agent is split into processes is not decided. A background agent on macOS may also need native pieces for sensing and notifications.
- **Is llama.cpp still wanted?** The user named it as a possible starting point for basic inference. The first implementation uses mlx-lm only. See [Inference runtime](../design/inference-runtime.md).
