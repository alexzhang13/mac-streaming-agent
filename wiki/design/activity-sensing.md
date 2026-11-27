---
title: Activity sensing
type: design
status: stub
updated: 2026-11-26
---

# Activity sensing

This area is responsible for how the agent learns what the user is doing, and for turning that into something the model can read.

## What we know

- The agent will always be collecting information about what the user is up to and what they are doing. (user, 2026-11-26)
- Asking the agent to be more powerful might mean it tracks more things. The user raised this as a possibility. (user, 2026-11-26)
- The [proposal](../sources/tinyml-project-proposal.md) names monitoring user workflows, continuous note-taking, and activity monitoring as target uses.
- The proposal's demo is narrower: it processes work snippets that the user provides.

## Unverified

Candidate signals. This is agent background knowledge about macOS, and none of it has been tried.

- **Frontmost app and window title.** Cheap, and gives coarse context.
- **On-screen text through the Accessibility API.** Gives the text of the focused window. It needs the Accessibility permission.
- **Screenshots with OCR or a vision model.** The most general signal and the most expensive. It needs the Screen Recording permission.
- **Browser URL and page title.**
- **Clipboard contents.**
- **File system events** in chosen folders.
- **Calendar, and other structured sources.**

The signals differ widely in compute cost, which makes the choice of signals a knob for the [adaptive compute](adaptive-compute.md) controller.

## Open questions

- Is the first version passive sensing, user-provided snippets as in the proposal, or both? See [Open questions](../project/open-questions.md).
- Which signals go into the first version?
- How is activity represented as text for the model, and how many tokens per minute does that produce? The token rate determines how much inference the agent needs just to keep up.
- How do we filter and deduplicate before anything reaches the model? Most screen activity is repetitive.
- What must never be captured? Password managers, private browsing windows, and apps the user excludes are the obvious cases.
- Is raw captured data kept, or only what the agent writes about it?

## Related

- [Agent harness](agent-harness.md)
- [Memory and retrieval](memory-and-retrieval.md)
- [Resource monitoring](resource-monitoring.md), which overlaps on frontmost app and idle time
