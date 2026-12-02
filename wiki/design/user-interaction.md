---
title: User interaction
type: design
status: draft
updated: 2026-11-29
---

# User interaction

This area is responsible for everything the user sees and controls: the notifications the agent sends, the questions it asks, the minimalist live HUD, and the way the user tells it how much power to use.

## What we know

- TinyJarvis runs in the background with an **icon in the top-right menu bar** that the user can open or minimize (like the Codex character). (user, 2026-11-29)
- Minimalist overlay UI design: a small floating **notification card in the top-right**, and in **debug mode**, a compact **`DEBUG MODE` overlay in the top-left** showing only the 5 most important live metrics (Power, Memory, Bandwidth, Thermals, Strategy/TPS). (user, 2026-11-29)
- Implemented in `ui/TinyJarvisHUD/` (native SwiftUI, non-activating floating `NSPanel`s so typing focus is never stolen), reading atomic snapshots from `~/.tinyjarvis/hud_state.json` written by `core/agent/`. Run with `uv run python -m core.agent --debug --launch-hud --notify "Hello"`.
- **Debug Context / RAG File Viewer tab (added 2026-11-29):** The top-left `DEBUG MODE` panel now has two tabs — **`Metrics`** (the original 5-metric live readout) and **`Context`** (a lightweight, strictly **read-only** file/index viewer over the active `MemoryFolder` / RAG context). Displays live KV token utilization (`KV X/YK`) + file count/size, category filter chips (`All`, `Notes`, `Log`, `Sent`, `Frames`), pinned core files (`now.md`, `user.md`, `README.md`) + newest-first file index, read-only text (capped at 64 KB preview) & screenshot preview, and one-click **Open in Finder** / **Reveal in Finder** buttons (plus a menu bar shortcut `Cmd+O`). Wired to `memory_root` and `context` fields emitted in `hud_state.json` (with `--memory` CLI fallback). (user, 2026-11-29)
- It gives small notifications if it thinks the user is confused about something and tries to help figure out what they are trying to do, and may recommend things to search online (without ever performing web searches itself). (user, 2026-11-29)
- The agent may ping the user with a notification to provide helpful information, links, or things it remembers. (user, 2026-11-26)
- The agent may prompt the user with a question. (user, 2026-11-26)
- The user can ask the agent to be more powerful. (user, 2026-11-26)
- The [proposal](../sources/tinyml-project-proposal.md) describes an interface for monitoring and for providing the user with information, without detail.

### Asking the agent, and its notifications

Built 2026-11-29; see [Agent harness](agent-harness.md). Run twice with the 4B over a two-minute session ([live runs](../experiments/agent-live-run.md)); it sent no background notification in either.

- **Asking.** `uv run python -m core.agent --ask "What am I working on?"` hands the question to the agent that is already running and prints the answer. The answer also appears as a HUD card. A question interrupts background work, runs unthrottled, and loads the model if it is unloaded.
- **Notifications.** The model sends one with its `notify` tool: a title, one or two sentences, and optionally a search the user could run. The loop allows one per `notify_interval_s` (300 s, a placeholder). The prompt tells the model to notify only when it helps right now.
- **What a notification is for** (user, 2026-11-29, D25). The prompt (`core/prompts/agent.md`, "When to notify") names these situations:
  - *Stuck while writing.* The user stops in the middle of a document or is stuck on its structure. The agent offers one concrete way forward from what is on the page.
  - *Looking for something.* The agent suggests where to look: a certain website, or a certain application on the Mac. It recommends a search and never runs one (D16).
  - *Trying to remember.* The agent searches its memory and asks whether the user is looking for X.
  - Carried over from the first prompt, the agent's wording and not the user's: returning to the same error, and reminders the user asked for.
- **Noticing that the user has stopped.** An unchanged screen produces no new observation, and before 2026-11-29 the model only got a turn when one arrived, so it could not see a stop. Now a screen unchanged for `stall_s` (180 s, a placeholder) gets one background turn, which says how long nothing has changed and how long since the user's last input. In the one [long-run pilot](../experiments/agent-long-run.md) the 4B did not tell them apart: it tried to notify at lunch as well, and later sent nothing at a real stop.
- Every notification and every answered question is appended to the memory folder's `sent/`.

### The temporary chat TUI

`tui/chat/` is a terminal chat for talking to the harness while it is built. It is temporary and is not the agent's interface. (user, 2026-11-26) Run it with `uv run python -m tui.chat`, with `--loader chunked`, `--budget N`, or `--model REPO` as options.

- It is laid out like ChatGPT: a sidebar, a message column, and a composer. It is written with Textual.
- It stores nothing. It shows the current chat, and "New chat" or Ctrl+N starts a new stream. Esc stops a reply.
- The sidebar shows the context against the budget, the length of the true history and how much of it has been evicted, and memory: the process, the weights, and the KV cache.
- A bar above the composer stands for the full history. The parts still in context are green, which is the system prompt at the start and the recent tokens at the end. Evicted tokens are grey.
- The model runs on one background thread, so the interface stays responsive while it loads and generates.

It was run against the real model; see [StreamingLLM harness on Qwen3.5-4B](../experiments/streaming-harness-qwen35-4b.md). Evicted messages stay on screen, since the screen shows the true history. Nothing in the message column marks where the context begins. Only the bar does.

## Unverified

Candidate surfaces. These are agent ideas and none has been tried.

- macOS Notification Center, for pings.
- A menu bar item, for status, the power setting, and a pause control.
- A small chat window, for answering the agent's questions and asking it things.

## Open questions

- When is a notification worth the interruption? An agent that interferes with the user's attention fails the same constraint as one that interferes with their compute.
- How often may it notify? There is a minimum interval now. A budget per day or a quiet mode may still be needed.
- How does the user answer a question, and how does the answer get back into the stream?
- What is the control for power: named modes, a slider, or explicit caps? See [Adaptive compute](adaptive-compute.md).
- Can the user see what the agent is tracking and what it has stored? See [Memory and retrieval](memory-and-retrieval.md).
- How do we judge whether a notification was helpful?

## Related

- [Agent harness](agent-harness.md)
- [Adaptive compute](adaptive-compute.md)
- [Evaluation](evaluation.md)
