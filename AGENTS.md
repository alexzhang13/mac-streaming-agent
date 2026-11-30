# AGENTS.md

## What this project is

A research project scoping an always-on, fully local background agent for Apple Silicon Macs.

A local LLM continuously collects information about what the user is doing, keeps notes and memory, and occasionally sends a notification with helpful information, a link, something it remembers, or a question.

The defining requirement is that the agent is **adaptive**: it runs on spare compute. It tracks the Mac's processes and resource load and adjusts its own compute and memory use so that it does not interfere with the user's other work. The user can ask it to be more powerful; otherwise it backs off.

The project started from the course proposal "Designing Long-running, Private Agents on Consumer Apple Devices", summarized in `wiki/sources/tinyml-project-proposal.md`.

## Hard constraints

- **No interference.** The agent must not degrade the user's foreground work. Any design that trades user responsiveness for agent quality is wrong by default.
- **Fully private.** User activity data never leaves the machine. Do not add cloud LLM APIs, telemetry, or remote logging to the agent runtime.
- **Consumer hardware.** The target is a MacBook in daily use, with unified memory shared between the model and every other app.

## Current state

There is a first core implementation in `core/` (Python under uv, MLX): a StreamingLLM harness and two model loaders, screen sensing, hardware sensors and an adaptive policy, and an agent loop with a memory folder, a sandboxed Python tool and notifications. Around it are a temporary chat TUI in `tui/chat/`, a HUD in `ui/`, and a Swift profiler in `profiling/`. Nothing about the stack is decided beyond what is recorded in `wiki/project/decisions.md`.

Do not scaffold code, choose frameworks, or add dependencies unless the user asks for it.

## How we work

- **One step at a time.** The user is working through the exploration steps in `wiki/project/roadmap.md` one by one. Do the step that was asked. Record adjacent ideas and findings in the wiki instead of acting on them.
- **Ask before heavy work on this machine, and do not make large memory allocations.** This MacBook has 24 GB and was already swapping. A StreamingLLM check of one 4-bit model reached 14 GB in a single process, and several overlapping copies showed up as roughly 30–60 GB under Cursor. (user, 2026-11-26) That is extremely dangerous. It swaps the machine out from under the user. Do not download a model, load one, grow a long context, or start a second copy unless the user has agreed to that specific run. If a process climbs past a few gigabytes, stop it.
- **Measure, then claim.** Performance numbers go in the wiki only if they were measured here or are cited to a source. Record the machine, model, quantization, and command with every measurement.

## The wiki

`wiki/` is the project's knowledge base. Agents maintain it, and later work draws from it. Start at `wiki/ENTRY.md`, which holds the page index and the full conventions.

1. **Read first.** Before a task, read `wiki/ENTRY.md` and the pages for the area you are touching.
2. **Write back.** When you learn something, make a decision with the user, or finish an exploration step, update the relevant page in the same session.
3. **Mark provenance.** Say where each claim comes from: the user, a source page, or a measurement. Anything from your own background knowledge that you did not check goes under an "Unverified" heading.
4. **Keep the index and log current.** Add new pages to `wiki/ENTRY.md` and append an entry to `wiki/LOG.md` for every wiki change.
5. **Do not silently overwrite.** If new information contradicts a page, update the page and note the change in the log.
