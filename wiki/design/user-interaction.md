---
title: User interaction
type: design
status: draft
updated: 2026-12-03
---

# User interaction

This area is responsible for everything the user sees and controls: the notifications the agent sends, the questions it asks, the minimalist live HUD, and the way the user tells it how much power to use.

## What we know

### Debug metric history (2026-12-03)

The user requested time-window graphs for the Mac metrics next to Metrics in debug mode (user, 2026-12-03). Implemented a **History** tab with 1/5/15/30-minute windows, pause/resume and a session Clear button. It charts all numeric Mac telemetry already published in the HUD snapshot: system/CPU/GPU and memory-bus power, used/total/headroom/swap memory, compression and swap-out rates, P/E-core activity, GPU activity/P-state, die temperature, fan RPM/percent, battery/source and macOS memory pressure. Separate cards cover normalized policy pressures, allowed duty and agent footprint/cache, CPU, context, decode rate and waiting observations. Memory-bus watts are explicitly labeled as power rather than bandwidth. (Implementation inspection: `MetricHistory.swift`, `MetricHistoryView.swift` and `build_hud_payload`.)

History is numeric-only, held locally in the HUD process while it runs: at most 3,601 samples spanning 30 minutes, sampled from incoming snapshots no faster than twice per second. It does not start inference or add runtime sensor polling. Pause freezes the view while collection continues; Clear resets this HUD session. Duplicate snapshots are skipped, backward timestamps reset the buffer, unavailable values and sensing gaps break chart lines, and plot reduction preserves spikes. The five newly exposed sensor fields are optional for compatibility with older snapshot producers; an already-running agent needs a restart to publish those fields. (Implementation inspection; the buffer retains no screen text, notifications or images.)

Validation on this development Mac: release Swift build passed; `uv run pytest -q tests/test_hud_usage.py` passed; `bash ui/TinyJarvisHUD/Tests/run-history-checks.sh` passed sampling/retention/rollback/gap/zero/spike checks. A separate preview HUD consuming a bounded sensor feed, without loading a model, visibly rendered the charts and unavailable readings; 1/30-minute selection, pause/resume and Clear were exercised, and the final label layout was checked. These are functional checks, not a measured overhead or non-interference claim.

### Notification audit and refinements (2026-12-03)

The debugger has a Sent tab retaining the latest 32 runtime-emitted notifications with timestamps, full bodies and expandable captured evidence, plus an action to open the saved JSONL log. Runtime emissions are appended to state-dir/notifications.jsonl, including outside debug; debug traces additionally record scrubbed observation text and attempts/refusals. These are private local artifacts. Publication into HUD JSON is tracked separately from actual UI display; the [audit](../experiments/notification-quality.md) saw all 14 emitted IDs in HUD JSON but rated none useful. The release HUD build passed; this session did not visually verify the new tab.

- TinyJarvis runs in the background with an **icon in the top-right menu bar** that the user can open or minimize (like the Codex character). (user, 2026-11-29)
- Minimalist overlay UI design: a small floating **notification card in the top-right**, and in **debug mode**, a compact **`DEBUG MODE` overlay in the top-left** showing only the 5 most important live metrics (Power, Memory, Bandwidth, Thermals, Strategy/TPS). (user, 2026-11-29)
- Implemented in `ui/TinyJarvisHUD/` (native SwiftUI, non-activating floating `NSPanel`s so typing focus is never stolen), reading atomic snapshots from `~/.tinyjarvis/hud_state.json` written by `core/agent/`. Run with `uv run python -m core.agent --debug --launch-hud --notify "Hello"`.
- **Debug Context / RAG File Viewer tab (added 2026-11-29):** The top-left `DEBUG MODE` panel now has two tabs — **`Metrics`** (the original 5-metric live readout) and **`Context`** (a lightweight, strictly **read-only** file/index viewer over the active `MemoryFolder` / RAG context). Displays live KV token utilization (`KV X/YK`) + file count/size, category filter chips (`All`, `Notes`, `Log`, `Sent`, `Frames`), pinned core files (`now.md`, `user.md`, `README.md`) + newest-first file index, read-only text (capped at 64 KB preview) & screenshot preview, and one-click **Open in Finder** / **Reveal in Finder** buttons (plus a menu bar shortcut `Cmd+O`). Wired to `memory_root` and `context` fields emitted in `hud_state.json` (with `--memory` CLI fallback). (user, 2026-11-29)
- **Agent usage and HUD interaction (2026-12-02):** Per the user's request, the Metrics tab now shows a separate agent block below the system totals: main-process physical footprint (MiB), interval CPU usage (100% = one core), live KV tokens/budget, pending observations and allocated KV/recurrent state (MiB, included in process memory). Allowed duty cycle is displayed separately from actual CPU usage. CPU time is read with `time.process_time()` over monotonic wall time; it excludes helper processes and GPU execution. Footprint already comes from the existing sensor snapshot. Per-process watts are explicitly unavailable: current power sensors report system/subsystem watts. These are implementation findings from `core/agent/loop.py`, `core/monitor/sensors.py`, and the HUD sources, not an overhead measurement.
- **Full-blast strategy display (2026-12-02):** The HUD badge/color now follow `strategy.running` rather than the policy recommendation when enforcement is off, and Metrics separately labels `Policy OFF · recommended: …`. Optional JSON fields preserve compatibility with older snapshots. A saved default HUD snapshot inspected this session had `enforced=false`, `running=S0 FULL_BURST`, duty 1.0 and balanced capture, while `code=S4 EVICT_COLD` was only the recommendation. The launcher passes `--full-blast`; the loop overrides runtime and sensing to S0. This was a misleading display, not evidence of applied S4 throttling. Source/snapshot inspection only; no model run or process restart. Release HUD build and no-model payload regression check passed.
- **Reset Context (2026-12-02):** The Context tab has a `Reset Context` button with a visible note that saved notes/history are kept. The HUD atomically writes a UUID request to the agent-advertised `control_dir/reset-context.request`; the agent acknowledges success/failure through snapshot fields. Older agents without this capability leave the button disabled with a restart hint. Pending, success, failure and delayed acknowledgement states are displayed. Reset interrupts background work at a pacing boundary and is applied between turns after rollback; an in-progress direct answer finishes first. It resets the stream's attention/recurrent state, token history and speculative state, discards queued observations and old screenshot attachments, and removes `kv.safetensors` so it cannot restore discarded context. It does not load an unloaded model. Notes, journal, logs, screenshots on disk and indexes are kept. The next capture requests fresh OCR within the active sensing policy and seeds full current text rather than a delta, even for an unchanged screen. (implementation: HUD sources, `core/agent/loop.py`, `core/agent/environment.py`, existing `StreamingLLM.reset`)
- **Closing panels and duplicate prevention (2026-12-02):** The debug header now has an accessible × button; the notification card retains its dismiss ×. Menu bar → `Close All Panels` (Cmd+W) hides debug and dismisses the current notification; debug can be reopened from the existing toggle. An explicit close suppresses automatic reopening on debug snapshots. `Quit TinyJarvis HUD` still exits the HUD process. HUD startup holds an OS file lock per canonical state-file path to prevent duplicate overlays for the same feed; separate state files may have separate HUDs. Two legacy HUD processes for the default state file were identified and terminated at the user's request, and a process check confirmed both were gone. The associated Python agent processes were left running. Release build and diff checks passed; new close controls were not clicked in a live UI. (source/process inspection)
- **Async capture diagnostics (2026-12-02):** Debug Metrics now shows capture pipeline duration (or current in-flight age), completed-observation age, queue depth, dropped-delivery count and capture errors. The caption/tooltip distinguishes capture age from model ingestion age. Live sensing is asynchronous by default; settings and resets invalidate old capture generations without waiting on OCR. Release HUD build passed; no live clicking or native capture/model run was performed for this change. (implementation/source inspection; see [Activity sensing](activity-sensing.md))
- **Moving and clicking (2026-12-02):** Both floating panels have header drag grips. Refreshes preserve their positions, and debug tab resizing preserves the top-left corner. Positions last for the HUD session. Metrics and Context use the full rectangular tab area as their click targets. Existing first-click/non-activating panel fixes are preserved. (implementation, HUD source inspection)
- **Why Context grows:** The badge beside Context is the count of files in the memory folder, now explicitly labeled `files`; new observation logs, notes, sent messages and retained frames can increase it. It is separate from the bounded live KV token count. The KV count grows as observations/questions/replies enter the stream, with eviction at the budget and possible pressure-driven trimming; background turns are rolled back after completion. (implementation: `HudState.swift`, `core/agent/environment.py`, `core/agent/loop.py`, `core/harness/streaming.py`)
- It gives small notifications if it thinks the user is confused about something and tries to help figure out what they are trying to do, and may recommend things to search online (without ever performing web searches itself). (user, 2026-11-29)
- The agent may ping the user with a notification to provide helpful information, links, or things it remembers. (user, 2026-11-26)
- The agent may prompt the user with a question. (user, 2026-11-26)
- The user can ask the agent to be more powerful. (user, 2026-11-26)
- The [proposal](../sources/tinyml-project-proposal.md) describes an interface for monitoring and for providing the user with information, without detail.

### Asking the agent, and its notifications

Built 2026-11-29; see [Agent harness](agent-harness.md). Run twice with the 4B over a two-minute session ([live runs](../experiments/agent-live-run.md)); it sent no background notification in either.

- **Asking.** `uv run python -m core.agent --ask "What am I working on?"` hands the question to the agent that is already running and prints the answer. The answer also appears as a HUD card. A question interrupts background work, runs unthrottled, and loads the model if it is unloaded.
- **Notifications (default revised 2026-12-02, user request).** Live commentary is on by default, with a 5 s best-effort target. Short model-generated notifications may arrive sooner. If the model is busy, the sensor tick shows a clearly labelled `Live screen · captured text` excerpt with the age of the last screen change; it is not presented as generated advice. This also covers unchanged screens but pauses during direct answers. `--quiet` selects helpful-only notifications and duplicate suppression; adaptive backoff is separately opt-in via `--adaptive-policy`. The target is not a measured hard deadline across blocking OS/model/tool calls.
- **What a notification is for** (user, 2026-11-29, D25). The prompt (`core/prompts/agent.md`, "When to notify") names these situations:
  - *Stuck while writing.* The user stops in the middle of a document or is stuck on its structure. The agent offers one concrete way forward from what is on the page.
  - *Looking for something.* The agent suggests where to look: a certain website, or a certain application on the Mac. It recommends a search and never runs one (D16).
  - *Trying to remember.* The agent searches its memory and asks whether the user is looking for X.
  - Carried over from the first prompt, the agent's wording and not the user's: returning to the same error, and reminders the user asked for.
- **Noticing that the user has stopped.** An unchanged screen produces no new observation, and before 2026-11-29 the model only got a turn when one arrived, so it could not see a stop. Now a screen unchanged for `stall_s` (180 s, a placeholder) gets one background turn, which says how long nothing has changed and how long since the user's last input. In the one [long-run pilot](../experiments/agent-long-run.md) the 4B did not tell them apart: it tried to notify at lunch as well, and later sent nothing at a real stop.
- Every notification and every answered question is appended to the memory folder's `sent/`.

### Chatty mode sends the same advice several times (measured 2026-12-02)

`--chatty` is the default. In that mode `_notify_tool` skips **both** of its guards: the
same-notification check iterates `[] if self.chatty else self._sent_today()`, and the rate floor is
`0.0 if self.chatty`. That was a deliberate trade when chatty mode was narration and the goal was a
5 s cadence (logged 2026-12-02, "same-notification guard dropped at that cadence"). Chatty mode was
then rewritten from narration to advice, and the trade no longer holds: repeated advice is the thing
the user objected to in the first place.

Measured on a 180 s live run with the 4B (`experiments/env/guarded_live_run.py`, memory folder in
`experiments/env/results/live_run_state/`): **8 notifications in 3 minutes, 5 of which (62%) the
non-chatty guard would have refused as repeats** — "Puffer Party Slide" three times inside one
minute with near-identical bodies, "Next Step" three times. The repeats are not a model failure
alone: the prompt tells it not to repeat and lists what it already sent, but nothing enforces it.

**Fixed 2026-12-02** at the user's request, by the middle option: the repeat check runs in chatty
mode too, but over `CHATTY_REPEAT_S` (180 s) rather than the whole day, so the agent can come back
to a topic later without saying the same thing three times in a minute. `_recent_sent` holds the
last 32 notifications with their times. The rate floor stays off in chatty mode, since the 5 s
target is what the user asked for and the sensor tick already covers slow generation. Pinned by
`tests/test_live_cadence.py::test_live_mode_refuses_the_same_advice_again_but_lets_a_topic_come_back`.

### Full blast: seven brakes, not one (2026-12-02)

The user reported that full blast was "still extremely slow and backs off too much", and asked for
a notification on every screen change with no backoff "unless the screen physically hasn't
changed", plus a place to ask one-off questions. `--full-blast` had been a bare alias for
`--ignore-policy`, which only turned off the *resource* policy; every brake on **talking** stayed
on. Each of these was found by measuring, and each was individually enough to produce near-silence:

| Brake | Was | Under `--full-blast` now |
| --- | --- | --- |
| Notification repeat check | word overlap over a time window | only an unchanged window dhash refuses |
| Notification rate floor | 5 s cooldown | off |
| Yield while writing (`_check_stop`) | cut short after 2 s on any new observation | never |
| **Yield at the tool boundary (`_turn`)** | **any waiting observation discarded the turn** | never |
| **Capture breaker** | **flat 120 s after 2 failures** | 5 s, doubling, capped at 120 s |
| **Dedup thresholds** | `balanced`: 90% text similarity, dhash ≤ 4 | `blast`: 99%, dhash ≤ 1, 0.5 s poll |
| **Turn length** | 4 steps, ~18 s per turn | 2 steps: one notify, one closing line |

The two that mattered most were not pacing settings at all:

- **The tool-boundary yield.** `_turn` rechecked the inbox before running each tool. At a 0.5 s poll
  the inbox is never empty by the time the model has finished writing, so the turn was killed
  between *composing* a notification and *sending* it. Measured: **34 replies written, 6 sent, 21
  turns lost at that boundary.** Both yield sites now share one rule (`_should_yield_to_inbox`).
- **Dedup.** `balanced` treats a screen whose text is 90% similar as unchanged, so a screen where
  one line moved produced no observation at all. With the `blast` profile the same 180 s window
  went from **2 observations to 105**, gap median 0.79 s.

A refused notification in this mode is also terminal now rather than an invitation to retry: the
screen cannot change inside a turn, so a second notify in the same turn can never succeed, and
turns were burning all their steps on retries that could not work (19 notify calls, 6 sent).

### Asking a one-off question from the notification panel (2026-12-02)

Asked for by the user. The notification panel now always carries an **Ask TinyJarvis** box under
the card, so it is there whether or not the agent has anything to report; typing a question and
pressing Return shows "Thinking…" and then the answer inline, selectable. Menu item **Ask
TinyJarvis… (⌘K)** brings the panel back after Close All Panels.

It uses the protocol `python -m core.agent --ask` already used: the question is written to
`<state_dir>/ask/<id>.partial` and renamed to `<id>.question` so the agent never reads a
half-written file, and the answer comes back as `<id>.answer`. `ask_dir` is published in the HUD
state file. A question still preempts background work in full blast -- the one thing that does --
so an answer arrives mid-commentary rather than behind it.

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

## What a notification is for (user, 2026-12-03)

Asked directly, after rating the live output "extremely unuseful". These answers are decisions,
not agent inference, and they override the earlier prompt rules they contradict.

- **It exists to catch what the user would miss.** Restating a sentence they are looking at is
  worthless; assume they have read their own screen.
- **Content sources, in the user's priority:** a gap (what they are missing), a connection across
  sources seen at different times, and the current screen's content. Drawing on their past is the
  fallback for a static screen, not the main mode.
- **Preferred shape: a question that unsticks them** - the thing they would overlook, the case
  their work does not cover. Not a reminder, not a retrieved artifact, not a conflict alert.
- **On an unchanging screen it should reach into memory** for something they would want, rather
  than going quiet. The user explicitly rejected "silence is correct" and rejected lowering the rate.
- **Hedged uncertainty is allowed** when clearly marked: a useful guess beats silence. The hedge
  must attach to the inference; a quoted number, date or name must still be exactly what the source says.

This reverses three rules that were in `core/prompts/tick_chatty.md`: it had forbidden questions
("do not invent ambiguity or ask whether help is wanted"), forbidden hedging, and forbidden
cross-source links ("connect windows only when they explicitly concern the SAME task/entity").
The entity rule survives in weakened form: a speculative link must be marked as speculative and must
name what specifically connects the two, since shared generic words are not a link.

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
