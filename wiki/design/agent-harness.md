---
title: Agent harness
type: design
status: draft
updated: 2026-12-03
---

# Agent harness

This area is responsible for the always-on loop around the model: what goes into the token stream, when the model generates, which tools it has, and how it keeps working across hours and days.

## What we know

### Notification audit and refinements (2026-12-03)

The user rejects treating unchanged pixels as exhausted information (user, 2026-12-03). This supersedes the earlier full-blast same-screen notification ban. Distinct advice can now pass on the same screen; repeats remain checked even after pixel changes. Live mode reconsiders captured evidence every five seconds or the configured notification interval, subject to the existing compute strategy. A later refinement rotates up to eight recent window passages and requires source evidence in live notification calls. The [audit](../experiments/notification-quality.md) records 0/14 useful live and 1/9 useful on targeted replay despite exact source matching. Live instructions now load per tick without a duplicate sink copy, and sent history is scoped to the focused source. Opt-in experimental grounding and same-model review stages (default off) are not a validated quality fix; the grounding trial was stopped by the swap guard after a partial 1/2 useful result.

From the [proposal](../sources/tinyml-project-proposal.md).

- The harness is built around StreamingLLM, which gives bounded KV cache use while running forever.
- It adds RAG, memory, and an interface for monitoring and giving the user information.
- The agent gets tools to manage its context and to retrieve and store durable information on the system.
- The demo is a note-taking assistant that processes work snippets incrementally and maintains a running summary.
- The design will draw on Headlong (an agent that thinks in a sleep cycle and stays active continuously), OpenClaw, Hermes Agent, MemGPT, and Recursive Language Models, composed with StreamingLLM.
- The harness may also be the thing that adjusts the agent's compute. See [Adaptive compute](adaptive-compute.md).

From the user (2026-11-26, 2026-11-29).

- The main goal is **TinyJarvis**: an always-on background assistant with infinite context via StreamingLLM plus background retrieval over its **true history \(\mathcal{H}\)** via **RLM** (a sandboxed Python REPL with access to a sub-agent tool as a function + a RAG index). (user, 2026-11-29)
- For full privacy, the agent is **never given web-based search tools**; it may recommend searches for the user to run online, never execute them itself. (user, 2026-11-29)
- Its basic form tracks what the user has been doing over time, maintains a RAG-indexed chronological summary of work/history, and sends small notifications when it thinks the user is confused about something to help figure out what they are trying to do. (user, 2026-11-29)
- For now the implemented harness is StreamingLLM as a simple back-and-forth chatbot with the system prompt `You are a chatbot.`
- There is a true history of everything the model has seen. Prefixes other than the system prompt are evicted to hold the context at a budget, 8K tokens to start.
- Prompts live in `.md` files.

### What is built

`core/harness/streaming.py`, about 160 lines. It has no tools and no memory, and it answers when it is called. The loop around it is in the next section.

- `StreamingLLM(model, tokenizer, system_prompt, budget=8192)` holds `tokens`, the true history, and one cache per layer.
- `reply(text)` appends a user turn to the stream and yields the reply as it is generated. `reset()` starts a new stream.
- `window` gives the ranges of the history still in context, the sink and then the recent tokens. `context` is the number of tokens in the KV cache, and `cache_bytes` is its size.
- The stream is one sequence of tokens in the model's chat format. The system prompt is rendered once and is the sink. Each turn appends only the new tokens, so nothing is re-encoded.
- Eviction cuts at token boundaries in blocks of 256, so the oldest surviving turn is usually cut mid-message.
- Thinking is off (`enable_thinking=False`). Sampling is temperature 0.7, top-p 0.8, top-k 20.

### The agent loop

Built on 2026-11-29 from the user's brief of that day. Checked with unit tests on a tiny random model and a scripted screen and policy (`uv run pytest`, 47 passing), and with two live runs with the 4B: [Agent live runs with the 4B](../experiments/agent-live-run.md). In that run the model called the tools in the right format, kept `now.md` and recalled planted facts from the folder, and it also answered from a stale note, sent no background notification, and wrote one invented topic note. The policy cut the window to a few hundred tokens eight times in two minutes. After fixes and the trim decision (D24), a second run answered every question correctly, and the policy left the agent time for one background turn.

What the user specified (2026-11-29):

- The sliding window is 16K tokens.
- What persists between restarts is the active KV cache: the sink, which is the system prompt, and the ongoing window.
- The agent always receives information from the environment.
- It has basic RAG and RLM tools over one memory folder; see [Memory and retrieval](memory-and-retrieval.md).
- It can be queried, including about what the user is doing, and it sends a notification every so often when it thinks that would help.

How it works (`core/agent/loop.py`, one thread):

- **Tick**, every 0.5 s (screen polling defaults to 1 s): sample the sensors, let the policy pick a strategy, observe the screen when due, write the HUD file. The environment appends each new observation to the folder's `log/`, with or without a model.
- **Work**, after each tick: feed pending observations and process new information without an added delay by default (`think_interval_s=0`). Live mode coalesces a backlog into the latest full observation; the complete captured history remains on disk. Adaptive pacing is opt-in. Questions still take priority.
- **A stop.** When the screen has not changed for `stall_s` (180 s), the model gets one background turn that says so, once for each unchanged stretch. This is how it can notice that the user has stopped writing. (built 2026-11-29 after the user asked for notifications when they stop or are stuck)
- **The clock.** Stamps and the think, notify and stall intervals read `agent.clock`, which is the wall clock unless a simulated day passes its own.
- **The stream** has three kinds of user turn: `[OBS time] App — window` for an observation, fed without asking for a reply; `[TICK time]` for a background turn; `[ASK time]` for a question from the user.
- **A turn** is the model writing, its tool calls running, and the results going back in as `<tool_response>` turns, for at most six rounds of 500 tokens for questions/selective turns; live commentary is limited to two rounds of 128 tokens.
- **A background turn is taken back out of the stream when it ends** (D26, built 2026-11-29). The stream is marked before the turn and rolled back after it (`StreamingLLM.mark` and `rollback`): the attention caches drop the turn's entries and the recurrent layers get back the state they had. A unit test checks that the next reply is token for token what it would be had the turn never happened. The window therefore holds observations, questions and answers, and none of the model's own background work. Tokens evicted to make room during the turn stay evicted. A turn cut short by a question or an unload is also taken back, and is taken again later.
- **The tick message carries instructions, without saved-memory reinjection** (changed 2026-12-02, user request). It includes time, observation/stall status and the new/stalled steps. It no longer reads or inserts `now.md`, journal lines, topic names or past notifications. Those remain on disk and available through `read`/`search`. Prompts prioritize the newest surviving `[OBS]` and explicitly treat retrieved notes as historical records. This supersedes the D26 automatic note injection; background rollback and harness journal append remain in place.
- **The journal is written by the harness** (D26). The first line of the model's closing words on a tick, unless it is `IDLE`, is appended to the day's journal as `- HH:MM line`. A `write` to a journal file by the model is always an append.
- **Two checks on `notify`** (D27, built 2026-11-29, `core/agent/loop.py`). A notification sharing 60% of its words (four letters and longer) with one sent today is refused, and the model is told when it sent it. A notification worded as a find ("Are you looking for", "It was in", "found", "this morning" and similar), or carrying a `quote`, is sent only if the quote is at least 12 characters, is in the first 600 characters of a passage under `log/` that `search` returned on this turn, and was not on the screen in the last 10 minutes. The user is shown the body, then `Seen in <window> at HH:MM: "<quote>"`. The agent's own notes are not accepted as a source, because in one run it had written its wrong answer into a topic note. Limits: the wording test is a list of phrases and can be dodged or tripped; a fact whose log has been trimmed away can no longer be quoted; the thresholds are placeholders.
- **Trim.** When the policy says TRIM_MEMORY, the window is cut to the sink plus 2,048 tokens of the newest history (D24), and can grow back to the budget once the strategy is ECO_CRUISE or better.
- **Pacing.** After every model step the loop ticks again, sleeps to hold the strategy's duty cycle, and waits while the strategy says pause. An unload ordered by the policy, or a question from the user, stops a background turn between tokens. A stopped turn is closed properly, so the stream stays well formed. A question is not throttled; only an unload stops it.
- **Persistence.** The KV cache is written to `kv.safetensors` on shutdown, before every unload, and every five minutes after a turn. On load it is restored if the model and the sink are the same. If only the prompt or the tools changed, the saved window is fed again behind the new sink. The file is outside the memory folder.
- **Context reset** (2026-12-02, user request). A HUD control-file request stops background work and applies `StreamingLLM.reset()` between turns, after any rollback. The saved KV file and pending observation/image buffers are cleared; external memory remains retrievable. The next capture seeds full current screen text within policy limits, and generation invalidation rejects a pre-reset in-flight result. Requests are acknowledged in the HUD; the reset path also works while the model is unloaded, without loading one.
- **Debug mode** prints every step and appends it to `trace.jsonl`: observations, strategy changes, each thing the model writes, each tool call with its result, notifications, loads and saves. The HUD's context line shows what the agent is doing.

Tools, in the format Qwen3.5's chat template teaches when given tools (`<tool_call><function=name><parameter=key>` with plain text values, so code needs no escaping). They are part of the sink, which is 1,734 tokens with the prompt (measured in the second live run, 2026-11-29; 1,635 before the prompt changes of that day).

| Tool | What it does |
| --- | --- |
| `search` | Hybrid BM25 and dense search over the memory folder (`chronological=True` preserves oldest→newest ordering for tracking evolving facts). |
| `timeline` | Recent chronological log entries (`limit=30`) for temporal/timeline queries. |
| `read` | A file in the folder, or a directory listing. |
| `write` | Replace or append one of the agent's own files. |
| `python` | A macOS Seatbelt-sandboxed Python session (`sandbox-exec`) whose working directory is the memory folder (plus optional read-only `CONTEXT_DIR` mount), exposing `search()`, `timeline()`, `subagent()`, and batched `subagents()`. |
| `notify` | A HUD card. In default live mode, generated commentary can arrive immediately; captured-text fallback targets 5 s updates. In selective mode the interval is a minimum cooldown. Model notifications are refused while answering a question. |

### Asynchronous sensing (2026-12-02)

Live capture now runs on a single owning worker with a bounded completion queue; native/SQLite resources never move across threads. `tick()` drains completed batches on every control tick and appends their original-timestamp evidence to the stream inbox. `run()` starts capture before model loading. The model and retrieval tools still execute on the agent thread. Context reset invalidates queued/in-flight capture generations and clears the old screen timeline. See [Activity sensing](activity-sensing.md) for ownership, overflow, cancellation and replay compatibility.

A stalled capture no longer blocks controls/HUD/model execution. It can still delay new information; synchronous model/tool calls can still delay consumption and notifications. Configured cadence is not a measured end-to-end latency guarantee. Debug capture age/queue/error readings expose this distinction.

### Interrupted prefill cleanup (fixed 2026-12-02)

A user-provided traceback showed `_Stop("new observations")` being masked by `UnboundLocalError: logits` in `StreamingLLM.feed` recovery. `_pace` executes after committing each chunk, including the final one. If interrupted there, all tokens are already fed, but cleanup attempted `_feed([])`, whose loop never defines logits. Recovery now only feeds a nonempty remaining tail, restores the pacing callback, and propagates the original stop for normal turn rollback. Regression checks cover final partial/full chunks, multi-chunk boundaries and a partially completed feed without loading a model. Targeted checks: 22 passed. This changes interruption cleanup, not the capture policy or context budget.

### Freshness bottlenecks checked 2026-12-02

Source inspection (`core/agent/loop.py`, `core/control/strategies.py`, `core/env/schema.py`, and `core/prompts/tick*.md`) distinguishes capture, ingestion and reasoning:

- Defaults revised at the user's request on 2026-12-02: balanced polling is 1 s, adaptive enforcement is off, commentary is on, and the added think delay is 0. Explicit adaptive mode still uses Eco/minimal sensing at 6/10 s and may pause.
- Background turns yield at a pacing boundary after 2 s when observations are waiting, then roll back before the queue is fed. Pending observations are also checked immediately before executing background tools, preventing an old-screen notification from being sent after a newer capture is already queued. Live backlog processing keeps the newest full observation; earlier captures remain in logs. Direct answers are not interrupted by new observations.
- The live notification target is 5 s since the last notification. The sensor tick can emit an explicitly labelled captured-screen excerpt while model generation is still in progress, including when the screen is unchanged; its age is visible. Generated commentary may arrive sooner. Capture now blocks only its worker; synchronous tool/prefill calls can still delay the consumer, so this is not a hard wall-time guarantee. No live cadence measurement was performed.
- Stream observations include at most 1000 characters of delta/full body. Before the 2026-12-02 fix, `_tick_prompt` repeated saved notes and sent summaries. This was removed in response to the user. New observations are still referenced by count and must survive in earlier KV; bounded latest-state injection is not implemented.
- Background turns **are rolled back**, including their generated text, so their raw output remaining in KV is not the mechanism. Their writes, journal summaries and notifications persist separately; after the 2026-12-02 fix they return through explicit retrieval rather than automatic tick injection.
- The recorded [fan-silence run](../experiments/fan-silence-under-load.md) saw 14 trims in five minutes and context pinned at 3212 tokens in 45/148 samples. This is evidence of policy churn in that run, not a reading of the current process.

Candidate next step: keep a bounded latest-observation snapshot and place its timestamp/evidence directly in each decision prompt, mark summaries as older derived memory, and recheck freshness before notifications. Backlog prioritization is now implemented in live mode; history is retained on disk. Add capture/ingestion/decision ages to the HUD before tuning throughput or policy. Latest-prompt injection and HUD age metrics remain proposals. The user explicitly requested an unthrottled default; adaptive protections remain available through an opt-in flag.

### Capture is off the agent thread, and what that changed (measured 2026-12-02)

The freshness notes above were source inspection and ended with "no live cadence measurement was
performed". One has now been made, without a model, and it settles the capture half of the
question. See [Environment sensing benchmarks](../experiments/env-sensing-benchmarks.md) §4.

- The slow updates the user reported were **blocking captures on the agent's only thread**. In the
  recorded 13:50–14:06 run, `ocr_window` timed out seven times at 10–25 s, and the loop's event
  gaps cluster at 27–34 s as a result. The 5 s update target could not be met because nothing in
  the loop ran while a capture was outstanding.
- `AsyncScreenCapture` (`core/agent/capture.py`) now owns the native client and the SQLite store on
  its own thread; the loop polls finished results and never waits for OCR. A generation counter
  invalidates results queued across a budget change or a context reset, and the queue drops its
  oldest entry rather than growing.
- Measured after the change: `tick()` median **44.3 ms**, max **58.4 ms**; observation gap median
  **1.01 s** against a 1.0 s configured poll; `dropped=0 discarded=0 capture_failures=0`. A hung
  daemon now costs a late frame, not the agent.
- The model half has now been measured too, on a guarded 180 s `--with-llm` run the user agreed to:
  **observation → notification median 6.69 s** (min 4.74, max 18.71), `tick` → first model output
  median 5.34 s, `sensing_failed` = 0. Down from the 27–34 s event gaps of the broken run, and still
  above the 5 s target.
- **The 1 s poll and the 2 s background yield were working against each other.** The model needs
  ~5.3 s to its first output, so a turn was usually preempted before it finished: **18 of 25 turns
  (72%) ended `stopped: new observations`, and only 9 of 25 (36%) produced a notification or
  journal line**. Most of what was left of the latency was turns being restarted and rolled back,
  not any one slow step.
- **Fixed 2026-12-02 by making the yield depend on which window the update is for.** A turn gives
  way after `YIELD_S` (2 s) only when the newest observation comes from a *different* window, since
  then it is writing about a screen the user has left. While they are still on the same window it
  runs to `SAME_SCREEN_YIELD_S` (15 s) instead. The agent tracks `_latest_context_key` from each
  observation and `_turn_context_key` for the running turn.

### A stop on the last chunk crashed the agent (fixed 2026-12-02)

`StreamingLLM.feed` finishes a stopped turn by running whatever tokens are left, so the stream stays
well formed. But `_feed` commits each chunk *before* calling `pace`, so a stop on the **final**
chunk left nothing to finish: the leftover slice was empty, the chunk loop never ran, and `_feed`
returned an unbound `logits`. The `UnboundLocalError` escaped `feed` and killed the whole agent
process from `run()`.

This was reached constantly rather than rarely, because the pacing stop above fires on most
background turns. `_feed` now returns `None` when there is nothing to run, and `feed` skips the
finishing call when the stop landed on the last chunk. Pinned by
`tests/test_streaming.py::test_a_stop_on_the_last_chunk_finishes_the_turn_instead_of_crashing`.

### The daemon now exits when its agent dies (fixed 2026-12-02)

`MacObserver --daemon` ends on EOF from stdin, which only works between requests: capture and Vision
OCR run on the same loop, and a refused screen-recording grant makes ScreenCaptureKit stall inside
one. Two daemons were found reparented to launchd, ~17% CPU each, long after their agents had gone.
The daemon now watches `getppid()` on its own thread and exits when the parent goes away, which
holds while the main loop is stuck and even when the agent is SIGKILLed. Verified by killing an
owner process with SIGKILL: the daemon exits within ~1 s.

### A replaced sampler must turn speculation off (2026-12-02)

Speculative decoding verifies draft tokens against the distribution named by `sampling`, which is
what makes it lossless; it never calls `self.sampler`. `StreamingLLM.__init__` already refused the
unsafe combination when a sampler was passed to the constructor, but a sampler **assigned after
construction** was silently ignored while speculation stayed on, so the reply stopped being the one
that sampler draws. `sampler` is now a property whose setter turns speculation off unless
`speculative=True` was asked for by name.

This was found through the tests, not the runtime: the agent's scripted tests install their sampler
after construction, and draft tokens were being spliced into their replies (`Q3` → `pr3`, `notify` →
`skinotify`). Eight of fifteen `tests/test_agent.py` cases failed because of it, which had hidden
the agent-loop coverage entirely. `tests/test_streaming.py` now pins the invariant. The production
path was never affected: `core/agent/loop.py` passes `sampler=None`, so speculation there is exact.

### Eviction instead of unconditional note reinjection

The user rejects repeatedly putting old notes back in front of the model and proposes willingness to evict, referencing CLM (user, 2026-12-02). See [Context Language Models](../sources/context-language-models.md). The prior latest-state proposal should not be read as preserving unconditional injection of old notes: removing that injection is the immediate recommendation. Keep durable files retrievable rather than mandatory prompt content. A model-editable live context is a further runtime capability; current file tools only edit external memory. Arbitrary edits must account for cached attention and hybrid recurrent state and respect foreground compute limits. Implemented 2026-12-02: `_tick_prompt` no longer reads saved notes, lists topic files, or loads previous notifications. Tick/system instructions now request relevant retrieval and prioritize recent observations. Existing ring eviction, resource policy, notification repeat/quote checks and memory files are retained. No arbitrary context-editing tool or queue scheduling change was added. Lightweight tests cover both tick types and confirm saved files remain readable/searchable without a model run.

### Depth-1 Batched Sub-Agents & Global KV-Cache Pool (`core/harness/pool.py`, 2026-11-29)

- **Batched sub-agents (`subagents(tasks, max_tokens=300)`):** Inside the sandboxed REPL, depth-1 fan-out calls share the single loaded model via `mlx_lm.generate.BatchGenerator`, with per-step `self._pace()` yielding to foreground pressure and `finally: gen.close(); mx.clear_cache()`. Batch parallelism `B` is capped by `StrategySpec.max_subagent_parallel` (`S0 FULL_BURST=4`, `S1 ECO_CRUISE=2`, `S2–S4=0`) and by the global KV pool.
- **Read-only external context (`CONTEXT_DIR`):** `SandboxedRepl(extra_read_only=[...])` adds kernel-enforced `(allow file-read* ...)` rules (no write/escape) so RLM scripts can stream arbitrary external files/dirs without loading them into the main KV cache.
- **Dynamic Global KV Pool (`GlobalKVPool` + `StreamingLLM.set_window_size()`):** Enforces a unified state cap across the main stream and concurrent sub-agents (`M_main + B * M_sub <= M_global`) using exact runtime layer geometry (`kv_bytes_per_token`, `fixed_state_bytes` for hybrid GDN models). Five selectable policies (`auto` default, `evict_main`, `cap_parallel`, `spill_main`, `unbounded`) were measured on `Qwen3.5-4B-MLX-4bit` in Benchmark G of [Feature value benchmarks](../experiments/feature-value-benchmarks.md): default **`auto`** uses `cap_parallel` (`0 ms`, `0` eviction) for small 1–2 task calls with headroom (falling back to `evict_main` in `6.4 ms` only at zero headroom) and automatically switches to **`spill_main`** (`185.3 ms` NVMe offload, `100%` zero-loss recall, `B=4` fastest burst) for multi-batch `subagents()` bursts (`>= 3` tasks) where spilling unlocks higher parallelism.

Picked by the agent, not by the user, and easy to change:

- Current user-requested defaults (2026-12-02): `think_interval_s=0`, `notify_interval_s=5`, `chatty=True`, `enforce_policy=False`. These supersede the original 60/300 s and interim 20/90 s defaults; no model run has validated the new live cadence.
- Thinking stays off, as in the chatbot.
- A sub-agent is a fresh stream of the same loaded weights with its own small KV cache, never a second copy of the model.
- The prompt is `core/prompts/agent.md`.

The long run (`experiments/agent/long.py`, built 2026-11-29 at the user's request for tasks in the 500K-token range):

- `experiments/agent/workday.py` generates one person's working day as screen observations, with no model: mail, chat, documentation, a script and a terminal, and a report being written. At full length it is about 1,400 observations and 365K tokens of observations (counted with the tokenizer), over seven simulated hours. The filler is Python's documentation and library source from this machine.
- Planted in it: the same error returning, two stops in the report, two searches that do not settle, three hunts for something seen hours earlier (a number from chat, a file version and a meeting room from mail), and a lunch break where nothing should be sent. The agent is restarted during lunch and asked seven questions.
- The day is not played in real time and nothing is put on the real screen. The simulated clock waits while the agent works, so the run shows what the model does when it can keep up, not whether it keeps up.
- It writes `report.md`: each moment with what was sent, every notification with what was on screen, the answers, and the folder at the end.
- Checked with unit tests, one run on the tiny random model, and one 60K pilot with the 4B: [Agent long run over a simulated day](../experiments/agent-long-run.md). The full day has not been run.

Not built:

- Plots. The user asked for diagnostics, plots and summaries in notifications. The sandbox has only the standard library, matplotlib is not a dependency, and the HUD shows text.
- macOS Notification Center. Notifications appear in the HUD.
- A cap on the in-memory token history, which grows for as long as the process runs.

How the cache works, and how it compares with the authors' code, is on the [StreamingLLM](../concepts/streaming-llm.md) page. The runs are in [StreamingLLM harness on Qwen3.5-4B](../experiments/streaming-harness-qwen35-4b.md).

## Open questions

- **The model falls into a routine and repeats it.** In the long-run pilot every background turn overwrote the journal, `now.md` was never written, notifications narrated the screen until the model stopped sending any, and it never searched its memory when the user was hunting for something or asked about the morning. About 45% of the 16K window was the agent's own earlier turns. Candidate changes, none built and none tested: drop each background turn from the stream once it ends, so the window holds observations and the model cannot copy its last thirty turns; put the instruction for the situation in the tick itself instead of only in the sink; have the harness, not the model, append to the journal; turn thinking on for background turns. (measured, [long run](../experiments/agent-long-run.md); the cause is a guess)
- The first three of those changes were built on 2026-11-29 (D26) and run once, with a different system prompt and KV cache from the first pilot: [the long run page](../experiments/agent-long-run.md). The model now keeps `now.md`, searches at a "remember" moment and keeps working past the first hour. New problems from that run, none addressed:
  - **A wrong fact sent as found.** It told the user the merge radius was 40 metres (it was 35), taking the number from the user's own guess on screen after its searches returned its own notes. Addressed by the quote check (D27); not yet seen working at a "remember" moment, because the run that had it was stopped before one.
  - **Repetition moved from the window to the notes.** The same notification was called 10 times in 70 minutes. Addressed by the repeat check (D27), which refused 10 of 25 calls in the next run. It compares words, so the same advice in new words still gets through.
  - **The closing line is not a journal line.** A third of them begin with a made-up `[ASK]` or `[OBS]` tag and a quarter speak to the user. Should the journal line be asked for in a turn of its own, or dropped in favour of `now.md` history?
  - **A background turn costs about twice as many tokens** (833 per observation, was 412). The full day would be about 1.16M tokens, not 480K. (estimate)
  - The model uses `python` to try to act on the user's files. The sandbox refuses. Should the prompt say what `python` is for?
- **Two versions of the system prompt exist.** The first pilot ran with a long prompt (a sink of 2,063 tokens with the tools). On 2026-11-29 at 17:38 another session replaced `core/prompts/agent.md`, `memory_layout.md` and the tool descriptions with short versions (a sink of 1,053 tokens). The next pilot runs with the short one (user, 2026-11-29). The two have not been compared.
- The notification rate limit is the only thing that held notifications back in that pilot. Should a notification that only describes the screen be refused by the harness?
- A search with the user's own words finds the log of the user asking before it finds the answer. Should `search` leave out the last few minutes of the log, or rank the agent's notes above the log?

- Under the policy the agent may get too little time to keep up. In the second live run, on battery, it was at a 20% duty cycle or stopped for the whole session, and one background turn of three tool calls took 126 s. Observations that arrive during a turn wait until it ends, so the model was a minute and a half behind the screen. Is that the intended cost of not interfering, or are the triggers too eager? (measured, [live runs](../experiments/agent-live-run.md))
- The compression-rate trigger (250 MB/s, system-wide) fired 7 times in 117 s in the first live run and 13 times in 180 s in the second, on a machine at 19 to 21 of 24 GiB used. TRIM_MEMORY stops the agent while it lasts. How much of that compression the agent's own 3.5 GB causes is the open question already on [Adaptive compute](adaptive-compute.md).
- Does the 4B notify at sensible moments? In two live runs it sent nothing in the background. In the first the turn that should have was spent on a missing file; in the second the model never had a turn after the user returned to the error.
- A turn that uses all six rounds ends without the model finishing. In the live run that left `now.md` 35 s behind the screen when the user asked what they were doing.
- The model wrote a note about something the user never did, from a path in an error message. The path is gone from tool results; nothing checks what the model writes to the folder against what was observed.
- The policy can order an unload a few seconds after a load, from the compression the load itself causes; see the [cold-resume probe](../experiments/cold-resume-probe.md). The loop obeys it. Whether that makes the agent load and unload in a cycle has not been observed either way.
- The policy compares the agent's token time with the fastest it has run since loading. A full 16K window may be slower than that for reasons other than contention.
- Saving the KV cache before an unload costs time and file cache at the moment memory is short. How long it takes at 16K tokens is not measured.
- Tokens that leave the streaming window are gone. What does the agent write to memory before that happens, and what triggers the write?
- Can a small quantized model call tools reliably enough? In the one live run the 4B's 17 calls all parsed and named a real tool. Which tool-call format do the other candidate models support?
- Does the agent get a tool for its own resource use, so that it can regulate itself?
- Does the agent get a tool to load a different model? The user wants the model to be able to do this eventually (2026-11-26). See [Inference runtime](inference-runtime.md).
- Should eviction cut at message boundaries? It cuts mid-message today, as the reference does.

## Related

- [StreamingLLM](../concepts/streaming-llm.md)
- [Memory and retrieval](memory-and-retrieval.md)
- [Activity sensing](activity-sensing.md)
- [User interaction](user-interaction.md)
- [Reading list](../sources/reading-list.md), for the always-on agent works

## Observation drain could starve the model tick (measured, fixed 2026-12-03)

`_feed_inbox()` drained the observation queue with `while self._inbox:` while the observer thread
appended to that same queue concurrently. One observation is ~2 600 characters (~650 tokens) and
measured prefill on this machine is ~700 tok/s, so a new observation can arrive at least as fast as
one is consumed. The drain then does not terminate on backlog, and because `work()` only reaches
its tick branch *after* `_feed_inbox()` returns, the model takes no turn for as long as the drain
continues. Coalescing cannot help: it runs once on entry, before the loop.

Measured in a `--full-blast --duration 380` run (M4 Pro, 24 GB, `Qwen3.5-4B-MLX-4bit`): after an
IDLE at t=74.8 s the next tick did not start until t=121.8 s — **47 s with no model turn** — and
that tick reported "The last 34 [OBS] messages are new". 34 x ~650 tokens is ~22 K tokens of
prefill, ~31 s at 704 tok/s, with screen capture and OCR making up the rest. This was the largest
single cadence gap in the run; the surrounding tick gaps were 6-9 s.

The drain is now bounded to the queue length observed at entry, so `work()` always reaches its tick
branch. Observations arriving mid-drain wait for the next call, where coalescing collapses them to
the newest window per header rather than replaying every intermediate frame. This loses no window:
coalescing already keeps the latest frame per window, and a frame superseded within a few hundred
milliseconds was never going to be reasoned about separately.

Note this interacts with notification cadence but is not a notification feature: any work the model
does on a schedule was subject to the same starvation.
