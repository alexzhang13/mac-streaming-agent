---
title: Agent harness
type: design
status: draft
updated: 2026-11-29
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

- **Tick**, every 0.5 s: sample the sensors, let the policy pick a strategy, observe the screen when due, write the HUD file. The environment appends each new observation to the folder's `log/`, with or without a model.
- **Work**, after each tick, when a model is loaded and the strategy lets it run: feed the waiting observations into the stream, then answer a waiting question, or take a background turn if there is something new and `think_interval_s` has passed.
- **A stop.** When the screen has not changed for `stall_s` (180 s), the model gets one background turn that says so, once for each unchanged stretch. This is how it can notice that the user has stopped writing. (built 2026-11-29 after the user asked for notifications when they stop or are stuck)
- **The clock.** Stamps and the think, notify and stall intervals read `agent.clock`, which is the wall clock unless a simulated day passes its own.
- **The stream** has three kinds of user turn: `[OBS time] App — window` for an observation, fed without asking for a reply; `[TICK time]` for a background turn; `[ASK time]` for a question from the user.
- **A turn** is the model writing, its tool calls running, and the results going back in as `<tool_response>` turns, for at most six rounds of 500 tokens.
- **A background turn is taken back out of the stream when it ends** (D26, built 2026-11-29). The stream is marked before the turn and rolled back after it (`StreamingLLM.mark` and `rollback`): the attention caches drop the turn's entries and the recurrent layers get back the state they had. A unit test checks that the next reply is token for token what it would be had the turn never happened. The window therefore holds observations, questions and answers, and none of the model's own background work. Tokens evicted to make room during the turn stay evicted. A turn cut short by a question or an unload is also taken back, and is taken again later.
- **The tick message carries the notes and the steps** (D26). Since the model no longer sees its earlier turns, each tick opens with `now.md`, the last three journal lines, the names of the topic notes and the last three notifications sent, then lists what to do. There are two sets of steps: `core/prompts/tick_new.md` for new observations and `core/prompts/tick_stalled.md` for a screen that has stopped changing.
- **The journal is written by the harness** (D26). The first line of the model's closing words on a tick, unless it is `IDLE`, is appended to the day's journal as `- HH:MM line`. A `write` to a journal file by the model is always an append.
- **Two checks on `notify`** (D27, built 2026-11-29, `core/agent/loop.py`). A notification sharing 60% of its words (four letters and longer) with one sent today is refused, and the model is told when it sent it. A notification worded as a find ("Are you looking for", "It was in", "found", "this morning" and similar), or carrying a `quote`, is sent only if the quote is at least 12 characters, is in the first 600 characters of a passage under `log/` that `search` returned on this turn, and was not on the screen in the last 10 minutes. The user is shown the body, then `Seen in <window> at HH:MM: "<quote>"`. The agent's own notes are not accepted as a source, because in one run it had written its wrong answer into a topic note. Limits: the wording test is a list of phrases and can be dodged or tripped; a fact whose log has been trimmed away can no longer be quoted; the thresholds are placeholders.
- **Trim.** When the policy says TRIM_MEMORY, the window is cut to the sink plus 2,048 tokens of the newest history (D24), and can grow back to the budget once the strategy is ECO_CRUISE or better.
- **Pacing.** After every model step the loop ticks again, sleeps to hold the strategy's duty cycle, and waits while the strategy says pause. An unload ordered by the policy, or a question from the user, stops a background turn between tokens. A stopped turn is closed properly, so the stream stays well formed. A question is not throttled; only an unload stops it.
- **Persistence.** The KV cache is written to `kv.safetensors` on shutdown, before every unload, and every five minutes after a turn. On load it is restored if the model and the sink are the same. If only the prompt or the tools changed, the saved window is fed again behind the new sink. The file is outside the memory folder.
- **Debug mode** prints every step and appends it to `trace.jsonl`: observations, strategy changes, each thing the model writes, each tool call with its result, notifications, loads and saves. The HUD's context line shows what the agent is doing.

Tools, in the format Qwen3.5's chat template teaches when given tools (`<tool_call><function=name><parameter=key>` with plain text values, so code needs no escaping). They are part of the sink, which is 1,734 tokens with the prompt (measured in the second live run, 2026-11-29; 1,635 before the prompt changes of that day).

| Tool | What it does |
| --- | --- |
| `search` | Hybrid BM25 and dense search over the memory folder (`chronological=True` preserves oldest→newest ordering for tracking evolving facts). |
| `timeline` | Recent chronological log entries (`limit=30`) for temporal/timeline queries. |
| `read` | A file in the folder, or a directory listing. |
| `write` | Replace or append one of the agent's own files. |
| `python` | A macOS Seatbelt-sandboxed Python session (`sandbox-exec`) whose working directory is the memory folder (plus optional read-only `CONTEXT_DIR` mount), exposing `search()`, `timeline()`, `subagent()`, and batched `subagents()`. |
| `notify` | A notification card in the HUD. At most one per `notify_interval_s`, and none while answering a question; a refused call tells the model why. |

### Depth-1 Batched Sub-Agents & Global KV-Cache Pool (`core/harness/pool.py`, 2026-11-29)

- **Batched sub-agents (`subagents(tasks, max_tokens=300)`):** Inside the sandboxed REPL, depth-1 fan-out calls share the single loaded model via `mlx_lm.generate.BatchGenerator`, with per-step `self._pace()` yielding to foreground pressure and `finally: gen.close(); mx.clear_cache()`. Batch parallelism `B` is capped by `StrategySpec.max_subagent_parallel` (`S0 FULL_BURST=4`, `S1 ECO_CRUISE=2`, `S2–S4=0`) and by the global KV pool.
- **Read-only external context (`CONTEXT_DIR`):** `SandboxedRepl(extra_read_only=[...])` adds kernel-enforced `(allow file-read* ...)` rules (no write/escape) so RLM scripts can stream arbitrary external files/dirs without loading them into the main KV cache.
- **Dynamic Global KV Pool (`GlobalKVPool` + `StreamingLLM.set_window_size()`):** Enforces a unified state cap across the main stream and concurrent sub-agents (`M_main + B * M_sub <= M_global`) using exact runtime layer geometry (`kv_bytes_per_token`, `fixed_state_bytes` for hybrid GDN models). Five selectable policies (`auto` default, `evict_main`, `cap_parallel`, `spill_main`, `unbounded`) were measured on `Qwen3.5-4B-MLX-4bit` in Benchmark G of [Feature value benchmarks](../experiments/feature-value-benchmarks.md): default **`auto`** uses `cap_parallel` (`0 ms`, `0` eviction) for small 1–2 task calls with headroom (falling back to `evict_main` in `6.4 ms` only at zero headroom) and automatically switches to **`spill_main`** (`185.3 ms` NVMe offload, `100%` zero-loss recall, `B=4` fastest burst) for multi-batch `subagents()` bursts (`>= 3` tasks) where spilling unlocks higher parallelism.

Picked by the agent, not by the user, and easy to change:

- `think_interval_s` is 60 s and `notify_interval_s` is 300 s. Neither is tuned.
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
