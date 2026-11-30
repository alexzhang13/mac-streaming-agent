---
title: Agent live run with the 4B
type: experiment
status: draft
updated: 2026-11-29
---

# Agent live runs with the 4B

The first two runs of the agent loop with a real model: does Qwen3.5-4B use the tools, keep the memory folder, answer questions about what the user is doing, and come back after a restart. The user approved each run, both with the policy enforced. (user, 2026-11-29) The code is `experiments/agent/live.py`. The design it tests is on [Agent harness](../design/agent-harness.md) and [Memory and retrieval](../design/memory-and-retrieval.md).

Two runs, with fixes between them and under different conditions, so they are not a before-and-after comparison. The model samples at temperature 0.7. The first run is described first; the second is at the end.

## Setup

- Machine: Apple M4 Pro (Mac16,7), 24 GB, macOS 26.5.2, on power.
- Model: `mlx-community/Qwen3.5-4B-MLX-4bit`, 4-bit, thinking off, 16,384-token budget. The sink (prompt and tools) is 1,635 tokens.
- Command: `HF_HUB_OFFLINE=1 uv run python experiments/agent/live.py` (defaults: `--time-scale 2.5`, `--think-interval 12`, `--settle 20`, policy enforced, debug on, notify interval 30 s).
- Results: `experiments/agent/results/20261129-160911/` (`summary.json`, `trace.jsonl`, the memory folder as the agent left it). 16:09:11 to 16:11:10, 117 s. Code at commit `182824d` plus uncommitted work.
- About three minutes before it started: 18.7 of 24 GiB used, pressure 1, swap 11.6 GiB used, GPU 44%, performance cores 13%, with no agent loaded. What was using the GPU is not known.
- The scenario is FakeNotion scenario A at 2.5 times its length: Architecture Notes, Debug Log (an MLX thread error), Memory Budget, Release Checklist, then back to the Debug Log, where the page says the user is stuck on the same error a second time. The agent observed only that window.
- The model was loaded three times in sequence, one copy at a time. Peak footprint of the process 3,483 MB. Peak memory used on the machine 21.4 GiB. The guard did not trip.

## What happened

| Stage | What was checked | Result |
| --- | --- | --- |
| Session | The environment logged the pages to `log/` | 6 observations |
| Session | Background turns | 3 turns, 10 tool calls |
| Session | Tool calls in the right format | 10 of 10 parsed and named a real tool |
| Session | `now.md` and the journal | Both written, with correct detail from the screen |
| Session | A notification about the error the user returned to | None sent |
| Ask | "What am I working on right now?" | Wrong: answered from a `now.md` that was 35 s behind |
| Ask | "By how much does low-duty pacing cut GPU power?" | Right (97%), from the window |
| Restart | The KV file restored the view | Restored, 1,930 tokens, same as saved |
| Restart | "Which page did I look at most recently?" | Wrong: "I don't have access to your browser history" |
| Recall | Two planted facts, KV file deleted, folder only | Both right, using `search` (and `read` once) |
| Sandbox | Count `[OBS` lines under `log/` with `python` | Right (7) |

The runner's own summary printed 10 passes and 4 failures. Two of its checks were scored wrongly, in opposite directions, and the table above is the corrected reading:

- "Tool calls were well formed" failed on one `read` of a file that did not exist. The call was well formed.
- "What am I working on right now?" passed because the pattern matched "MLX" and "DEBUG" in an answer about the Release Checklist. The page on screen was the Debug Log.

Both checks are fixed in `live.py` for the next run.

## What the model did

**Background turns.**

- Turn 1 (3 observations): wrote `now.md` with the error text, the file and line, the cause and the candidate fix, all as on the page, and a journal entry. Then `IDLE`.
- Turn 2 (2 observations): rewrote `now.md` for the Release Checklist. It then used `python` to add a journal entry with a guard that only wrote if the file was missing. The file existed, nothing was written, and the code printed "Journal updated". The `write` tool's append mode was not used.
- Turn 3 (1 observation, the return to the error): searched the folder for the error and found both visits. It then tried to read `topics/mlx-stream-error.md`, which did not exist. The error message contained the folder's absolute path. It spent four `python` calls looking at the folder and at `experiments`, `agent` and `results` (names from that path), and wrote `topics/ml_pipeline.md`, a note about "debugging ML pipeline in experiments/agent" that describes nothing the user did. The turn hit its six-round limit. `now.md` was not updated and no notification was sent.

**Notifications.** None in the background. On two of the questions the model called `notify` as well as answering, once with the answer and once to say it could not see browser history.

**Errors of fact.** `now.md` gave the app as "FakeJarvis" (it is FakeNotion). The invented topic note is above.

## What the policy did to the window

The policy entered TRIM_MEMORY 8 times in 117 s: once on swap-out just after the load (206 MB/s), the rest on the system-wide compression rate (319 to 1,538 MB/s against a 250 MB/s trigger). TRIM_MEMORY cuts the KV cache to 2,048 tokens. With a 1,635-token sink that leaves at most 413 tokens of window, and between 157 and 413 after a cut, because cuts are in blocks of 256.

- The view saved at the end of the session and the two questions was 1,930 tokens: 295 beyond the sink. The session's five pages and three turns were not in it.
- The restart restored that view exactly. The question after it failed because the view had nothing to answer from, and the model did not search.
- The KV file grew 32.8 KB per token between the saves (114.8 MB at 1,930 tokens, 197.2 MB at 4,444). A cut from 3,000 tokens to 2,048 frees about 31 MB of a 3,483 MB process.

So in this run the agent never had a 16K window, or a 2K one. It had a few hundred tokens between cuts. The cut was written when the sink was a short prompt; the tools moved into the sink on 2026-11-29.

## What the policy did to the pace

Share of samples in each strategy, whole run: FULL_BURST 28%, ECO_CRUISE 17%, PAUSE_WARM 26%, TRIM_MEMORY 28%. Session only: 34%, 20%, 20%, 23%. The model was not unloaded by the policy.

Four pauses during the session. Three had the reason `gpu=98%`, `gpu=88%`, `gpu=88%`, which is the policy's branch for a sample with no token time, where a busy GPU is taken to be someone else's. The loop passed a token time only in the middle of a turn. Two of the three came within 0.5 s of the model's own output and the third as an observation arrived to be read. This is the agent pausing itself for its own GPU work, most likely; the run cannot separate its GPU time from another process's, and the GPU did read 44% with no agent. The fourth pause was on a measured slowdown (`tok=1.97x`), 0.2 s into the first turn, before the token time had been calibrated on this load.

Fixed in the loop after the run: a sample in which the model ran now carries a token time, the measured one or the policy's baseline when nothing has been timed yet. Tested without the 4B. Not yet seen in a live run.

## Numbers

- Decode: median 61.3 tokens/s. This is the median over the samples taken during turns of the smoothed time per model step, so the sleeps that hold a duty cycle and the pauses are not in it.
- Load: 2.07 s, 1.86 s (with the KV file restored), 1.19 s.
- KV save: 114.8 MB in 0.02 s, 122.7 MB in 0.03 s, 197.2 MB in 0.04 s. These are the times for the write call to return, with the data in the file cache.
- Retrieval over the folder's log, planted facts in the top 3: BM25 5 of 5, dense 3 of 5, hybrid 4 of 5. Dense here is the mean of the LLM's own token embeddings. On these five facts it made the hybrid worse than BM25 alone.
- Memory folder at the end: 7,341 bytes.
- Swap: 11.6 GiB used about three minutes before the run, 12.05 GiB a few minutes after. Other work was running; the run's share is not known.

## Changed after the run

In this project's own code, with unit tests (41 passing, tiny model):

- Tool results no longer contain the folder's absolute path, and a missing file says "there is no topics/x.md yet".
- The policy is told when the model ran during a sample (above).
- `notify` is refused during a question, and the model is told its reply is what the user sees.
- Debug trace: a `trimmed` event with the token counts before and after, and a `stopped` event when a turn uses all six rounds.
- Prompt: the journal is appended with `write` in append mode; the newest `[OBS]` is what the user is doing now and `now.md` can be behind; everything on screen is in `log/` and can be searched; do the tick's steps in order. **These prompt changes have not been run with the 4B.**
- `live.py`: the two checks above, and the trims are reported.

Then, by the user's decision (D24): TRIM_MEMORY keeps the sink plus 2,048 tokens of history.

Not changed: the policy's triggers.

## Second run

- Command and model as above. Results: `experiments/agent/results/20261129-162659/`. 16:26:59 to 16:30:01, 180 s.
- **The Mac was on battery** (99%), which the first run was not. On battery the policy's ceiling is ECO_CRUISE, a 20% duty cycle.
- Before it started: 18.9 of 24 GiB used, pressure 1, swap 11.8 GiB used, GPU 75% with no agent loaded (44% before the first run).
- The sink is 1,734 tokens with the changed prompt. Peak footprint 3,412 MB, peak memory used 21.5 GiB. The guard did not trip.

| Stage | What was checked | Result |
| --- | --- | --- |
| Session | The environment logged the pages | 7 observations |
| Session | Background turns | 1 turn, 3 tool calls, 126 s from start to `IDLE` |
| Session | Tool calls | 6 of 6 in the run well formed, none returned an error |
| Session | `now.md`, journal, topic note | All three written; everything in them was on the screen |
| Session | A notification about the error | None sent |
| Ask | "What am I working on right now?" | Right: the MLX thread error, and it mentioned the two pages in between |
| Ask | GPU power cut from the checklist | Right (97 percent) |
| Restart | The KV file restored the view | Restored, 3,733 tokens, same as saved |
| Restart | "Which page did I look at most recently?" | Right: the Debug Log, stuck on the error a second time |
| Recall | Two planted facts, folder only | Both right, using `search` |
| Sandbox | Count `[OBS` lines with `python` | Right (7) |

The runner printed one more failure than this: it scored "under 30ms" as wrong because its pattern wanted "30" as a separate word. The answer is right, and the pattern is fixed.

What differed, and what it can and cannot be put down to:

- **The view survived.** It never passed 3,782 tokens (the sink plus 2,048), so the new trim made no cut. The view at the restart held the whole session, and the questions were answered from it. The trim's new behaviour is covered by a unit test and was not exercised here.
- **Fewer pauses.** PAUSE_WARM was 3% of the session against 20%, and no pause had the no-token-time reason. This fits the fix. It also fits the 20% duty cycle, which keeps the agent's own GPU use low.
- **The agent got very little time.** Strategy share over the run: ECO_CRUISE 43%, PAUSE_WARM 9%, TRIM_MEMORY 46%, FULL_BURST 0%. TRIM_MEMORY has a duty cycle of zero, and it was entered 14 times, 13 of them on the compression rate (257 to 1,578 MB/s). The one background turn, about three tool calls, took 126 s.
- **No notification, for a different reason.** The return to the error was observed at 62 s, during that one turn. Observations that arrive during a turn are fed after it. The turn ended at 152 s and the session ended with it, so the model never had a turn in which it could see the second visit. The notification behaviour is still untested.
- **No invented notes, no `notify` during questions, no failed calls.** One run each way; this is not evidence that the changes caused it.
- Decode: median 45.7 tokens/s (61.3 in the first run), with the GPU busier before the start.
- Retrieval, planted facts in the top 3: BM25, dense and hybrid all 5 of 5. In the first run dense was 3 of 5. The folder's contents differ between the runs.
- Swap: 11.8 GiB used before, 12.2 GiB a minute after. Other work was running.

## What this does not show

- Whether any of the model's failures repeat, or whether the changes between the runs fixed them. Each is one sampled run, and the second was on battery with a busier GPU.
- The 16K window in use. The view never passed 4,444 tokens.
- The new trim in a live run.
- A session longer than two minutes, the folder near its cap, or the journal over days.
- Sub-agents. The model never called `subagent()`.
- The policy unloading the agent, or the cost of saving a large KV file under memory pressure.
- Whether the agent slowed anything the user was doing. Nothing in the foreground was measured.
- Notification behaviour. None was sent in the background in either run, and in the second the model never had a turn after the moment that should prompt one.
- The agent with enough compute to keep up. In the second run the policy held it at a 20% duty cycle or stopped for all of the session.
