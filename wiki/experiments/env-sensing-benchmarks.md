---
title: Environment sensing benchmarks
type: experiment
status: draft
updated: 2026-12-02
---

# Environment sensing benchmarks

First measurements of the TinyJarvis screen sensing environment (`core/env/` + compiled Swift `MacObserver` release binary), covering per-tier latency, Apple Vision OCR speed-vs-recall Pareto frontier, live 28-tick deduplication efficiency, memory reclaim, and SQLite FTS5 RAG query speed.

## Machine and setup

- **Hardware:** Apple M4 Pro, 24.0 GB unified memory, arm64
- **OS & Runtime:** macOS 26.5.2, Swift 6.3.3 (`swift build -c release`), Python 3.15.2 under `uv`
- **Model loaded:** None (environment sensing layer only; zero LLM weights loaded)
- **Permissions during run:** `CGPreflightScreenCaptureAccess = true`, `AXIsProcessTrusted = false`
- **Running apps:** Cursor, Notion, Safari, ChatGPT, iTerm2, Slack (masked via `PrivacyPolicy.metadata_only_bundle_ids`), System Settings, Finder, iPhone Mirroring
- **Commands:**
  ```bash
  swift build -c release --package-path core/env/native/MacObserver
  uv run python experiments/env/benchmark.py
  uv run python experiments/env/plot.py
  ```
- **Artifacts:** `experiments/env/results/benchmark_results.json`, `live_trace.csv`, `demo_history.db`, `demo_history.jsonl`, `latency_breakdown.svg/.png`, `ocr_pareto.svg/.png`, `live_trace_efficiency.svg/.png`

## 1. Latency and footprint by sensing tier

Measured on the live `Cursor` window (`1719×867 pt` / `3438×1734 px` Retina), median of 5–20 warm `--daemon` trials:

| Tier | Median Total | Capture | dHash | Vision OCR | Chars | Mean Conf | Observer RSS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Metadata snapshot (`--daemon`) | **1.29 ms** (0.79 ms unloaded) | — | — | — | — | — | **4.39 MB** |
| dHash skip (unchanged window) | **67.76 ms** | 56.5 ms | 2.6 ms | **0 ms** | — | — | 126 MB |
| Vision `.fast` @ `960px` | 73.5 ms | 50.0 ms | 3.0 ms | 15.3 ms | 79 | 0.50 | 128 MB |
| Vision `.fast` @ `1280px` | 120.2 ms | 47.5 ms | 3.0 ms | 66.8 ms | 2,730 | 0.50 | 114 MB |
| Vision `.fast` @ native Retina | **132.2 ms** | 54.8 ms | 14.0 ms | **59.3 ms** | **4,221** | 0.50 | **128 MB** |
| Vision `.accurate` @ `960px` | 664.0 ms | 58.6 ms | 3.0 ms | 549.9 ms | 4,006 | 0.95 | 215 MB |
| Vision `.accurate` @ `1280px` | **703.7 ms** | 56.0 ms | 3.0 ms | 643.1 ms | **4,190** | **0.95** | 234 MB |
| Vision `.accurate` @ native Retina | 674.3 ms | 61.1 ms | 14.0 ms | 650.5 ms | 3,909 | 0.91 | 255 MB |

**Daemon reset memory reclaim:** Switching to `CaptureBudget.preset("minimal")` restarted `MacObserver` in **74.72 ms**, dropping RSS from **255.33 MB → 3.80 MB** (**−251.53 MB reclaimed**).

## 2. OCR resolution vs speed and word recall (4 live apps)

Word-level recall measured against `accurate @ full Retina` as reference across `Cursor`, `Notion`, `Safari`, and `ChatGPT`:

| Mode & Width | Mean Word Recall (4 apps) | Cursor | Notion | Safari | ChatGPT | Typical Total Latency |
| --- | --- | --- | --- | --- | --- | --- |
| `.fast` @ `720px` | 2% | 0.0% | 1.5% | 6.0% | 0.5% | 73–94 ms |
| `.fast` @ `960px` | 7% | 0.0% | 1.9% | 19.2% | 6.5% | 75–94 ms |
| `.fast` @ `1280px` | 44% | 14.0% | 34.0% | 71.5% | 55.9% | 95–130 ms |
| `.fast` @ native Retina | **73%** (**93.7%** excl. Safari) | **90.8%** | **94.7%** | 9.3% | **95.7%** | **114–143 ms** |
| `.accurate` @ `720px` | 70% | 55.0% | 79.0% | 83.4% | 67.2% | 313–602 ms |
| `.accurate` @ `960px` | 92% | 85.5% | 93.1% | 94.7% | 97.9% | 336–616 ms |
| `.accurate` @ `1280px` | **96%** | **94.7%** | **97.0%** | **96.7%** | **97.9%** | **386–842 ms** |
| `.accurate` @ native Retina | 100% (ref) | 100% | 100% | 100% | 100% | 417–704 ms |

**Takeaway:** Downscaling destroys Apple Vision `.fast` accuracy. `balanced` was calibrated to `fast @ native Retina` (`max_width = 0`), and `rich` to `accurate @ 1280px`.

## 3. Live 28-tick trace and FTS5 RAG retrieval

Over a 28-tick multi-app session (`Notion` → `Cursor` → `Safari` → unchanged focus return → `minimal` budget):
- **OCR invocations:** 3 of 28 ticks (**89.3% reduction**; 21 ticks skipped via dHash).
- **StreamingLLM tokens:** **14,156** naive tokens → **1,367** emitted tokens (**90.3% reduction**).
- **Observer RSS:** Peaked at **141.92 MB** in `balanced`, dropped to **4.11 MB** in `minimal`.
- **SQLite FTS5 BM25 queries (`rlm_tools()["search_history"]`):** All 6 test queries (`TinyJarvis`, `StreamingLLM`, `Safari`, `sandboxing`, `inference`, `Cursor`) returned relevant hits in **0.074–0.551 ms**.

## Polling bottleneck interpretation (source inspection, 2026-12-02)

The warm measurements above show that balanced capture plus fast OCR normally takes about 0.13 s on the measured Cursor window, rather than the current configured 1 s polling interval. Capture (~55 ms) and OCR (~59 ms) are comparable components. Accurate OCR is substantially slower (~0.7 s total). These are the original no-model measurements, not current loaded-agent timings; they do not establish a present runtime bottleneck.

Current `MacEnvironment.observe` tries Accessibility text first and normally skips OCR if it supplies at least 160 characters. dHash can skip OCR for unchanged windows, but still requires capture. The native-client call runs synchronously on the agent loop: ordinary replies have an 8 s timeout and OCR/capture calls a 10 s timeout (`core/env/observer.py`). Two failed captures trigger a 120 s capture backoff while title/AX observations continue (`core/env/environment.py`). Thus a failed capture path can stall updates or leave metadata-only information even when ordinary OCR is fast. Waiting for model boundaries and synchronous tools are separate downstream freshness costs. No new sensing/model run was performed.

## 4. Where the slow updates came from, and what the loop costs now (measured 2026-12-02)

The user reported that streamed information was arriving slowly. Two separate causes, one found
in the recorded trace and one in the live code path.

**Machine and setup:** Apple M4 Pro, 24.0 GB, macOS 26.5.2 (Darwin 25.5.0); no model loaded;
Safari, Slack, iTerm and Cursor open. Command: `uv run python experiments/env/latency_probe.py 45`.

### What the trace says the problem was

From `~/.tinyjarvis/trace.jsonl`, the run of 13:50–14:06 on 2026-12-02 (15.5 min, policy off, S0):

- Seven `sensing_failed` entries, each `MacObserver daemon did not answer 'ocr_window' within
  10s/25s; recycled it`. Because capture ran on the agent's only thread, every one of those cost
  the whole loop its deadline: the gaps between consecutive trace events cluster tightly at
  **27–34 s**, and the periodic screen updates in that window report "Last screen change 28s ago"
  rather than the configured 5 s target.
- After two such failures the breaker in `MacEnvironment` opens for **120 s**, during which every
  observation is title/AX only (`chars=0 via=window_title`), so the model had nothing to advise on
  even once it did get a turn.
- Earlier segments of the same trace add a second cause that is no longer in the default path:
  with the adaptive policy enforced, the strategy oscillated **S1 ↔ S3 74 times**, and across the
  whole 222-minute trace the model was unloaded for **10,013 s, 75% of the span**. See
  [Fan silence under load](fan-silence-under-load.md) for the same oscillation.
- When the model did get a turn and had text to work with, it was **not** the slow part: `tick` →
  first `notify` was **1.5–3.2 s**.

### What the loop costs now

Capture has since been moved off the agent thread into a single-owner worker
(`core/agent/capture.py`, `AsyncScreenCapture`), which polls completed results instead of waiting
for OCR. Measured on the path above:

| Step | Median | p90 | Max |
| --- | --- | --- | --- |
| `snapshot` (metadata) | **1.3 ms** | 56.5 ms | 56.5 ms |
| `ax_extract` (AX denied, returns immediately) | 0.0 ms | 0.2 ms | 0.2 ms |
| `ocr_window` fast @ 1280px (1,435 chars) | **121.1 ms** | 283.7 ms | 283.7 ms |
| `TinyJarvisAgent.tick()` | **44.3 ms** | 51.9 ms | **58.4 ms** |

- Observation cadence: **18 non-deduped observations in 45 s, gap median 1.01 s, max 4.04 s**,
  against a configured 1.0 s balanced poll. The capture worker reported
  `dropped=0 discarded=0 capture_failures=0`.
- Process start to first observation: **2.9 s** (1.3 s of it imports and env/agent construction).
- The decisive number is `tick` max **58.4 ms**: the loop no longer blocks on capture at all, so a
  slow or hung daemon costs a late frame instead of the whole agent. The 10 s/25 s stalls that
  produced the 27 s cadence cannot recur on this path.

TCC screen capture, which was denied at the end of the previous session, was granted again during
this one (`chars=1435`).

### End to end with the 4B loaded (measured 2026-12-02)

Agreed to by the user as a short guarded run. `uv run python experiments/env/guarded_live_run.py
180 6.0` starts the agent with `--with-llm --debug --duration 180` in a scratch state dir and
samples the agent's RSS, free swap and `memory_pressure` every second, killing the run if any
crosses a limit. Qwen3.5-4B-MLX-4bit, 4-bit, policy off (S0), chatty on, vision off, cold start
(no KV to restore). Safari (a browser game), Slack, iTerm and Cursor open.

| | median | min | max |
| --- | --- | --- | --- |
| **observation → notification (end to end)** | **6.69 s** | 4.74 s | 18.71 s |
| tick → first model output | 5.34 s | 2.58 s | 18.01 s |
| gap between observations that had text | 4.17 s | — | 38.14 s |

- 179 s run, 142 trace rows: 35 observations (21 with text, 14 `dhash_skip` on an unchanged
  screen), 25 ticks, 9 notifications, **`sensing_failed` = 0**. No observer timeout occurred.
- **Against the 27–34 s event gaps of the broken run, end-to-end is now 6.7 s median** — roughly a
  4–5× improvement — against a 5 s best-effort target it still misses.
- The long gaps are the screen, not the loop: the largest observation gap (36.5 s) is a run of
  `dhash_skip` on an unchanged browser game. Observation *gap* conflates "nothing changed" with
  "we were late", so the text-observation figure above is the one to read.
- **What now costs the most: 18 of 25 turns (72%) were cut short** with `stopped: new observations`,
  and only **9 of 25 (36%)** produced a notification or a journal line. The model needs ~5.3 s to
  its first output while the balanced poll is 1 s and background work yields after 2 s, so a turn is
  usually preempted before it finishes and is rolled back. The 1 s poll and the 2 s yield are
  working against each other; most of the remaining latency is turns being restarted, not any one
  slow step.
- **Memory behaved.** Peak agent RSS **0.79 GiB**, free swap flat at 1,051 MB for the whole run,
  system free 32–49%. The guard was not tripped. Two earlier attempts were stopped by it and are
  worth recording: guarding on `Pages free` killed a run during `import transformers` while the
  system reported 42% free (macOS drives that counter to near zero by design, so the guard now reads
  `memory_pressure`), and a warm start that restored a 217 MB KV drove free swap to 27 MB and was
  stopped correctly. Cold starts were safe; restoring a large KV on an already-swapping Mac was not.

### Supersedes

This replaces the source-inspection interpretation in the section above, which could only say that
a failed capture path "can stall updates". It did, and by how much is now measured.

The synchronous-control-loop interpretation above was superseded later on 2026-12-02 by the [asynchronous capture implementation](../design/activity-sensing.md): native waits/timeouts still delay the producer, but no longer directly block agent control/model ticks. This is a source-level architectural change, not a new OCR latency measurement.

### Verification run after the four fixes (2026-12-02)

Same command and machine, 178 s, cold start, after the empty-feed crash, the window-aware yield,
the chatty repeat check and the daemon watchdog went in.

| | before | after |
| --- | --- | --- |
| repeat notifications that got through | **5 of 8 (62%)** | **0 of 6** |
| turns cut short | 18 of 25 (72%) | 8 of 13 (62%) |
| turns producing a notification or journal line | 9 of 25 (36%) | 6 of 13 (46%) |
| gap between observations that had text | 4.17 s median | **1.48 s median** |
| observation → notification | 6.69 s median | 6.86 s median |
| agent crash on a stop at the last chunk | fatal | fixed |
| peak agent RSS | 0.79 GiB | 0.57 GiB |

- **The repeat check works in the wild**, not just in tests: the trace contains
  `Not sent: you already told the user this at 14:51 (Immediate Fix Required). Do not send it
  again.` No repeat reached the user.
- **End-to-end latency did not improve, and turn completion improved only modestly.** That is the
  honest reading and it is expected here: during this run the screen genuinely alternated between
  Safari and iTerm2, so the newest observation usually came from a *different* window and the 2 s
  yield fired correctly. The relaxation only applies while the user stays on one window. A run
  where they stay put is the case that should show the larger gain, and it has not been measured.
- Two `ocr_window` timeouts occurred (10 s) and cost the loop nothing: the capture worker absorbed
  them, ticks continued, and the agent exited `rc=0`.
- One caution for reading these traces: a `Traceback` in the log may be the agent *reading one off
  the screen* and writing notifications about it, which is what happened here. The agent itself did
  not crash; `grep` for `^Traceback (most recent call last)` rather than the bare word.

## 5. Model throughput: is the model itself slow? (measured 2026-12-02)

The user reported the agent as "unacceptably slow" and asked for actual TPS and prefill numbers
before any more tuning. These runs answer that. **The conclusion is that the model is not slow:
every millisecond of a turn is accounted for by tokens multiplied by a throughput that sits near
this chip's ceiling. The only lever is feeding and generating fewer tokens.**

- **Hardware:** Apple M4 Pro, 20-core GPU, 24.0 GB unified memory, macOS 26.5.2
- **Model:** `mlx-community/Qwen3.5-4B-MLX-4bit`, `RingSinkCache`, `specialized_metal=True`,
  `kv_mode=bf16`, sink 2188 tok, `budget=16384`, prompt-lookup speculation on
- **Commands:** `experiments/env/profile_model.py` (in-tree); four throwaway probes run from the
  session scratch directory for the chunk-size, context-length, `feed()` split and sink isolations
- **Caveat on comparing runs:** prefill throughput on this machine drifted **675 -> 450 tok/s**
  between two runs minutes apart, purely from background load. Cross-run comparisons here are
  worthless. Every table below was produced inside a single process.

### 5.1 The hardware ceiling

A dense 4B model costs ~`2 x 4e9 = 8` GFLOP per prefilled token. The M4 Pro's 20-core GPU is
~7.2 TFLOPS (128 ALUs x 2 FLOP x ~1.4 GHz x 20 cores), giving a prefill ceiling near **900 tok/s**.
Measured prefill is **704 tok/s, about 78% of that** — strong utilisation for 4-bit matmuls.
Decode is bandwidth-bound instead: ~2.2 GB of weights against ~273 GB/s caps it near 124 tok/s,
and novel replies measure 59-72 tok/s. (Ceiling figures are arithmetic from published chip specs,
not measured here; the throughputs are measured.)

### 5.2 Three hypotheses, all killed by measurement

| Hypothesis | Verdict | Evidence (one process each) |
| --- | --- | --- |
| `mx.eval` syncing every 256 tok throttles prefill | **Wrong** | Larger chunks are *slower*: 256 -> 704, 512 -> 694, 1024 -> 669, 2048 -> 634 tok/s |
| The ring/sink cache is expensive vs a plain KV cache | **Wrong** | 704 tok/s ring vs 721 tok/s plain — the ring costs **2%** |
| The 16K budget makes prefill crawl | **Mostly wrong** | 658 tok/s at 1.6K ctx -> 512 tok/s at 15.6K: a 22% taper, ~157 ms/turn |

Prefill of 360 tokens (a realistic turn) by context depth: 547 ms @ 1.6K, 580 ms @ 4.2K,
619 ms @ 7.8K, 659 ms @ 11.9K, 704 ms @ 15.6K.

### 5.3 Where a turn's time actually goes

Tokenisation is **0.2 ms** — not a factor. There is **no kernel-compilation cost**: feeding sizes
never seen before (201/207/213/219/225 tok) costs the same as revisiting them, and the first,
second and third `feed()` of a process run at **663 / 690 / 558 tok/s**.

A first `feed()` measured 3649 ms and looked like a warm-up cost. It is not. It carried the
2188-token sink plus a 295-token observation: 2483 tok / 3.649 s = **680 tok/s**, exactly the
steady rate. An isolating probe confirmed it (`feed("hi")` = 3309 ms for 2194 tok = 663 tok/s).
**A warm-up path would have moved this cost, not removed it.** The 3.3 s cold-start cost is the
sink being prefilled, and the KV file (`restore()`) is what avoids it — at the memory risk
recorded in [Agent harness](../design/agent-harness.md).

### 5.4 The one real win: stop re-sending the instruction block

The tick prompt re-fed **472 tokens of fixed instructions every turn**. Moving them into the sink
(`_turn_modes_block()` + `TURN_MODES` in `core/agent/loop.py`) cut the tick from **618 -> 156 tok**.
A/B inside one process, alternating, four times each:

| tick prompt | median feed time |
| --- | --- |
| old, 618 tok | **1716 ms** |
| new, 156 tok | **483 ms** |

**1233 ms saved per turn (72%).** A realistic turn went 2.37 s -> 1.23 s.

A first reading of this change across two separate runs showed 2.37 s -> 3.14 s and was briefly
recorded as a regression. It was not: that was the 675 -> 450 tok/s load drift in 5. above. The
within-process A/B is the number to trust.

### 5.5 What is not a lever

- **Reply length.** `max_tokens` 140 / 96 / 64 produced 79 / 79 / 63 tokens — the model stops on
  its own well short of the cap, so lowering the cap buys nothing.
- **Chunk size, the ring cache, tokenisation, kernel compilation.** All measured above at 2% or less.

### 5.6 Steady-state turn budget on this machine

Prefill ~600 ms (observation + tick, ~360 tok) plus decode 0.25-1.3 s depending on whether
prompt-lookup speculation hits, for **~0.85-1.9 s per turn**. That is the floor for this model on
this hardware. The slowness the user saw was therefore **not** in the model: it was the loop
brakes recorded in section 4 (the yield sites, the capture breaker, dedup thresholds and
non-terminal notify refusals).

One measurement artifact to avoid repeating: a probe that feeds the *same* observation repeatedly
reports decode at 250-284 tok/s, above the 124 tok/s bandwidth ceiling, because prompt-lookup
speculation hits nearly every token. Novel replies are 59-72 tok/s. Only quote the repeated-input
figure for copy-heavy replies.


## 6. Full-blast notification rate, measured end to end (2026-12-03)

Two guarded 180 s `--full-blast` runs with the 4B loaded, taken after the model profiling in
section 5 showed the model was not the bottleneck. Command:

```bash
uv run python experiments/env/guarded_live_run.py 180 6.0 --full-blast
```

The watchdog (agent RSS > 6 GiB, free swap < 150 MB, system free < 10%) never tripped in either
run; peak RSS was 0.83 and 0.68 GiB.

### 6.1 What the first run exposed

16 notifications in 180 s (one per 11.3 s), `observation -> notification` median 6.16 s, and
`tick -> first model output` median 3.10 s. That 3.10 s matches section 5's arithmetic (prefill of
the coalesced observations plus a whole generated reply), so the model was behaving exactly as
profiled. The waste was in **how many generations each notification cost**: 38 `says` and 28 tool
calls produced only 16 notifications. The trace shows the pattern:

```
says  'The user is browsing X (Twitter)...'   -> journal
says  '<tool_call> notify ...'                -> notify (SENT)
says  'You're at the X reply box...'          -> journal   <- restates what was just sent
says  '<tool_call> notify ...'                -> Not sent: screen has not changed
says  'IDLE'
```

The step after a sent notification exists only to produce a closing journal line, and in full
blast that line restates the notification the user has already read.

### 6.2 The change

In `--full-blast` only, a tick turn now ends as soon as a `notify` call returns `Sent.`, and the
notification body becomes the journal line instead of being regenerated (`_turn` in
`core/agent/loop.py`). This is safe because a tick turn is rolled back to its `mark` regardless, so
leaving the tool response unanswered changes nothing in the stream. The adaptive mode is untouched.

### 6.3 Result

| | before | after |
| --- | --- | --- |
| notifications in 180 s | 16 | **19** |
| generations (`says`) | 38 | **24** |
| **generations per notification** | **2.4** | **1.26** |
| tool calls | 28 | 20 |
| `observation -> notification` median | 6.16 s | **5.09 s** |
| `observation -> notification` max | 30.58 s | **12.57 s** |
| peak RSS | 0.83 GiB | 0.68 GiB |

**These two runs are not a controlled A/B.** The screen activity differed between them (155 vs 99
observations; the second had one `capture_failed: Window ... not found in SCShareableContent`, from
which it recovered). The generations-per-notification ratio is the number that isolates the change;
the end-to-end latencies are indicative only. `tick -> first model output` went 3.10 s -> 4.28 s but
has n=5 and n=3 respectively, which is too small to read.

### 6.4 What is now the bottleneck

99 observations across 24 ticks is ~4 observations fed per turn, each up to `max_text_chars=2500`
(~625 tok), so a turn can prefill ~2500 tokens of mostly near-duplicate page text before the model
writes anything. At the 600-700 tok/s measured in section 5 that is ~4 s, which is what
`tick -> first model output` (4.28 s) now reports. **The next lever is the volume of observation
text fed per turn, not the model.** Untested options: feed only `delta_text` for repeat views of a
context_key, cap total observation characters per turn, or coalesce same-window observations into
one before feeding. None of these has been measured, and each trades screen fidelity for latency.


## 7. Chasing a 6-10 s notification cadence on the real app (2026-12-03)

The user asked for one useful notification every 6-10 s, tested on the real application
(`./scripts/run-full-blast.sh`, the real `~/.tinyjarvis`, the real HUD) rather than a harness.
Measurement method: a poller reads the same `hud_state.json` at the same 0.5 s interval the Swift
HUD does, so the count is what a person could actually have seen, not what the tool returned.

**Delivery is not lossy.** A `notify` row in the trace and a notification on screen matched 1:1
(8 sent, 7 observed within the poll window, the 8th after it). Every shortfall below was the
agent not sending, never the HUD dropping.

### 7.1 The agent was never slow or quiet

It attempts to notify roughly **every 4 s** (46, 64, 76 and 43 attempts in ~200 s runs). Nearly
all attempts were refused at the tool boundary. Cadence work was therefore about unblocking
legitimate sends, not about speed. Section 5 had already shown the model runs at ~78% of this
chip's prefill ceiling.

### 7.2 Three false leads, each killed by the real app

| Suspected | Reality |
| --- | --- |
| The `quote` evidence gate is too strict | **No.** When OCR works it refuses nothing: run30 was 9 attempts, 9 sent, 0 refusals |
| Prompting the model to stop attaching bad quotes | **Does not work.** Refusals went 34 -> 49 -> 66 across three prompt attempts; it is a 4B |
| Notifications dropped between agent and HUD | **No.** 1:1, measured |

The refusals that looked like a strict gate were caused by **the screen being locked**. macOS
reports `loginwindow` as frontmost and ScreenCaptureKit cannot capture it, so every observation
came back title-only with zero text (`via=window_title+git`, never `vision_ocr:fast`). With no
captured text `_turn_focus` is `None`, and **no possible `evidence` value can pass**, so the run
produced 81 attempts and 0 notifications. Two measurement runs were invalidated this way before
it was spotted.

### 7.3 Changes made

- **Lock-screen skip** (`LOCK_SCREEN_BUNDLE`): background turns stop while `loginwindow` is
  frontmost. The locked run spent 47 ticks and 76 generations on a screen it could not read.
  Questions are still answered.
- **Narration guard** (`_NARRATES_THE_SCREEN`): refuses "You're in X", "the screen shows Y",
  "Tests passed". Verified against the five real narration samples from an earlier run.
- **Evidence accepts any recently captured window**, not only the rotating `_turn_focus`. The
  rotation exists to vary the prompt; the model quotes the window it is reasoning about, and
  the mismatch was refusing grounded quotes (17 of 31 attempts in one run).
- **Source attribution**: every live notification gets `— from <App: Window>` appended. Without
  it "equipment must be loaded by 18:30" is unreadable — the user cannot tell it came from the
  `Opening Night — Demo Platform` fixture rather than their own work (user, 2026-12-03).
- **Reworded-repeat check** (`SAME_FACTS`, `_facts`): a notification carrying no number, time or
  date the user has not already been told, on the same subject, is refused. One run sent
  "loaded by 18:30" three times and "SWSH ends Dec 18th" three times, each reworded enough to
  stay under the existing 0.6 word-overlap threshold.
- **`COALESCE_WINDOWS` 4 -> 2**: halves per-turn prefill (~2500 -> ~1250 tokens).

**Rejected:** letting the harness drop an unusable quote and send the advice anyway. It raised
delivery but let `"Use version 3."` go out backed by the agent's own notes rather than a `log/`
result — a fabricated remembered value. `tests/test_agent.py` caught it; the change was reverted
rather than the test relaxed.

### 7.4 Result, and what actually bounds the cadence

The 6-10 s target **is reached while new content is on screen**: six notifications between
t=68 s and t=115 s of one run, gaps of 17.6, 9.6, 8.0, 5.6 and 6.5 s — a 7.8 s average. Quality
moved with it, from "Tests passed: 6 in 0.02s" (narrating the operator's own terminal) to
"Megatron and TorchTitan optimize throughput (training), while vLLM and SGLang optimize latency".

Across a whole run the average is longer, because **the rate tracks screen novelty, not model
speed**:

| windows with captured text | notifications | mean gap |
| --- | --- | --- |
| 0 (screen locked) | 0 | — |
| 14 | 8 | 29.6 s |
| 9 | 8 | 28.5 s |
| 8 (mostly static) | 4 | 73.3 s |

On a static screen the repeat checks correctly suppress: in the last run 24 of 43 attempts were
refused as repeats because the model genuinely had nothing new. **A sustained 6-10 s cadence and
"never repeat yourself" cannot both hold on an unchanging screen.** Which to prefer is a product
decision and is not settled here.


## Related

- [Activity sensing](../design/activity-sensing.md)
- [Memory and retrieval](../design/memory-and-retrieval.md)
- [Adaptive compute](../design/adaptive-compute.md)
- `DESIGN_LOG.md`
