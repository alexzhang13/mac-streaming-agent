---
title: Fan silence with the 4B loaded on an already-loaded Mac
type: experiment
status: draft
updated: 2026-12-02
---

A 5-minute run of the full agent (`--with-llm`, HUD on) on an M4 Pro that was already under
memory pressure and on battery, to answer one question from the user: **does the agent spin
the fan?** (user, 2026-12-02)

It does not. The fan stayed at **0 RPM for all 148 samples**. The run also exposed a policy
oscillation that starves the agent's context, recorded below.

## Setup

| | |
|---|---|
| Machine | Apple M4 Pro, 24 GB, fanned |
| macOS | 26.5.2 (Darwin 25.5.0) |
| Power | **On battery** (so the policy caps at `S1 ECO_CRUISE`, never `S0`) |
| Model | `mlx-community/Qwen3.5-4B-MLX-4bit`, bf16 KV, ring cache, custom kernels on |
| Budget | 16384 tokens (sink measured at 1164) |
| Also running | Cursor, Notion, Safari/WebKit, Messages, iTerm, Claude Code |
| Starting state | 19.8–20.6 GB of 24 used; **13.0 of 14.3 GB swap already in use**; die 33–34 °C; fan 0 RPM |

```bash
HF_HUB_OFFLINE=1 uv run python -m core.agent --debug --with-llm --launch-hud \
  --duration 300 --think-interval 30 --notify-interval 60
```

Sampling: `hud_state.json` polled at 0.5 Hz for 295 s (148 samples). Polling the agent's own
HUD state rather than a second `SensorMonitor` avoids double-sampling the power counters.

## Results

| Signal | min | p50 | max |
|---|---|---|---|
| **Fan** | **0.0 %** | **0.0 %** | **0.0 %** |
| Die temp | 34.5 °C | 36.8 °C | **42.3 °C** |
| System power | 6.5 W | 11.4 W | 55.0 W |
| GPU power | 0.1 W | 0.5 W | 27.9 W |
| GPU active | 5.9 % | 20.6 % | 95.5 % |
| Compressor | 0 MB/s | 0 MB/s | 1492 MB/s |
| **Swap-out** | **0 MB/s** | **0 MB/s** | **0 MB/s** |
| Agent RSS | 3062 MB | 3319 MB | 3613 MB |

Strategy dwell: `S1 ECO_CRUISE` 82 samples (64 %), `S3 TRIM_MEMORY` 46 samples (36 %), with
**41 transitions**. `S0`, `S2` and `S4` never fired.

### What this says

1. **The fan never moved.** Peak die temp 42.3 °C is 26 °C below the `hot_c = 78 °C` threshold
   the policy uses for a fanned Mac, and 18 °C below `warm_c = 68 °C` — the thermal pressure
   term stayed at 0.0 for the whole run. The no-interference constraint held on the acoustic
   axis without the thermal policy ever having to act.
2. **No swapping**, despite 13 GB of swap already committed before the run. The agent's
   3.0–3.6 GB came out of the ~3.5 GB of headroom without pushing anything out.
3. **The limiting pressure was memory, not heat.** Every `S3` entry was compressor-driven
   (`compress=265…1492 MB/s` crossing the 250 MB/s threshold), not thermal or GPU.
4. The DVFS-aware GPU term fired correctly exactly once, `gpu=75% tok=1.58x` — both conditions
   required, as designed.

## Finding: the S1↔S3 oscillation starves the context

The compressor on this machine bounces across the 250 MB/s `S3` threshold every few seconds.
Each `S3` entry applies `shrink_kv_to=2048`, trimming the window to `len(sink) + 2048 = 3212`
tokens. With `quiet_ramp_s = 3 s` the agent climbs back to `S1` almost immediately, grows the
window by a few dozen tokens, and gets chopped again.

Measured: **context sat at exactly 3212 tokens in 45 of 148 samples**, max 4153, and
`trace.jsonl` recorded **14 `trimmed` events in 5 minutes** (`3300→3212`, `3375→3212`,
`3448→3212`, `3574→3212`, …). Of a 16384-token budget, the agent never used more than 25 %.

### Why the agent repeated a stale observation: an animated window title defeated dedup

The user-visible symptom: the agent kept notifying about a `git diff` filename error the user
had moved past, and said it was not on screen (user, 2026-12-02).

**This page recorded two wrong diagnoses before the data settled it. Both are kept here because
the reasoning that produced them is a trap worth remembering.**

- *Wrong #1 — eviction starved the fresh evidence.* Plausible given the 14 trims, but false:
  `work()` calls `_feed_inbox()` **before** `_background("tick_new", ...)`, so new observations
  are written into the window immediately ahead of the tick prompt. They were always in the
  most recent tokens.
- *Wrong #2 — `now.md` and the journal, re-injected verbatim each turn, outweighed them.* They
  are indeed re-injected (`_tick_prompt`, `core/agent/loop.py:535`), and that is a real
  asymmetry worth revisiting, but it was not what happened here.

**What actually happened.** The log settles it: `memory/log/2026-12-02/10.md` contains **35
mentions of `ARM.patch` across 23 observations**. The text was genuinely on screen, over and
over, in the iTerm scrollback:

```
(base) transformer git:(main) % git diff HEAD > transformerl altzhang-ARM.patch
zsh: no such file or directory: transformerlaltzhang-ARM.patch
```

The agent was reporting faithfully. The sensor was re-feeding it the same screen.

The cause is in `core/env/dedup.py`. Both dedup gates required **exact window-title equality**
before they would suppress a redundant observation — the text-similarity gate and, worse, the
`dhash_unchanged` gate, so even *pixel-identical* frames were emitted when the title moved.
Claude Code animates a spinner glyph (`U+25D0`/`U+25D1`) in the terminal title several times a
second. From `trace.jsonl`: 20 emitted observations, 6 distinct titles, but only **5 distinct
titles after stripping leading decoration** — 15 of the 20 were one window alternating between
`"◐ Agent policies and KV window resizing"` and `"◑ Agent policies and KV window resizing"`.

So dedup never fired on the busiest window in the run, and the same scrollback was ingested as
fresh evidence indefinitely. **Trimming the KV window could not help**: whatever the ring
evicted out the back, the sensor put straight back in the front on the next poll. This is why
the trimming and the staleness looked causally linked when they were only co-occurring.

**Fixed** (2026-12-02): `stable_title()` in `core/env/dedup.py` strips animated leading
decoration — spinners, activity dots, `(3)`-style unread badges — and both gates now compare
stable titles. Regression test in `tests/test_dedup_spinner.py` uses the verbatim titles from
this run; it fails on the old code (2 of 5 tests) and passes on the new. A 25-second live
re-run emitted 3 observations where the old build emitted nearly one per poll.

Not fixed, and still open: the `_tick_prompt` asymmetry from wrong-diagnosis #2 (notes quoted
verbatim at the freshest position, new observations referenced only by count). It did not cause
this failure, but it is a real weakness under genuine memory pressure.

Also unaddressed: the OCR misread `transformer |` as `transformerl`. `fast`-level Vision OCR on
a terminal is lossy, and the agent writes what it reads into durable notes without validation.

Candidate responses for the remaining items, none chosen:

- Quote the new observations into the tick prompt directly, so evidence and notes sit at equal
  recency.
- Hysteresis on the memory threshold (enter `S3` at 250 MB/s, leave at 150 MB/s) so a bouncing
  compressor does not re-trim.
- Make the trim idempotent per episode; or scale `shrink_kv_to` to headroom rather than a
  constant 2048.

See [open questions](../project/open-questions.md).

## Caveats

- One run, one machine, one starting memory state. The fan result is a lower bound on how quiet
  it can be — it says nothing about a plugged-in `S0 FULL_BURST` run, which is the case most
  likely to spin the fan and has **not** been measured.
- On battery throughout, so `S0` was never reachable by construction.
- The oscillation count is specific to this machine's memory state; on a quiet Mac the
  compressor would not cross the threshold at all.

## Related

- [Adaptive compute](../design/adaptive-compute.md)
- [Agent harness](../design/agent-harness.md)
- [Agent live runs with the 4B](agent-live-run.md)
- [Comprehensive adaptive LLM study on M4 Pro](m4-pro-adaptive-llm-study.md)
