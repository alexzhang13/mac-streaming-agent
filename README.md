# TinyJarvis

An always-on, fully local background agent for Apple Silicon Macs. A small quantized LLM
watches what you are doing, keeps notes and memory, and occasionally sends a notification
with something useful. It runs on **spare compute**: it reads the Mac's load and backs its
own compute and memory off so it does not interfere with your work.

Nothing leaves the machine. No cloud APIs, no telemetry.

- Design notes, measurements and decisions: [`wiki/ENTRY.md`](wiki/ENTRY.md)
- Working agreements for this repo: [`AGENTS.md`](AGENTS.md)

---

## Requirements

| | |
|---|---|
| Hardware | Apple Silicon Mac (M-series). Developed and measured on an M4 Pro / 24 GB; the M5 NAX prefill path needs an M5 or later. |
| macOS | 15+ (developed on Darwin 25.5). |
| Python | 3.14+ (see `pyproject.toml`), managed by [`uv`](https://docs.astral.sh/uv/). |
| Swift | Only for the HUD and the native Metal runner. Xcode command line tools. |
| Disk | ~2.5 GB for the Qwen3.5-4B 4-bit weights. |
| RAM | The 4B at 4-bit sits around **3.0–3.6 GB** resident. Budget headroom on top of whatever you already have open. |

### Permissions

On first run macOS will prompt for two things, for whichever terminal you launch from:

- **Screen Recording** — required. Without it the screen observer returns window titles only, no text.
- **Accessibility** — optional, improves the AX scrapers' text extraction.

System Settings → Privacy & Security. You must restart the terminal after granting.

---

## Setup

```bash
git clone <this repo> && cd mac-streaming-agent
uv sync                    # creates .venv and installs mlx-lm + textual
uv run pytest              # optional: the test suite runs on a tiny random model, no download
```

Fetch the model once (~2.5 GB). After this you can run fully offline:

```bash
uv run hf download mlx-community/Qwen3.5-4B-MLX-4bit
```

Build the HUD (optional, one-time, ~30 s):

```bash
swift build -c release --package-path ui/TinyJarvisHUD
```

---

## Quick start

The launch scripts do everything — build the HUD if needed, fetch the model if needed, check you
have room, then launch with debug and the HUD on:

```bash
./scripts/run.sh               # default: S0, 1 s screen polling, ~5 s live updates
./scripts/run-adaptive.sh      # opt in to adaptive backoff
./scripts/run-full-blast.sh    # S0 pinned AND every brake on talking off (demo mode)
```

All pass extra flags straight through, so `./scripts/run-adaptive.sh --duration 300
--think-interval 20` works. Run the full-blast one next to the adaptive one and the HUD
shows the difference directly: `running: S0 FULL_BURST` against a `recommended:` that is
still tracking real pressure.

`run-full-blast.sh` does **not** get out of your way — no KV trim, no unload — so on a tight
machine it can push you into swap. It warns before starting if free memory is under 25%.
Set `TINYJARVIS_SKIP_MEM_CHECK=1` to silence that.

The rest of this section is the same thing by hand.

**1. Dry run — no model, ~200 MB.** Verifies permissions, sensors and policy routing. Start here.

```bash
uv run python -m core.agent --debug --duration 60
```

You should see `obs` lines naming your frontmost app and `strategy` lines like
`S0 FULL_BURST -> S3 TRIM_MEMORY reason='compress=349MB/s'`.

**2. With the model.**

```bash
HF_HUB_OFFLINE=1 uv run python -m core.agent --debug --with-llm \
  --duration 300 --think-interval 30 --notify-interval 60
```

`HF_HUB_OFFLINE=1` keeps it off the network entirely. The defaults process new observations
immediately and target live updates every five seconds; the example above explicitly slows them down.

**3. With the HUD.** Add `--launch-hud` (needs the Swift build above). A metrics panel docks
top-left and notifications appear top-right. Without the build, the same data is in
`~/.tinyjarvis/hud_state.json`:

```bash
while :; do jq -c '.strategy, .pressure' ~/.tinyjarvis/hud_state.json; sleep 1; done
```

**4. Ask it something** from a second terminal, while it runs:

```bash
uv run python -m core.agent --ask "what have I been working on?"
```

This drops a file in `~/.tinyjarvis/ask/`, which the loop picks up on its next tick. A pending
question sets the boost flag: it bypasses duty-cycle pacing and preempts the current background
turn, so you get an answer even while the policy has the agent throttled.

---

## CLI flags

`uv run python -m core.agent [flags]`

### Mode

| Flag | Default | What it does |
|---|---|---|
| `--debug` | off | stderr event log, `~/.tinyjarvis/trace.jsonl`, and the 5-metric HUD panel. |
| `--with-llm` | off | Opt-in: actually load the model. Without it the agent senses and routes strategies but never generates. |
| `--with-vision` | off | Load the Qwen3.5 vision tower and send screenshots to the model. Implies `--save-images`. Costs extra RAM. |
| `--no-screen` | off | Sensors and policy only, no screen capture or OCR. |
| `--ignore-policy` | on | **Disable adaptive throttling.** Pins `S0 FULL_BURST`: duty cycle 1.0, no KV trim, no model unload, `balanced` sensing. StreamingLLM runs exactly as normal. The policy is still evaluated and reported, so the HUD shows `code`/`reason` as the recommendation alongside `running: S0` and `enforced: false` — you see what it *would* have done. This is the default; use `--adaptive-policy` to enable backoff. |
| `--full-blast` | off | **Demo mode: `--ignore-policy` plus every brake on talking removed.** No notification cooldown, no repeat-window check, and a background turn is never cut short to pick up a new observation. Pins the `blast` capture profile (0.5 s polling, dhash threshold 1, 0.99 text dedup), so near-identical screens still count as changes. A turn also ends the moment a notification is sent, rather than generating a closing line that restates it. The only thing that keeps it quiet is the screen not having physically changed since it last spoke. Measured 2026-12-03: 19 notifications in 180 s. |
| `--duration N` | run forever | Exit after N seconds. |
| `--ask "..."` | — | Ask the already-running agent a question and print the answer. `--ask-timeout` defaults to 180 s. |

### Model and context

| Flag | Default | What it does |
|---|---|---|
| `--model` | `mlx-community/Qwen3.5-4B-MLX-4bit` | Any MLX repo. The custom Metal kernels only engage for Qwen3.5 head shapes (see below). |
| `--budget` | `16384` | Tokens in the sliding window. **Use 8192, 16384 or 32768** — other values silently fall back off the specialized Metal kernels. |
| `--vision-latest N` | `0` | Always attach the latest N screenshots to model turns. |
| `--vision-max-pixels` | `245760` | Pixel budget per image (~240 visual tokens). |
| `--image-max-width` | `768` | Width of saved JPEGs. |
| `--save-images` | off | Store compact JPEGs of non-deduped observations. |

### Pacing and interaction

| Flag | Default | What it does |
|---|---|---|
| `--interval` | `0.5` | Sensor/policy tick interval, seconds. This is also the pause granularity. |
| `--think-interval` | `0.0` | Seconds between background turn starts; 0 processes new observations immediately. |
| `--notify-interval` | `5.0` | Live screen update target; useful model commentary may arrive sooner. With `--quiet`, this is a minimum interval instead. |
| `--quiet` / `--no-chatty` | off | Selective helpful notifications without periodic captured-screen updates. |
| `--adaptive-policy` | off | Enable resource-driven pacing, pauses, trim and unload. |
| `--window-id N` | frontmost | Observe only this window. |
| `--notify "..."` | — | Emit a sample notification at startup, with optional `--search-hint`. |
| `--launch-hud` | off | Also launch the native HUD window. |

### Cadence

The default is live commentary with adaptive enforcement off. The policy still computes
recommendations for comparison in the HUD.

| Loop | Flag | Default | What happens |
|---|---|---|---|
| Control tick | `--interval` | 0.5 s | Sample sensors, capture when due, update HUD, check live notifications. |
| Screen observation | — | 1 s | Balanced sensing, with deduplication. Adaptive opt-in can use slower profiles. |
| Background turn | `--think-interval` | 0 s | Process new observations without an added cooldown; commentary uses short turns. |
| Live notification | `--notify-interval` | 5 s target | If generated commentary is late, show `Live screen · captured text` with the age of the last screen change. |

Waiting observations interrupt a background turn at a pacing boundary after two seconds;
the turn rolls back before ingestion. In live mode, a backlog is coalesced into its newest
full screen for model input; captured history remains in the local logs. This avoids making
the model work through old deltas before seeing the current screen.

Five seconds is a **best-effort target**, not a measured hard deadline: Prefill and synchronous tools can still block consumption; capture itself now runs on a worker. Periodic captured-text updates
are distinct from model-generated help and continue even if the screen is unchanged. They
pause while answering a direct question. Useful generated commentary can arrive sooner.
No live performance run was used to validate this cadence.

`--quiet` restores selective notifications and duplicate suppression. Memory claims still
require retrieved evidence. `--adaptive-policy` (or `run-adaptive.sh`) explicitly enables
resource backoff; that mode can pause model ingestion and reasoning under pressure.

### Asynchronous capture

Live capture runs on one background worker with an eight-observation completion queue.
The worker owns the native observer and its SQLite history connection; the agent drains
completed results without waiting for OCR. Model and retrieval operations stay on their
existing thread. Capture starts before model loading, so loading/generation does not stop
observation production.

Queue overflow favors recent changes; unchanged results cannot evict an unread meaningful
frame. Eligible captures remain in native SQLite history when persistence is enabled;
only consumed deliveries are added to the memory folder's RAG logs. Capture settings and
context resets reject old in-flight results. Shutdown cancels the native wait and performs
bounded worker cleanup. Replay/injected screens retain synchronous behavior.

Debug Metrics shows capture duration, in-flight age, observation age, queue depth, drops
and errors. Capture age is not model ingestion age. Capture stalls now affect acquisition
rather than blocking controls/model work; synchronous model/tool calls can still delay
consumption. No live latency or power improvement is claimed without measurement.

### Paths

| Flag | Default |
|---|---|
| `--memory` | `~/.tinyjarvis/memory` |
| `--memory-cap-mb` | `512` |
| `--state-dir` | `~/.tinyjarvis` (KV cache file, index, trace) |
| `--hud-state` | `~/.tinyjarvis/hud_state.json` |

---

## Custom Metal kernels and other runtime knobs

The fast paths are **on by default** and chosen automatically. There is currently one
environment-variable escape hatch; the rest are constructor arguments, not CLI flags.

### What is active when

| Path | Where | Gate | Measured |
|---|---|---|---|
| **Ring FlashAttention** (`ring_sdpa`, BF16/Q8/Q4) | `core/harness/ring_attention.py` | `use_custom_kernels=True` **and** budget ∈ {8K, 16K, 32K} **and** Qwen3.5 head shape (`n_kv_heads`, `head_dim`, bf16) — see `RingSinkCache.uses_specialized_metal`. Otherwise a generic fallback runs. | 0.000 ms eviction vs 13.97 ms MLX stall ([phase 3](wiki/experiments/metal-kernels-phase3.md)) |
| **Fused GDN / MLP** | `core/harness/fused_decode.py` | same | 1.71× / 1.19× ([phase 1–2](wiki/experiments/metal-kernels-phase1-2.md)) |
| **M5 NAX ring prefill** | `core/harness/ring_prefill.py` | `nax_available()` — Apple M5 / `applegpu_g17`+ only — **and** `TINYJARVIS_NAX_PREFILL != 0` | up to 9.7× per FA layer ([M5 kernels](wiki/experiments/m5-nax-kernels.md)) |
| **Speculative decoding** | `core/harness/speculative.py` | auto-on when the cache is a ring and the sampler distribution is known. Lossless for sampling. | up to 20.6× decode on copy-heavy replies |
| **Native Swift+Metal runner** | `core/runtime/native_metal/` | standalone, not used by `core.agent` | 251.7 MiB dirty, 104.8 ms cold load |

### Environment variables

| Variable | Default | Effect |
|---|---|---|
| `TINYJARVIS_NAX_PREFILL` | `1` | Set `0` to disable the M5 neural-accelerator prefill kernels. (`MACJARVIS_NAX_PREFILL` is accepted as a legacy alias.) |
| `HF_HUB_OFFLINE` | unset | Set `1` to guarantee no network access once the model is cached. |

### Knobs reachable only from code

These are `StreamingLLM` / `TinyJarvisAgent` constructor arguments with **no CLI flag yet**:

| Argument | Default | Notes |
|---|---|---|
| `kv_mode` | `"bf16"` | `"q8"` (1.94× less KV RAM) or `"q4"`. `TinyJarvisAgent` accepts it and forwards it; `__main__.py` has no `--kv-mode` flag. Falls back to bf16 if `head_dim % 64 != 0`. |
| `use_custom_kernels` | `True` | `False` forces the generic MLX path. `StreamingLLM` only — the agent never overrides it. |
| `use_ring` | `True` | `False` uses the legacy copy-and-RoPE `SinkCache`. Note this also disables speculative decoding. |
| `speculative` | auto | `True`/`False` to force. |
| `with_repl` | `True` | `TinyJarvisAgent` only — the sandboxed Python tool. |

> If you want any of these as CLI flags, they are a few lines in `core/agent/__main__.py`.

---

## What it writes to disk

```
~/.tinyjarvis/
  hud_state.json        live metrics + strategy, rewritten every tick
  trace.jsonl           every event, --debug only
  kv.safetensors        saved KV cache; the next run resumes from it
  memory.index.db       FTS5 index over the memory folder
  ask/                  question/answer drop box for --ask
  memory/               the agent's memory folder (512 MB cap)
    log/                append-only observation log
    now.md, user.md     working notes the model maintains
    screenshots/        --save-images only
```

To reset the agent's mind without touching the code: `rm -rf ~/.tinyjarvis`. To clear just a
stale working note the model keeps citing: `rm ~/.tinyjarvis/memory/now.md`.

---

## Other entry points

```bash
uv run python -m tui.chat            # chat TUI against the StreamingLLM harness
uv run python -m core.env            # screen-sensing CLI, no agent
swift build -c release --package-path core/runtime/native_metal   # standalone Metal runner
uv run pytest                        # tiny random model, no download, no GPU pressure
```

---

## Troubleshooting

**The agent sits at `S3 TRIM_MEMORY` and never thinks.** Your Mac is under memory pressure.
`S3` fires when the compressor crosses 250 MB/s, and it trims the KV window back to
`sink + 2048` tokens each time, so the agent cannot accumulate context. Close memory-heavy
apps, or run with `--full-blast` to watch it work uninterrupted.

**It keeps repeating something old from my terminal scrollback.** Most likely the same screen
is being re-ingested. Dedup compares window titles, and apps that animate their title — a
progress spinner, an unread badge — used to defeat it entirely, so a static screen was emitted
as a fresh observation on every poll. Fixed in `core/env/dedup.py` (`stable_title`); if you see
it again, check `~/.tinyjarvis/memory/log/` for how many observations carry the repeated text,
and whether the window's title is changing between them. Delete `memory/now.md` to clear a note
the model already wrote from it.

**OCR text looks garbled.** `balanced` and `low_power` capture profiles use Apple Vision's
`fast` OCR level; `minimal` turns OCR off entirely. The profile follows the strategy, so a
loaded machine gets worse text.

**It never reaches `S0 FULL_BURST`.** On battery or on a fanless Mac the policy caps at
`S1 ECO_CRUISE` unless boosted. Plug in.

**The HUD does not appear.** Check that `ui/TinyJarvisHUD/.build/release/TinyJarvisHUD` exists;
the CLI prints a hint if it does not. `ui/MacJarvisHUD/` is an orphaned build directory from an
old rename and can be deleted.
