# DESIGN_LOG.md — MacJarvis Environment & Screen Observation Layer

**Date:** 2026-11-29  
**Component:** `core/env/` + `core/env/native/MacObserver/`  
**Target Platform:** Consumer Apple Silicon MacBook (developed and measured on Apple M4 Pro, 24 GB Unified Memory, macOS 26.5.2)

---

## 1. Role in MacJarvis

MacJarvis is an always-on, fully local background assistant combining:
- **StreamingLLM** for bounded-memory, infinite-context reasoning over recent user activity;
- **RLM (Recursive Language Model)** via a sandboxed Python REPL with sub-agent tool calls and a local RAG index over the agent's **true history \(\mathcal{H}\)**;
- **Adaptive Compute Control** that dynamically sets compute/memory budgets from live host profiling;
- **Menu bar UX** (top-right icon to open/minimize, chronological work summary, proactive notifications when the user appears stuck, recommending web searches without ever making outbound network calls).

This design log covers the **Environment Layer** (`core/env/`): treating the user's macOS desktop as an RL-style environment that continuously observes visual and textual state across applications, normalizes everything into **compact, privacy-scrubbed text**, emits token-budgeted deltas to StreamingLLM, and indexes the durable true history \(\mathcal{H}\) in a local SQLite + FTS5 database ready for RAG and RLM retrieval.

### Design Principles

1. **Zero interference first.** Polling, pixel capture, OCR, and indexing must stay lightweight in both CPU and unified memory (~4 MB idle, ~125–142 MB peak in `balanced` mode, instantly reclaimable back to ~4 MB on memory pressure).
2. **100% local, zero cloud APIs.** Screen capture uses Apple `ScreenCaptureKit`; OCR uses Apple's on-device `Vision` framework (Neural Engine / GPU); storage and BM25 retrieval use local SQLite WAL + FTS5. No images or text leave the machine.
3. **Graceful macOS permission (TCC) degradation.** Never crash or trigger surprise modal dialogs when Accessibility (`AXIsProcessTrusted`) or Apple Events Automation aren't granted. Automatically use the richest permitted tier: `AX Tree -> App Scraper (proc tree / git / lsof / optional AppleScript) -> dHash-Gated Local Vision OCR -> Window Metadata`.
4. **Simple to extend, universal by default.** Any macOS application works immediately via `GenericFallbackScraper`, while common apps (Browsers, IDEs, Terminals, Notes/PDFs, Communication, Finder) get lightweight plugin scrapers for cleaner metadata and stripped UI chrome.
5. **Measure before picking defaults.** Every resolution, OCR level, and deduplication default is backed by real measurements on this M4 Pro (Section 7), including a non-obvious finding that downscaling breaks Apple Vision `.fast` recall.

---

## 2. End-to-End Architecture & Dataflow

![MacJarvis Environment Pipeline Flowchart](docs/diagrams/env_pipeline_flowchart.png)

*(Vector source: `docs/diagrams/env_pipeline_flowchart.svg`, generator: `docs/diagrams/make_flowchart.py`.)*

The pipeline splits cleanly across **two runtimes** communicating via newline-delimited JSON over `stdin`/`stdout`:

| Layer | Language / Runtime | Responsibilities | Typical Cost (Measured) |
| --- | --- | --- | --- |
| **Native Sensing Daemon** (`core/env/native/MacObserver`) | Compiled Swift 6 (`swift build -c release`), zero external deps | `NSWorkspace`, `CGWindowListCopyWindowInfo`, `CGEventSource` idle time, `AXUIElement` bounded BFS, `ScreenCaptureKit` single-window capture, 64-bit `dHash`, Apple `Vision` (`VNRecognizeTextRequest`), `task_vm_info` self-RSS | **0.8–1.3 ms** metadata poll (4.4 MB RSS); **~68 ms** dHash skip; **~128–132 ms** native Retina `.fast` OCR (~128 MB RSS) |
| **Environment Orchestrator** (`core/env/`) | Python 3.15 (`uv`), stdlib only (`sqlite3`, `subprocess`, `re`, `json`) | Pre-capture privacy gate, plugin scraper registry, secret/PII redaction, 2-stage dedup + delta extraction, StreamingLLM formatter, SQLite WAL + FTS5 + session store, RLM REPL tools | **< 1 ms** per tick (`scrape_ms ~0.2–0.6 ms`, FTS5 query **0.07–0.55 ms**) |

### Why Swift Daemon + Python Orchestrator?

- **Zero Python binary bloat:** Installing `pyobjc-framework-Vision`, `pyobjc-framework-ScreenCaptureKit`, `Pillow`, or `tesseract` into `.venv` adds large wheel chains and fragile bindings on Python 3.15. Apple's first-party Swift frameworks (`ScreenCaptureKit`, `Vision`, `ApplicationServices`, `AppKit`) ship with macOS and compile to a single native arm64 binary.
- **Persistent `--daemon` eliminates cold start:** A one-shot Swift invocation (`--once`) pays ~40–58 ms for AppKit / WindowServer initialization. Keeping `MacObserver --daemon` resident drops warm metadata snapshots to **0.79–1.29 ms** at **~4 MB RSS**.
- **Explicit memory reclaim knob:** Apple Vision loads neural weights lazily into the calling process (~128 MB for `.fast`, up to ~255 MB if `.accurate` is also invoked). Because `MacObserver` is an isolated child process, calling `MacEnvironment.set_budget(CaptureBudget.preset("minimal"))` cleanly restarts the daemon in **74.7 ms**, reclaiming **251.5 MB** back to **3.8 MB RSS** immediately. Every command also runs inside an `autoreleasepool` so `CGImage` / IOSurface buffers do not leak over long sessions.

---

## 3. Component Deep Dive

### 3.1 Native Sensing (`core/env/native/MacObserver/Sources/MacObserver/`)

1. **`WindowInspector.swift` — Desktop & Idle Telemetry**
   - Enumerates all visible normal-layer (`kCGWindowLayer == 0`) on-screen windows via `CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)`, filtering tiny utility overlays (`width < 80 || height < 60`).
   - Resolves `bundle_id` from `NSWorkspace.shared.runningApplications`, marks `is_frontmost` and `z_index`, reads user input idle time via `CGEventSource.secondsSinceLastEventType(.combinedSessionState, ...)`, and reports its own physical memory footprint via `task_info(TASK_VM_INFO).phys_footprint`.

2. **`AXExtractor.swift` — Bounded Accessibility Tree Walker**
   - Checks `AXIsProcessTrusted()` first; if `false`, returns immediately (`available: false`, `<0.1 ms`) without blocking or prompting.
   - When trusted, sets a strict `50 ms` AX messaging timeout (`AXUIElementSetMessagingTimeout`) and runs a **depth- and node-bounded BFS** (`maxDepth = 12`, `maxNodes = 250`, `maxChars = 16,000`) over `AXStaticText`, `AXTextArea`, `AXTextField`, `AXHeading`, `AXLink`, `AXWebArea`, `AXCell`, `AXDocument`, extracting `kAXDocumentAttribute` / `AXURL` plus deduplicated visible text blocks. Bounding the traversal prevents Electron/DOM trees from stalling the background agent.

3. **`VisionOCR.swift` — Single-Window Capture, 64-bit dHash, and Local Apple Vision OCR**
   - **Targeted window capture:** Uses `SCShareableContent` + `SCContentFilter(desktopIndependentWindow:)` + `SCScreenshotManager.captureImage(...)` (macOS 14+ non-deprecated API) with `showsCursor = false`. Captures **only** the target window—even if partially occluded—without capturing other apps or the menu bar.
   - **64-bit Perceptual Difference Hash (`dHash`):** Renders the captured `CGImage` into a 9×8 8-bit grayscale `CGContext` (72 bytes) and sets bit `(row * 8 + col)` iff `pixel[col] > pixel[col + 1]`. Computes Hamming distance `(prev ^ curr).nonzeroBitCount` in **~2.6 ms** (downscaled) to **~14 ms** (full Retina). If `hamming <= dhash_threshold` (default `4` bits out of 64), returns `skipped_unchanged: true` and **skips OCR completely (0 ms OCR)**.
   - **Apple Vision Local OCR (`VNRecognizeTextRequest`):** Runs natively on the Apple Neural Engine / GPU. Supports `"fast"` (`usesLanguageCorrection = false`) and `"accurate"` (`usesLanguageCorrection = true`).
   - **Spatial reading-order reconstruction:** Vision returns normalized bounding boxes in bottom-left coordinates (`y = 0` at bottom) in arbitrary order. `reconstructReadingOrder()` flips to top-down coordinates, clusters boxes into visual horizontal rows (merging when vertical centers fall within `max(0.006, 0.55 * min(h1, h2))`), sorts rows top-to-bottom and tokens left-to-right, and inserts `"  |  "` column separators when horizontal gaps exceed `3.5%` of window width (preserving sidebars, tables, and IDE panes).

---

### 3.2 Privacy Gate & Local Secret Redaction (`core/env/privacy.py`)

Privacy enforcement happens at **two strict boundaries**:

1. **Pre-Capture Gate (`PrivacyPolicy.check_window`) — BEFORE AX, screenshots, or OCR:**
   - **Default bundle denylist:** `1Password`, `Bitwarden`, `LastPass`, `KeePassXC`, `Dashlane`, `Apple Passwords`, `Keychain Access`, `loginwindow`, `SecurityAgent`.
   - **Default title regex denylist:** `Private Browsing`, `Incognito`, `InPrivate`, `1Password`, `Keychain`, `Lock Screen`.
   - **User-configurable `metadata_only_bundle_ids`:** Users can exclude personal messaging/email apps (e.g., Slack, Messages, Outlook) so zero pixels are captured and only a `[REDACTED_WINDOW]` stub is recorded (`capture_ms = 0.0`, `ocr_ms = 0.0`).
2. **Post-Scrape Text Scrubber (`PrivacyPolicy.redact_text`) — BEFORE SQLite or StreamingLLM:**
   - Regex scrubbing for PEM private keys, OpenAI/Anthropic/Stripe keys (`sk-...`), GitHub PATs (`gh[pousr]_...`), AWS access keys (`AKIA...`), Slack tokens (`xox[baprs]-...`), JWTs (`eyJ...`), SSNs, and **Luhn-validated** credit card numbers (Luhn check prevents false positives on timestamps or long IDs). Matches are replaced with `[REDACTED:<TYPE>]`.

---

### 3.3 Tiered Application Scrapers (`core/env/scrapers/`)

Every window is dispatched through `ScraperRegistry` (highest `priority` match wins):

| Priority | Scraper | Supported Apps | Structured Signals Extracted (Zero-Popup) | Text Source & Cleanup |
| --- | --- | --- | --- | --- |
| `50` | `BrowserScraper` (`browsers.py`) | Safari, Chrome, Arc, Brave, Firefox | Normalized `page_title`, `url` / `domain` (from AX URL, title, top-of-page OCR, or opt-in AppleScript + tab count) | Strips menu-bar chrome; prefers AX if rich else Vision OCR |
| `50` | `IDEScraper` (`ide.py`) | Cursor, VS Code, Xcode, PyCharm | Parses `● active_file — workspace` (including `unsaved` flag); locates local git repo under `~/Projects`, `~/Code`, etc., and reads `git_branch` + `git_dirty_files` (`250 ms` timeout) | Strips bare gutter line numbers & status-bar noise (`Ln X, Col Y`, `UTF-8`) |
| `50` | `TerminalScraper` (`terminal.py`) | iTerm2, Terminal, Ghostty, Warp, kitty | Walks `ps` child process tree from terminal PID to find deepest active command (e.g., `ssh`, `pytest`, `uv`) + `lsof -d cwd` for exact working directory—**zero Automation permissions needed** | Cleans terminal buffer lines from AX / Vision OCR |
| `45` | `NotesKnowledgeScraper` (`notes_knowledge.py`) | Notion, Apple Notes, Obsidian, Preview, TextEdit | Document/page title; parses `(Page X of Y)` for PDFs; runs `lsof` on Preview/TextEdit PID to resolve exact open file path on disk | Cleans OCR/AX text; strips page suffix from `context_key` for session grouping |
| `40` | `CommunicationScraper` (`communication.py`) | Slack, Messages, Outlook, Mail | Parses Slack titles (`* channel (Channel) - Workspace - N new items - Slack`) into `{channel, channel_kind, workspace, unread_count}` | Respects privacy gate; cleans visible thread text |
| `40` | `FinderScraper` (`finder.py`) | Finder | Active folder name (plus full POSIX path when `allow_applescript=True`) | Cleans visible file listing |
| `0` | `GenericFallbackScraper` (`generic.py`) | **Every other macOS app** | App name, bundle ID, window title, optional AX `document_url` | Works automatically out of the box via AX + dHash-gated Apple Vision OCR |

---

### 3.4 Adding Support for a New Application

Because `GenericFallbackScraper` covers every unknown app at `priority = 0`, you only need a custom scraper when you want richer structured fields or cleaner chrome stripping. Adding one takes ~30 lines:

1. Find the app's bundle ID:
   ```bash
   osascript -e 'id of app "Linear"'
   ```
2. Add `core/env/scrapers/linear.py`:
   ```python
   from core.env.scrapers.base import BaseScraper, ScrapeContext, ScrapeResult, clean_ocr_lines
   from core.env.scrapers.registry import register_scraper

   @register_scraper
   class LinearScraper(BaseScraper):
       name = "linear"
       priority = 50
       bundle_ids = ("com.linear",)
       app_names = ("Linear",)

       def scrape(self, ctx: ScrapeContext) -> ScrapeResult:
           win = ctx.window
           raw_text, text_src = ctx.best_raw_text
           # Parse issue key like "ENG-142 Fix KV cache eviction"
           issue_id = win.title.split(" ", 1)[0] if "-" in win.title else ""
           structured = {"app": win.app_name, "issue_id": issue_id, "title": win.title}
           cleaned = clean_ocr_lines(raw_text, max_chars=ctx.budget.max_text_chars)
           return ScrapeResult(
               scraper_name=self.name,
               context_key=f"Linear::{(issue_id or win.title)[:80]}",
               extraction_method=f"window_title+{text_src}",
               text=cleaned,
               structured=structured,
           )
   ```
3. Import the module inside `core/env/scrapers/__init__.py` so `@register_scraper` runs at import time.
4. Add a unit test in `tests/test_env.py` verifying structured fields and fallback behavior with `ocr_data=None`.

Full scraper conventions and safety rules are also documented in `core/env/scrapers/README.md`.

---

### 3.5 Two-Stage Deduplication, Delta Extraction & Session Coalescing (`dedup.py`, `formatter.py`)

Raw desktop polling every 2–3 seconds would flood StreamingLLM's fixed KV cache (8K tokens) in under 2 minutes with identical screen dumps. `core/env` applies **two-stage compression**:

1. **Stage 1 (Visual, in Swift):** Per-window 64-bit dHash comparison (`hamming <= dhash_threshold`). If unchanged and the user didn't switch apps, OCR is skipped completely (`0 ms` OCR) and no observation is emitted to StreamingLLM. If the user *returned* to an unchanged window from another app, a 1-line lightweight focus marker (`[Returned to unchanged window: <title>]`) is emitted with `0 ms` OCR.
2. **Stage 2 (Textual, in Python):** Normalized line-set Jaccard similarity against the window's prior text. If similarity \(\ge \theta_{\text{text}}\) (default `0.90`) on the same title, the tick is deduplicated. Otherwise, `extract_delta_lines()` emits **only newly appearing lines** relative to the previous snapshot of that window.
3. **Dwell-Time Session Coalescing (`ObservationStore`):** Even when a tick is deduplicated, `ObservationStore.record()` extends `sessions.end_ts` and `sessions.duration_s` for the active `context_key` (merging across gaps \(\le 45\text{ s}\)). Thus the database stays tiny while chronological timelines accurately record how long the user spent on each task.

---

### 3.6 Formatted True History DB \(\mathcal{H}\) for RAG & RLM (`store.py`)

Stored locally at `~/.macjarvis/history.db` in SQLite **WAL mode** (`PRAGMA journal_mode = WAL`):

- **`observations`**: Full structured + text log (`ts`, `iso_time`, `app_name`, `bundle_id`, `window_title`, `scraper`, `extraction_method`, `context_key`, `structured_json`, `text`, `delta_text`, `dhash`, `ocr_confidence`, `idle_seconds`, `est_tokens`, timings, `redacted_secrets`, `session_id`).
- **`observations_fts`**: `FTS5` virtual table (`tokenize='porter unicode61'`) kept automatically synchronized via `AFTER INSERT` / `AFTER DELETE` triggers. Supports sub-millisecond **BM25-ranked** full-text search with highlighted snippets (`snippet(...)`).
- **`sessions`**: Coalesced contiguous work intervals `(start_ts, end_ts, duration_s, app_name, context_key, window_title, obs_count, summary_snippet)` for chronological summaries.
- **`observation_embeddings`**: Vector-embedding table `(obs_id, model_name, dim, vector_blob, created_at)` pre-provisioned so local dense embeddings (e.g., MLX `bge-small` / `nomic-embed`) can be added for hybrid BM25 + dense RAG without schema migration.
- **RLM Sandboxed Python REPL Interface (`MacEnvironment.rlm_tools()`):** Exposes a clean dict of read-only functions directly injectable into an RLM REPL namespace:
  - `search_history(query, app=None, since_minutes=None, limit=10)`
  - `get_recent(minutes=30.0, limit=15, app=None)`
  - `get_timeline(since_minutes=None, limit=30)`
  - `get_observation(obs_id)`
  - `get_app_summary()`
  - `db_stats()`

---

## 4. Adaptive Compute Controller Contract (`CaptureBudget`)

The Adaptive Compute Controller tunes sensing cost via `MacEnvironment.set_budget(CaptureBudget)` using four calibrated presets (updated directly from our empirical Pareto measurements in Section 5):

| Preset | Poll Interval | Vision OCR Mode | Max Width | dHash Threshold | Measured Latency (Changed / Unchanged) | Observer RSS | When Controller Selects It |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `rich` | `2.0 s` | `accurate` | `1280 px` | `3` | ~704 ms / ~68 ms | ~234 MB | User idle or explicit "more powerful" mode, abundant RAM headroom |
| `balanced` (default) | `3.0 s` | `fast` | `0` (native Retina) | `4` | ~132 ms / ~68 ms | ~128 MB | Normal foreground work; 5.3× faster than `accurate` with 91–96% recall on IDEs/Notes/Chat |
| `low_power` | `6.0 s` | `fast` | `0` (native Retina) | `6` | ~132 ms / ~68 ms | ~128 MB | Moderate CPU/battery load; halves capture cadence & trims text to 1,200 chars |
| `minimal` | `10.0 s` | `off` | `0` | — | **~1.3 ms** (metadata + AX/proc only) | **~3.8–4.1 MB** | High memory pressure / compressor activity; restarts daemon to reclaim ~251 MB immediately |

---

## 5. Empirical Benchmarks, Artifacts & Plots

All measurements below were collected live on **2026-11-29** on this **Apple M4 Pro (24 GB Unified Memory, macOS 26.5.2, Python 3.15.2)** with Screen Recording granted and Accessibility not granted (`AXIsProcessTrusted = false`), running:

```bash
uv run python experiments/env/benchmark.py
uv run python experiments/env/plot.py
```

Raw machine-readable results live in `experiments/env/results/benchmark_results.json`, `live_trace.csv`, `demo_history.db`, and `demo_history.jsonl`.

### 5.1 Extraction Latency & Memory Footprint by Tier

![Extraction Latency and Memory Footprint by Sensing Tier](experiments/env/results/latency_breakdown.png)

Key measured findings (Cursor window, `1719×867 pt` / `3438×1734 px` Retina, median of 5–20 warm daemon trials):
- **Metadata snapshot (`--daemon`):** **1.29 ms** median (`0.79 ms` on unloaded run, p95 `0.96 ms`), **4.39 MB RSS**.
- **dHash skip (unchanged window):** **67.8 ms** total (`56.5 ms` ScreenCaptureKit + `2.6 ms` dHash + `0 ms` OCR).
- **Vision `.fast` @ native Retina:** **132.2 ms** total (**~59–67 ms** OCR), **4,221 chars**, **128 MB RSS**.
- **Vision `.accurate` @ 1280px:** **703.7 ms** total (**643 ms** OCR), **4,190 chars**, mean confidence **0.954**, **234 MB RSS**.
- **Adaptive RSS reclaim (`set_budget("minimal")`):** Recycling the daemon took **74.7 ms** and dropped footprint from **255.3 MB → 3.8 MB** (**−251.5 MB reclaimed**).

### 5.2 Key Discovery: OCR Resolution vs Speed & Word Recall Pareto Curve

![Local Apple Vision OCR Speed vs Word Recall Tradeoff](experiments/env/results/ocr_pareto.png)

Testing a 2×4 grid (`fast` vs `accurate` × `720px`, `960px`, `1280px`, `full Retina`) across **4 real open apps** (`Cursor`, `Notion`, `Safari`, `ChatGPT`) against `accurate @ full Retina` as reference uncovered a **critical non-obvious behavior of Apple Vision**:

- **Downscaling breaks Vision `.fast`:** At `720px` and `960px`, `.fast` averaged only **2%** and **7%** word recall across the 4 apps (dropping to 0% on Cursor's dense dark-mode UI!). Even at `1280px`, `.fast` averaged only **44%** recall and produced garbled words (`MacJaTris`, `bxkgruund`).
- **Native Retina `.fast` is the latency/recall sweet spot:** Running `.fast` at full native Retina (`max_width = 0`) jumped recall to **90.8% (Cursor), 94.7% (Notion), and 95.7% (ChatGPT)** in just **114–143 ms**—over **5× faster** than `.accurate`!
- **Exception on small web typography (Safari):** On the Safari article (`Sandboxing on macOS`), `.fast @ full` dropped recall compared to `.accurate @ 960–1280px` (which hit **94.7–96.7%** recall at **388–458 ms**). Accordingly, our `balanced` preset uses `fast @ full Retina` for low-latency continuous capture, while `rich` uses `accurate @ 1280px` (**96% mean recall** across all 4 apps, 0.95–0.98 confidence).

### 5.3 Live 28-Tick Trace: dHash Gating, Token Savings & Memory Reclaim

![Live 28-Tick Trace Efficiency](experiments/env/results/live_trace_efficiency.png)

Across a 28-tick workload spanning 3 real apps (`Notion`, `Cursor`, `Safari`), a focus return to an unchanged window, and an adaptive drop to `minimal` mode at tick 25:
- **OCR invocations reduced by 89.3%** (only **3** OCR runs across 28 ticks; **21** ticks skipped via dHash).
- **StreamingLLM tokens reduced by 90.3%** (**14,156** naive tokens → **1,367** emitted tokens).
- **Memory stayed flat and bounded:** peaked at **141.9 MB**, automatically settled to ~55 MB during consecutive dHash skips, and dropped to **4.1 MB** immediately upon `set_budget("minimal")`.

### 5.4 Live Multi-App Scrape & Sub-Millisecond RAG / RLM Demo

Real formatted observations captured from live desktop windows into `experiments/env/results/demo_history.db`:

- **Notion (`NotesKnowledgeScraper`, `fast @ Retina`, 66 ms OCR):** Extracted page title `local inference mac shenanigans. {MacJarvis}` and clean body text (`The goal of this project is to develop...`).
- **Cursor (`IDEScraper`, `fast @ Retina`, 59 ms OCR):** Parsed `workspace=Cursor Agents` and active editor/chat context (`634 est_tokens`).
- **iTerm2 (`TerminalScraper`, `ps` + `lsof` + `fast @ Retina`, 33 ms OCR):** Automatically extracted `cwd=/Users/alzhang/Projects/alexzhang13.github.io`, `command=cloudflared access ssh ...`, and tmux session text—with zero Automation prompts.
- **ChatGPT (`GenericFallbackScraper`, `fast @ Retina`, 36 ms OCR):** Zero custom code; cleanly extracted table rows (`Controlling DRAM bandwidth consumption | Very high`, `Dynamically throttling GPU execution | Very high`).
- **Slack (`PrivacyPolicy` metadata-only gate):** Blocked before pixel capture (`capture_ms=0.0`, `ocr_ms=0.0`, title replaced with `[REDACTED_WINDOW]`).

**FTS5 BM25 RAG retrieval latency (`rlm_tools()["search_history"]`):**

| Query | Query Latency | Matches | Top Hit |
| --- | --- | --- | --- |
| `MacJarvis` | `0.551 ms` | 5 | `Notion` — `local inference mac shenanigans. {MacJarvis}` |
| `StreamingLLM` | `0.239 ms` | 5 | `ChatGPT` — `Adaptive Background Resource Management` |
| `Safari` | `0.074 ms` | 2 | `Safari` — `Sandboxing on macOS // Mark Rowe` |
| `sandboxing` | `0.121 ms` | 4 | `Safari` — `Sandboxing on macOS // Mark Rowe` |
| `inference` | `0.142 ms` | 5 | `Notion` — `local inference mac shenanigans. {MacJarvis}` |
| `Cursor` | `0.106 ms` | 2 | `Cursor` — `Cursor Agents` |

---

## 6. Known Limitations & Next Steps

1. **Safari `.fast` full-Retina sensitivity:** On sparse/small serif web pages, Apple Vision `.fast` at full 3000px width under-detected body paragraphs (`89 chars` vs `1,874 chars` for `.accurate @ 1280px`). A simple adaptive rule—if `.fast` returns `< 250 chars` on a large window (`width > 1000`), fall back to `.accurate @ 960px` or AX text once—will eliminate this edge case cleanly.
2. **Accessibility (`AX`) opt-in:** Currently `AXIsProcessTrusted = false` in this shell. Once the user grants Accessibility to the menu bar app bundle, AX will provide exact DOM/editor text at `< 15 ms` and `~4 MB RSS` without even waking Vision OCR on text-heavy apps.
3. **Hybrid dense + BM25 RAG:** `observation_embeddings` is ready in SQLite; next step (Roadmap Step 7) is plugging in a small local MLX embedding model (or running embedding jobs only when idle) and connecting `MacEnvironment.stream()` + `rlm_tools()` to `StreamingLLM`.
4. **Event-driven wakeups:** Today `MacEnvironment.stream()` polls on a timer. Adding `NSWorkspace.didActivateApplicationNotification` inside `MacObserver` will let us observe immediate app switches while polling much less frequently when the user stays in one window.
