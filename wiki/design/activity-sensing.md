---
title: Activity sensing
type: design
status: draft
updated: 2026-12-03
---

# Activity sensing

This area is responsible for treating the user's macOS desktop as an environment: observing applications through structured text and local image OCR, redacting sensitive content, deduplicating repetitive frames, and emitting compact text into StreamingLLM and the local true-history database \(\mathcal{H}\).

## What we know

### Notification audit and refinements (2026-12-03)

Automatic collection now spends at most one capture slot every 10 seconds sampling another eligible on-screen window at rich/balanced/blast budgets. Each target goes through the privacy gate; no activation or tab switching is performed. Background captures skip app-focused AX and front-window AppleScript to avoid attributing the wrong window. Captures are source-role labeled. The [notification audit](../experiments/notification-quality.md) observed seven background apps in one guarded run. Inactive browser-tab contents remain unavailable; broad acquisition did not make the notifications useful.

- TinyJarvis tracks applications through both images (with cheap local OCR) and app-specific text scrapers (Browser, Notion, IDE, etc.), saving everything in a formatted text database for RAG and RLM retrieval. (user, 2026-11-29)
- The [proposal](../sources/tinyml-project-proposal.md) names monitoring user workflows, continuous note-taking, and activity monitoring as target uses.
- On this M4 Pro (macOS 26.5.2), `CGPreflightScreenCaptureAccess()` is `true` while `AXIsProcessTrusted()` is `false` in the terminal shell. Sensing therefore must degrade gracefully across macOS TCC permissions without blocking on unexpected permission dialogs. ([Environment sensing benchmarks](../experiments/env-sensing-benchmarks.md))

### What is built

A two-layer sensing pipeline documented in detail in `DESIGN_LOG.md` (with architecture flowchart `docs/diagrams/env_pipeline_flowchart.svg`):

1. **Native Swift daemon (`core/env/native/MacObserver/`, release binary):**
   - Runs as a persistent `--daemon` over stdin/stdout JSON-lines inside per-request `autoreleasepool` blocks.
   - Reads frontmost app, z-ordered on-screen windows (`CGWindowListCopyWindowInfo`), input idle time (`CGEventSource`), and self-RSS (`task_vm_info`) in **0.79–1.29 ms** at **~4.3 MB** RSS.
   - Bounded Accessibility tree walker (`AXExtractor`, max 250 nodes / 50 ms) used automatically whenever `AXIsProcessTrusted()` is true.
   - Targeted single-window capture via `ScreenCaptureKit` (`SCScreenshotManager.captureImage`), 64-bit grayscale perceptual difference hash (`dHash`), and local Apple `Vision` (`VNRecognizeTextRequest` `.fast` / `.accurate`) with reading-order row reconstruction.
   - Restarting the daemon on `set_budget("minimal")` reclaims Apple Vision buffers (**255.3 MB → 3.8 MB** in **74.7 ms**).
2. **Python environment library (`core/env/`):**
   - **Pre-capture privacy gate & local secret scrubber (`privacy.py`):** Blocks password managers, Keychain, Private/Incognito windows, and user-excluded apps before any screenshot or OCR; scrubs API keys, JWTs, PEMs, SSNs, and Luhn-checked credit cards locally.
   - **Extensible scraper plugin registry (`scrapers/`):** Six built-in Tier-1 scrapers (`browser`, `ide` + local `git`, `terminal` via zero-popup `ps`/`lsof`, `notes_knowledge` + Preview `lsof`, `communication`, `finder`) plus `generic_fallback` (priority 0) that handles any macOS app automatically. Adding a new app is a ~30-line `@register_scraper` subclass (`core/env/scrapers/README.md`).
   - **Two-stage deduplication & delta extraction (`dedup.py`):** Per-window dHash gating + line-set Jaccard similarity + newly-added-lines delta emission. In a 28-tick live trace, this reduced OCR runs by **89.3%** and StreamingLLM tokens by **90.3%**. ([Environment sensing benchmarks](../experiments/env-sensing-benchmarks.md))
   - **Adaptive compute budgets (`CaptureBudget`):** Four presets (`rich`, `balanced`, `low_power`, `minimal`) calibrated from the measured OCR Pareto curve.
   - **Formatted DB & RLM interface (`store.py`, `formatter.py`, `environment.py`):** Persists observations and coalesced work sessions to SQLite WAL + FTS5 (`observations`, `observations_fts`, `sessions`, `observation_embeddings`) and exposes read-only `rlm_tools()`.

### Asynchronous capture pipeline (implemented 2026-12-02)

At the user's request, default live `AgentEnvironment` sensing now uses `core/agent/capture.py::AsyncScreenCapture`: one background producer owns the `MacEnvironment`, native observer client and observation-history SQLite connection. It is constructed, used and closed on that worker. Capture starts before model loading in `run()` and continues on its own configured cadence while generation, tools or the consumer are busy. Model, memory-index and memory-folder operations remain on the existing consumer thread. No second model, new dependency or raw pixel queue is introduced. (implementation/source inspection)

- The completion queue holds at most 8 observations (configurable in `AgentEnvironment`). On meaningful overflow, oldest deliveries are dropped in favor of the latest. Unchanged/deduplicated metadata updates coalesce and cannot evict an unread meaningful frame. Completed observations carry their original capture timestamps and independent full text where available, rather than deltas dependent on dropped frames.
- Sensor/control ticks drain completed batches without waiting for capture, including ticks that are not themselves due to request a synchronous observation. The worker owns native SQLite history persistence using the existing privacy/dedup rules. Folder logs and the model see drained deliveries; on overflow, the native history database retains eligible captures when persistence is enabled, but dropped deliveries are not separately appended to the folder's RAG logs. This is a known retrieval-coverage limitation under sustained consumer stalls.
- Budget/target-window changes and context resets increment a generation, clear pending deliveries and reject results from old in-flight work. Repeated forced-refresh polls do not keep invalidating a still-running refresh. Context reset also clears the in-memory screen timeline and requests fresh full text.
- Settings are applied by the worker between requests. Already-running capture is not instantly preempted on a budget change. A slow capture delays acquisition, not the model/control thread. Existing native deadlines and capture-failure backoff still apply.
- Shutdown cancels the native request without acquiring its held request lock, prevents a new daemon from surviving a cancellation/startup race, and joins the worker for at most 2 s. A timed-out join is reported in status; arbitrary blocked Python/filesystem work cannot be forcibly killed safely. SQLite cleanup runs on its owner thread. Each daemon reader now has its own response queue, preventing a retiring reader's EOF from poisoning a replacement process.
- Debug Metrics shows in-flight/last pipeline duration, capture age, queue depth, overflow count and errors. Capture age is explicitly distinct from model ingestion age. Errors clear when sensing recovers.
- Injected replay screens remain synchronous to preserve deterministic benchmarks. `async_capture=False` is available for standalone/synchronous callers; async injection uses a factory rather than moving an existing SQLite-backed screen between threads.

Validation uses fake blocking screens/native processes and small local SQLite files: queue bounds, continued production without consumption, unchanged-frame preservation, settings/reset races, cancellation, response isolation, error recovery and consumer-thread logging. No real OCR/model run or runtime performance measurement was performed. See [User interaction](user-interaction.md) for the HUD readout.

### Key empirical finding (Apple Vision OCR scaling)

Measured across 4 live apps (`Cursor`, `Notion`, `Safari`, `ChatGPT`) in [Environment sensing benchmarks](../experiments/env-sensing-benchmarks.md):
- Downscaling to `720px`–`960px` breaks Apple Vision `.fast` recall (mean **2–7%** word recall, 0% on dark-mode Cursor).
- Native Retina `.fast` (`max_width = 0`) hits **90.8–95.7%** recall on Cursor, Notion, and ChatGPT in **114–143 ms** (5× faster than `.accurate`), making it the calibrated `balanced` default.
- `.accurate @ 1280px` hits **95–98%** recall across all 4 apps (including small Safari typography) in **386–842 ms**, making it the `rich` default.

### Explicit Raw Screenshot Storage & Vision Pipeline (2026-11-29)

Raw screenshot storage is **explicitly opt-in** (`CaptureBudget.save_images = False` by default; CLI `--save-images` or `--with-vision`):
- **Single-capture, dual-resolution saving (`MacObserver`):** When `save_images=True`, `VisionOCR.captureAndOCR` downscales and JPEG-encodes the already-captured `CGImage` (`image_max_width = 768`, `jpeg_quality = 0.75`, ~30–60 KB) **only on non-dHash-skipped frames**, while Apple Vision `.fast` OCR still receives the full native Retina image. Passing `level="off"` captures and saves compact JPEGs without ever waking Apple Vision (`ocr_ms = 0`).
- **Privacy & retention:** The pre-capture `PrivacyPolicy` gate runs before any screenshot capture (password managers and Private/Incognito windows never produce image files). Duplicate text-deduped frames unlink their temporary screenshot immediately, `MacEnvironment` enforces a rolling `max_screenshots` cap (default `200`), and `MemoryFolder` stores screenshots under read-only, expendable `screenshots/YYYY-MM-DD/` (skipped by `FolderIndex` text FTS5 and deleted oldest-first under the folder size cap).
- **DB & agent integration:** `Observation` and `ObservationStore` persist `image_path`, `image_width`, and `image_height` (with automatic migration on existing DBs and `recent_images()` / `rlm_tools()["get_recent_images"]`). `AgentEnvironment` automatically disables `save_images` when `AdaptivePolicy` drops to `minimal`.

## Unverified

Candidate additional signals not yet implemented:
- Clipboard change watcher (`NSPasteboard.general.changeCount`).
- File system event stream (`FSEvents`) on user-selected workspace folders.
- Event-driven app-switch wakeups (`NSWorkspace.didActivateApplicationNotification`) to replace fixed-interval polling.

## Open questions

- Should `.fast` automatically fall back to `.accurate @ 960px` once whenever a large window yields `< 250` characters (fixing the Safari small-font edge case)?
- Once packaged as a signed menu bar app, will the user grant Accessibility permission so AX can bypass Vision OCR on text-heavy apps?
- What is the retention policy for raw observation text in `~/.tinyjarvis/history.db` (e.g., rolling 30-day archive vs indefinite)?

## Related

- [Environment sensing benchmarks](../experiments/env-sensing-benchmarks.md)
- [Agent harness](agent-harness.md)
- [Memory and retrieval](memory-and-retrieval.md)
- [Adaptive compute](adaptive-compute.md)
- [Resource monitoring](resource-monitoring.md)

## Focus selection: the foreground screen, with rotation as fallback (user, 2026-12-03)

`_tick_prompt` chose the turn's focus by strict round robin over every window captured in the last
180 s, giving the window the user was actually on no more weight than one they had left.

Measured over a 372 s `--full-blast` run (M4 Pro, 24 GB, `Qwen3.5-4B-MLX-4bit`):

- **20 of 41 turns** took a `role=background` window as focus.
- Median focus age at tick time **39 s**; maximum **180 s**; **17 of 41** turns used a focus over 60 s old.
- Messages is captured as one window *per conversation* (`Messages: tinier ml` and
  `Messages: +1 (877) 676-4112` both appear as `role=foreground`, captured at different times), so a
  thread the user had moved on from stayed in the rotation for the full 180 s and was quoted back
  to them. The user reported this as "it sticks to things that are unrelated... some message on a
  different tab".

Rotation was not a bug: it is the novelty supply. On an unchanging screen the agent exhausts the
foreground window within a few turns and then correctly refuses itself as repetitive, so rotation
was what kept it from going silent. It traded relevance for having something to say.

On the user's instruction, focus is now the most recently captured `role=foreground` window, and
rotation is entered only when that window's text is unchanged since the previous turn. A changed
foreground resets the fallback order. With no foreground window in range, the old round robin
still applies.

Rotating on the *first* unchanged turn was still too eager, and barely moved the number: foreground
focus went from 51% to 54% of turns. Screen capture deduplicates identical frames (`dhash_skip`),
which leaves `_live_evidence` unrefreshed for the foreground window, so one skipped frame is
indistinguishable from the user having stopped. The foreground now keeps focus for a second
unchanged turn before rotation is considered.

Measured across three `--full-blast --duration 380` runs on the same machine and model:

| focus rule | foreground focus | median focus age | focus >60 s stale | sent |
|---|---|---|---|---|
| round robin over all windows | 21/41 (51%) | 39 s | 17/41 | 10 |
| foreground, rotate on first unchanged turn | 26/48 (54%) | 33 s | 21/48 | 18 |
| foreground, rotate after two unchanged turns | **28/42 (67%)** | **6 s** | **5/42** | 18 |

Cadence did not pay for the relevance: the third run held 42 ticks over 379 s (mean gap 9.0 s) and
sent 18, the same count as the run before it. The predicted trade did not appear, because the
foreground on a working machine supplies more new material than the rotation did.
