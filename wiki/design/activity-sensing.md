---
title: Activity sensing
type: design
status: draft
updated: 2026-11-29
---

# Activity sensing

This area is responsible for treating the user's macOS desktop as an environment: observing applications through structured text and local image OCR, redacting sensitive content, deduplicating repetitive frames, and emitting compact text into StreamingLLM and the local true-history database \(\mathcal{H}\).

## What we know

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
