"""MacEnvironment: the always-on screen observation environment for MacJarvis.

Treats the user's macOS desktop as an RL-style environment that emits compact,
privacy-filtered, deduplicated text observations into:
  1. The StreamingLLM token stream (via `format_for_stream`)
  2. The durable local SQLite + FTS5 true-history database H (for RAG & RLM REPL)
"""

from __future__ import annotations

import re
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterator

from core.env.dedup import ChangeDetector
from core.env.formatter import format_for_stream, format_timeline
from core.env.observer import MacObserverClient
from core.env.privacy import PrivacyPolicy
from core.env.schema import CaptureBudget, Observation, Permissions, TimingStats, WindowInfo
from core.env.scrapers import DEFAULT_REGISTRY, ScrapeContext, ScraperRegistry
from core.env.store import ObservationStore


DEFAULT_DB_PATH = Path.home() / ".macjarvis" / "history.db"


class MacEnvironment:
    """Orchestrates native sensing, privacy filtering, scraping, deduplication, and storage."""

    def __init__(
        self,
        *,
        db_path: str | Path = DEFAULT_DB_PATH,
        budget: CaptureBudget | None = None,
        privacy: PrivacyPolicy | None = None,
        registry: ScraperRegistry | None = None,
        observer: MacObserverClient | None = None,
        persist: bool = True,
        screenshots_dir: str | Path | None = None,
        max_screenshots: int = 200,
    ) -> None:
        self.budget = budget or CaptureBudget.preset("balanced")
        self.privacy = privacy or PrivacyPolicy()
        self.registry = registry or DEFAULT_REGISTRY
        self.observer = observer or MacObserverClient()
        self.persist = persist
        self.store = ObservationStore(db_path) if persist else None
        self.screenshots_dir: Path | None = (
            Path(screenshots_dir).expanduser().resolve()
            if screenshots_dir is not None
            else (Path(db_path).expanduser().resolve().parent / "screenshots" if str(db_path) != ":memory:" else None)
        )
        self.max_screenshots = max(0, int(max_screenshots))
        self.dedup = ChangeDetector(text_similarity_threshold=self.budget.text_dedup_threshold)
        self._permissions_cache: Permissions | None = None
        self.capture_failures = 0
        self._consecutive_capture_failures = 0
        self._capture_blocked_until = 0.0  # observer timeouts/errors survived without screen text
        self.last_capture_error: str | None = None
        self._last_background_at = time.monotonic()
        self._background_cursor = 0

    def _allocate_screenshot_path(self, app_name: str, ts: float) -> Path | None:
        if self.screenshots_dir is None:
            return None
        day = time.strftime("%Y-%m-%d", time.localtime(ts))
        hms = time.strftime("%H-%M-%S", time.localtime(ts))
        ms = int((ts - int(ts)) * 1000)
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", app_name).strip("_")[:32] or "app"
        out = self.screenshots_dir / day / f"{hms}_{ms:03d}_{slug}.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        return out

    def _prune_screenshots(self) -> None:
        if self.screenshots_dir is None or self.max_screenshots <= 0 or not self.screenshots_dir.is_dir():
            return
        files = sorted(
            (p for p in self.screenshots_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}),
            key=lambda p: p.stat().st_mtime,
        )
        excess = len(files) - self.max_screenshots
        for old in files[: max(0, excess)]:
            old.unlink(missing_ok=True)

    def set_budget(self, budget: CaptureBudget) -> None:
        """Called by the Adaptive Compute Controller to throttle or expand sensing."""
        prev_ocr = self.budget.enable_ocr
        self.budget = budget
        self.dedup.text_similarity_threshold = budget.text_dedup_threshold
        # If OCR was turned off (e.g. entering minimal mode under memory pressure),
        # recycle the Swift daemon so Apple Vision models (~110-190 MB) are released.
        if prev_ocr and not budget.enable_ocr:
            self.observer.reset()

    def permissions(self, *, refresh: bool = False) -> Permissions:
        if self._permissions_cache is None or refresh:
            self._permissions_cache = self.observer.permissions()
        return self._permissions_cache

    def cancel_pending(self) -> None:
        self.observer.cancel_pending()

    def close(self) -> None:
        self.observer.close()
        if self.store is not None:
            self.store.close()

    def __enter__(self) -> "MacEnvironment":
        self.observer.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # Default agent capture runs on a worker, but repeated failed requests still starve
    # fresh observations. Back off after two failures while title/AX observations continue.
    # This also protects standalone synchronous callers from repeated deadline waits.
    #
    # The backoff doubles rather than starting at its ceiling. A flat 120 s meant one transient
    # ScreenCaptureKit hiccup -- two agents capturing at once will do it -- silenced the agent for
    # two minutes: measured 2026-12-02, a 180 s run produced 2 observations and 1 notification
    # after a single `capture_failed`. A genuinely broken grant still reaches the ceiling within a
    # few rounds, which is what the breaker is for.
    CAPTURE_FAILURES_BEFORE_BACKOFF = 2
    CAPTURE_BACKOFF_S = 5.0  # first backoff, doubling per consecutive failure past the threshold
    CAPTURE_BACKOFF_MAX_S = 120.0

    def _capture_backoff_s(self) -> float:
        """How long to stop asking, after `_consecutive_capture_failures` in a row."""
        over = self._consecutive_capture_failures - self.CAPTURE_FAILURES_BEFORE_BACKOFF
        return min(self.CAPTURE_BACKOFF_MAX_S, self.CAPTURE_BACKOFF_S * (2 ** max(0, over)))

    def _try_ocr_window(self, window_id: int, **kwargs: Any) -> dict[str, Any] | None:
        """Capture and OCR one window, or None if the observer could not or should not be asked."""
        from core.env.observer import MacObserverError

        now = time.monotonic()
        if now < self._capture_blocked_until:
            return None
        try:
            result = self.observer.ocr_window(window_id, **kwargs)
        except MacObserverError as exc:
            self.capture_failures += 1
            self._consecutive_capture_failures += 1
            self.last_capture_error = str(exc)
            if self._consecutive_capture_failures >= self.CAPTURE_FAILURES_BEFORE_BACKOFF:
                backoff = self._capture_backoff_s()
                self._capture_blocked_until = now + backoff
                self.last_capture_error = (
                    f"{exc} - capture disabled for {backoff:.0f}s after "
                    f"{self._consecutive_capture_failures} failures; title and AX only"
                )
            return None
        # A capture that comes back with an error (a refused TCC grant reports this way rather
        # than raising) counts against the breaker too, or we keep paying for it every poll.
        if result.get("error"):
            self.capture_failures += 1
            self._consecutive_capture_failures += 1
            self.last_capture_error = str(result.get("error"))
            if self._consecutive_capture_failures >= self.CAPTURE_FAILURES_BEFORE_BACKOFF:
                self._capture_blocked_until = now + self._capture_backoff_s()
            return None
        self._consecutive_capture_failures = 0
        self.last_capture_error = None
        return result


    def _input_tempo(self, snap: dict, ts: float) -> dict[str, float]:
        """Per-minute rates from the observer's cumulative event counters.

        Counts only: this never learns which keys were pressed. The first call has no previous
        sample to difference against, so it reports zero rather than guessing.
        """
        counts = (snap.get("key_events", 0), snap.get("click_events", 0), snap.get("scroll_events", 0))
        prev, prev_t = getattr(self, "_last_input_counts", None), getattr(self, "_last_input_t", None)
        self._last_input_counts, self._last_input_t = counts, ts
        if prev is None or prev_t is None or ts <= prev_t:
            return {"keys_per_min": 0.0, "clicks_per_min": 0.0, "scrolls_per_min": 0.0}
        per_min = 60.0 / (ts - prev_t)
        k, c, w = (max(0, now - was) * per_min for now, was in zip(counts, prev))
        return {"keys_per_min": round(k, 1), "clicks_per_min": round(c, 1), "scrolls_per_min": round(w, 1)}
    def observe(
        self,
        *,
        window_id: int | None = None,
        force_ocr: bool = False,
        save_image: str | None = None,
        store_deduped: bool = False,
    ) -> Observation | None:
        """Capture one observation of the frontmost (or specified) window."""
        t0 = time.perf_counter()
        snap = self.observer.snapshot()
        snapshot_ms = (time.perf_counter() - t0) * 1000.0
        ts = snap["timestamp"] or time.time()
        idle_s = snap["idle_seconds"]
        tempo = self._input_tempo(snap, ts)
        rss_bytes = snap["process_rss_bytes"]

        windows: list[WindowInfo] = snap["windows"]
        if window_id is not None:
            target = next((w for w in windows if w.window_id == window_id), None)
        else:
            target = snap["frontmost"]
        if target is None:
            return None
        front = snap["frontmost"]
        background = False
        # One capture per poll, never activate/raise a window. Spend at most one poll
        # every 10 seconds on another eligible on-screen window, only at ample budgets.
        if (window_id is None and self.budget.profile in {"blast", "balanced", "rich"}
                and time.monotonic() - self._last_background_at >= 10.0
                and self.privacy.check_window(target.bundle_id, target.app_name, target.title)[0]):
            candidates = [w for w in windows if w.window_id != target.window_id
                          and w.on_screen and w.title and w.bounds.width >= 200 and w.bounds.height >= 150
                          and "tinyjarvis" not in w.app_name.lower()
                          and self.privacy.check_window(w.bundle_id, w.app_name, w.title)[0]]
            if candidates:
                target = candidates[self._background_cursor % len(candidates)]
                self._background_cursor += 1
                self._last_background_at = time.monotonic()
                background = True

        # 1. Privacy gate BEFORE any Accessibility read, screenshot, or OCR
        allowed, deny_reason = self.privacy.check_window(target.bundle_id, target.app_name, target.title)
        if not allowed:
            obs = Observation(
                ts=ts,
                app_name=target.app_name,
                bundle_id=target.bundle_id,
                window_id=target.window_id,
                window_title="[REDACTED_WINDOW]",
                scraper="privacy_gate",
                extraction_method="redacted_app",
                context_key=f"{target.app_name}::[PRIVATE]",
                text="",
                delta_text="",
                structured={"privacy_reason": deny_reason},
                idle_seconds=idle_s,
                **tempo,
                timings=TimingStats(
                    snapshot_ms=round(snapshot_ms, 2),
                    total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    observer_rss_bytes=rss_bytes,
                ),
            )
            if self.store is not None:
                self.store.record(obs, store_deduped=store_deduped)
            return obs

        perms = self.permissions()
        timings = TimingStats(snapshot_ms=round(snapshot_ms, 2), observer_rss_bytes=rss_bytes)

        # 2. Accessibility tree extraction (fast & structured when trusted)
        ax_data: dict[str, Any] | None = None
        if self.budget.enable_ax and perms.accessibility and target == front:
            ax_data = self.observer.ax_extract(target.pid)
            timings.ax_ms = float(ax_data.get("elapsed_ms", 0.0))

        # 3. dHash-gated local Apple Vision OCR & optional compact screenshot capture
        ax_chars = sum(len(b) for b in (ax_data or {}).get("text_blocks") or [])
        need_ocr = (
            self.budget.enable_ocr
            and self.budget.ocr_level != "off"
            and perms.screen_recording
            and (force_ocr or ax_chars < 160)
        )
        auto_image = save_image is None and self.budget.save_images and perms.screen_recording
        target_image_path: str | None = save_image
        if auto_image:
            alloc = self._allocate_screenshot_path(target.app_name, ts)
            target_image_path = str(alloc) if alloc is not None else None
        need_capture = need_ocr or (target_image_path is not None and perms.screen_recording)

        ocr_data: dict[str, Any] | None = None
        skipped_by_dhash = False
        if need_capture:
            prev_dhash = None if force_ocr else self.dedup.prev_dhash(target.window_id, title=target.title)
            capture_level = self.budget.ocr_level if need_ocr else "off"
            save_w = self.budget.image_max_width if auto_image else 0
            # A capture that times out or fails costs us the screen text for this tick only.
            # The window title and the AX scrape are already in hand, so the observation still
            # goes out degraded rather than being dropped (or taking the agent loop down).
            ocr_data = self._try_ocr_window(
                target.window_id,
                level=capture_level,
                max_width=self.budget.ocr_max_width if need_ocr else self.budget.image_max_width,
                prev_dhash=prev_dhash,
                dhash_threshold=self.budget.dhash_threshold,
                save_image=target_image_path,
                save_max_width=save_w,
                save_jpeg_quality=self.budget.image_jpeg_quality,
            )
        if need_capture and ocr_data is None:
            need_capture = False  # degraded: carry on with whatever AX and the title gave us
        if ocr_data is not None:
            timings.capture_ms = float(ocr_data.get("capture_ms", 0.0))
            timings.dhash_ms = float(ocr_data.get("dhash_ms", 0.0))
            timings.ocr_ms = float(ocr_data.get("ocr_ms", 0.0))
            timings.observer_rss_bytes = int(ocr_data.get("process_rss_bytes") or rss_bytes)
            skipped_by_dhash = bool(ocr_data.get("skipped_unchanged", False))

        # 4. Run matched application scraper (or GenericFallbackScraper)
        t_scrape = time.perf_counter()
        scraper = self.registry.resolve(target)
        ctx = ScrapeContext(window=target, budget=replace(self.budget, allow_applescript=False) if target != front else self.budget, ax_data=ax_data, ocr_data=ocr_data)
        res = scraper.scrape(ctx)
        timings.scrape_ms = round((time.perf_counter() - t_scrape) * 1000.0, 2)

        res.structured["capture_role"] = "background" if background or target != front else "foreground"
        # 5. Scrub local PII / API keys / tokens
        clean_text, n_redacted = self.privacy.redact_text(res.text)
        clean_title, n_title_redacted = self.privacy.redact_text(target.title)
        total_redacted = n_redacted + n_title_redacted

        # 6. Two-stage deduplication & delta extraction
        dhash = (ocr_data or {}).get("dhash")
        dhash_dist = (ocr_data or {}).get("dhash_distance")
        is_deduped, dedup_reason, delta_text = self.dedup.evaluate(
            window_id=target.window_id,
            context_key=res.context_key,
            title=clean_title,
            text=clean_text,
            dhash=dhash,
            skipped_by_dhash=skipped_by_dhash,
            ts=ts,
        )

        saved_image_path: str | None = (ocr_data or {}).get("saved_image_path") if ocr_data else None
        img_w = int((ocr_data or {}).get("image_width") or 0) if saved_image_path else 0
        img_h = int((ocr_data or {}).get("image_height") or 0) if saved_image_path else 0
        # Drop duplicate auto-saved screenshots when text dedup suppresses the observation
        if saved_image_path and auto_image and is_deduped:
            Path(saved_image_path).unlink(missing_ok=True)
            saved_image_path = None
            img_w = img_h = 0
        elif saved_image_path and auto_image:
            self._prune_screenshots()

        extraction_method = "dhash_skip" if skipped_by_dhash else res.extraction_method
        timings.total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        obs = Observation(
            ts=ts,
            app_name=target.app_name,
            bundle_id=target.bundle_id,
            window_id=target.window_id,
            window_title=clean_title,
            scraper=res.scraper_name,
            extraction_method=extraction_method,
            context_key=res.context_key,
            text=clean_text,
            delta_text=delta_text,
            structured=res.structured,
            dhash=dhash,
            dhash_distance=dhash_dist,
            ocr_confidence=(ocr_data or {}).get("mean_confidence") if ocr_data and not skipped_by_dhash else None,
            image_path=saved_image_path,
            image_width=img_w,
            image_height=img_h,
            idle_seconds=idle_s,
            **tempo,
            is_deduped=is_deduped,
            dedup_reason=dedup_reason,
            redacted_secrets=total_redacted,
            timings=timings,
        )

        if self.store is not None:
            self.store.record(obs, store_deduped=store_deduped)
        return obs

    def stream(
        self,
        *,
        duration_s: float | None = None,
        max_steps: int | None = None,
        yield_deduped: bool = False,
    ) -> Iterator[Observation]:
        """Continuously observe the desktop at `budget.poll_interval_s` cadence."""
        start = time.monotonic()
        steps = 0
        while True:
            if duration_s is not None and (time.monotonic() - start) >= duration_s:
                break
            if max_steps is not None and steps >= max_steps:
                break
            tick_start = time.monotonic()
            obs = self.observe()
            steps += 1
            if obs is not None and (yield_deduped or not obs.is_deduped):
                yield obs
            elapsed = time.monotonic() - tick_start
            sleep_for = max(0.0, self.budget.poll_interval_s - elapsed)
            if duration_s is not None:
                remaining = duration_s - (time.monotonic() - start)
                if remaining <= 0:
                    break
                sleep_for = min(sleep_for, remaining)
            if sleep_for > 0:
                time.sleep(sleep_for)

    def format_observation(self, obs: Observation, *, max_body_chars: int = 1200) -> str:
        return format_for_stream(obs, max_body_chars=max_body_chars)

    def rlm_tools(self) -> dict[str, Callable[..., Any]]:
        """Expose read-only retrieval primitives for an RLM sandboxed Python REPL."""
        if self.store is None:
            raise RuntimeError("rlm_tools() requires persist=True so ObservationStore is active.")
        store = self.store
        return {
            "search_history": lambda query, app=None, since_minutes=None, limit=10: store.search_fts(
                query,
                app=app,
                since_ts=(time.time() - since_minutes * 60.0) if since_minutes is not None else None,
                limit=limit,
            ),
            "get_recent": lambda minutes=30.0, limit=15, app=None: store.recent(
                minutes=minutes, limit=limit, app=app
            ),
            "get_timeline": lambda since_minutes=None, limit=30: format_timeline(
                store.timeline(
                    since_ts=(time.time() - since_minutes * 60.0) if since_minutes is not None else None,
                    limit=limit,
                )
            ),
            "get_observation": lambda obs_id: store.get_observation(int(obs_id)),
            "get_recent_images": lambda limit=5, app=None: store.recent_images(limit=limit, app=app),
            "get_app_summary": lambda: store.app_breakdown(),
            "db_stats": lambda: store.stats(),
        }
