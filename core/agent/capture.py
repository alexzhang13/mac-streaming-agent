"""Single-owner asynchronous sensing. No model or memory-folder writes on this worker."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import replace
from typing import Callable

from core.env import CaptureBudget, MacEnvironment, Observation


class AsyncScreenCapture:
    """Capture independently; poll completed results without waiting for OCR.

    The factory, native client and SQLite store belong to the worker. Settings and
    resets invalidate queued/in-flight results using a generation counter. The queue
    drops its oldest entry on overflow; native SQLite history still records eligible captures when persistence is enabled.
    """

    def __init__(self, factory: Callable[[], MacEnvironment], budget: CaptureBudget, *, capacity: int = 8):
        if capacity < 1:
            raise ValueError("capture queue capacity must be positive")
        self._factory = factory
        self._budget = budget
        self._cv = threading.Condition()
        self._queue: deque[Observation] = deque(maxlen=capacity)
        self._thread: threading.Thread | None = None
        self._screen: MacEnvironment | None = None
        self._closed = False
        self._ready = False
        self._generation = 0
        self._window_id: int | None = None
        self._force_pending = False
        self._force_latched = False
        self._next_at = 0.0
        self._status = dict(
            in_flight=False, dropped=0, discarded=0, observe_failures=0,
            capture_failures=0, last_error=None, last_capture_error=None,
            last_started_at=None, last_completed_at=None, last_observed_at=None,
            last_capture_ms=None, shutdown_timed_out=False,
        )

    @property
    def budget(self) -> CaptureBudget:
        with self._cv:
            return self._budget

    @property
    def last_capture_error(self) -> str | None:
        with self._cv:
            return self._status["last_capture_error"]

    @property
    def capture_failures(self) -> int:
        with self._cv:
            return self._status["capture_failures"]

    def status(self) -> dict:
        with self._cv:
            result = dict(self._status, queued=len(self._queue), generation=self._generation,
                          running=self._thread is not None and self._thread.is_alive(), asynchronous=True)
        at = result["last_observed_at"]
        result["observation_age_s"] = max(0, time.time() - at) if at is not None else None
        started = result["last_started_at"]
        result["in_flight_age_s"] = max(0, time.time() - started) if result["in_flight"] and started is not None else None
        return result

    def _invalidate_locked(self) -> None:
        self._generation += 1
        self._queue.clear()
        self._status["last_observed_at"] = None
        self._force_pending = True
        self._next_at = 0.0
        self._cv.notify_all()

    def invalidate(self) -> None:
        """Reject captures from before a context reset, without waiting for the worker."""
        with self._cv:
            self._invalidate_locked()
            self._force_latched = True

    def set_budget(self, budget: CaptureBudget) -> None:
        with self._cv:
            if self._budget != budget:
                self._budget = budget
                self._invalidate_locked()

    def poll(self, *, request: bool = True, window_id: int | None = None,
             force_ocr: bool = False, drain: bool = True) -> tuple[Observation, ...]:
        with self._cv:
            if self._closed:
                return ()
            if request:
                if window_id != self._window_id:
                    self._window_id = window_id
                    self._invalidate_locked()
                if force_ocr and not self._force_latched:
                    self._invalidate_locked()
                self._force_latched = force_ocr
                self._ready = True
                if self._thread is None or not self._thread.is_alive():
                    self._thread = threading.Thread(target=self._run, name="tinyjarvis-capture", daemon=True)
                    self._thread.start()
                self._cv.notify_all()
            if not drain:
                return ()
            results = tuple(self._queue)
            self._queue.clear()
            return results

    def _run(self) -> None:
        screen = None
        try:
            # Construct here: SQLite connections must never cross their owning thread.
            screen = self._factory()
            with self._cv:
                self._screen = screen
            applied = None
            while True:
                with self._cv:
                    while not self._closed:
                        wait = self._next_at - time.monotonic()
                        if self._ready and wait <= 0:
                            break
                        self._cv.wait(max(0.01, wait) if self._ready else None)
                    if self._closed:
                        return
                    generation, budget, window = self._generation, self._budget, self._window_id
                    force = self._force_pending
                    self._status.update(in_flight=True, last_started_at=time.time())
                started = time.monotonic()
                obs, error = None, None
                try:
                    if applied != budget:
                        screen.set_budget(budget)
                        applied = budget
                    obs = screen.observe(window_id=window, **({"force_ocr": True} if force else {}))
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                with self._cv:
                    self._status.update(
                        in_flight=False, last_completed_at=time.time(),
                        last_capture_ms=(time.monotonic() - started) * 1000,
                        capture_failures=getattr(screen, "capture_failures", 0),
                        last_capture_error=getattr(screen, "last_capture_error", None),
                    )
                    if error:
                        self._status["observe_failures"] += 1
                    self._status["last_error"] = error
                    if self._closed:
                        return
                    if generation != self._generation:
                        self._status["discarded"] += 1
                        continue
                    self._next_at = started + max(0.05, budget.poll_interval_s)
                    if obs is not None:
                        # Every delivery is independent of frames dropped or invalidated in flight.
                        obs = replace(obs, delta_text="") if obs.text else obs
                        if obs.is_deduped:
                            # Idle/unchanged ticks must not evict the unread screen change
                            # they refer to. Keep at most one trailing metadata update.
                            if self._queue and self._queue[-1].is_deduped:
                                self._queue[-1] = obs
                            elif len(self._queue) < self._queue.maxlen:
                                self._queue.append(obs)
                        else:
                            if self._queue and self._queue[-1].is_deduped:
                                self._queue.pop()
                            if len(self._queue) == self._queue.maxlen:
                                self._status["dropped"] += 1
                            self._queue.append(obs)
                        self._status["last_observed_at"] = obs.ts
                        self._force_pending = False
        except Exception as exc:
            with self._cv:
                self._status["observe_failures"] += 1
                self._status["last_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if screen is not None:
                try:
                    screen.close()
                except Exception as exc:
                    with self._cv:
                        self._status["last_error"] = f"close: {exc}"
            with self._cv:
                self._screen = None
                self._status["in_flight"] = False

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._queue.clear()
            screen, worker = self._screen, self._thread
            self._cv.notify_all()
        if screen is not None:
            # Native cancellation does not acquire the lock held by its blocked request.
            try:
                screen.cancel_pending()
            except Exception as exc:
                with self._cv:
                    self._status["last_error"] = f"cancel: {exc}"
        if worker is not None:
            worker.join(timeout=2.0)
            with self._cv:
                self._status["shutdown_timed_out"] = worker.is_alive()
