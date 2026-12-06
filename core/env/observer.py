"""Python client for the native Swift MacObserver helper daemon."""

from __future__ import annotations

import json
import queue
import subprocess
import threading
from pathlib import Path
from typing import Any

from core.env.schema import Permissions, WindowInfo


NATIVE_DIR = Path(__file__).resolve().parent / "native" / "MacObserver"
DEFAULT_BINARY = NATIVE_DIR / ".build" / "release" / "MacObserver"


class MacObserverError(RuntimeError):
    """Raised when the native MacObserver helper fails or cannot start."""


class MacObserverClient:
    """Persistent JSON-lines client for the compiled Swift MacObserver daemon.

    Using daemon mode eliminates process spawn and AppKit initialization latency
    (~0.8 ms per snapshot instead of ~50 ms cold start) while keeping memory low.
    Call `reset()` to recycle the daemon and reclaim Apple Vision model memory
    (~110-190 MB -> ~4 MB) when entering minimal/low-memory mode.
    """

    # A reply has to be waited for with a bound. The daemon goes through ScreenCaptureKit,
    # Vision OCR and the accessibility APIs, any of which can stall for a long time on a busy
    # or permission-gated Mac. A bare readline() historically froze the control loop.
    # Default capture now owns a background worker, but deadlines still let that worker
    # recover rather than remaining stuck forever. Standalone synchronous callers benefit too.
    REPLY_TIMEOUT_S = 8.0
    # Capture + Vision OCR on a large window on a loaded Mac is in a different class from a
    # window-list query, so it gets its own, longer bound.
    OCR_TIMEOUT_S = 10.0

    def __init__(self, binary_path: str | Path | None = None, auto_build: bool = False) -> None:
        self.binary_path = Path(binary_path) if binary_path else DEFAULT_BINARY
        self.auto_build = auto_build
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self._replies: queue.Queue[str | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self.timeouts = 0  # how often the daemon had to be recycled for being unresponsive

    def _start_reader(self, proc: subprocess.Popen[str]) -> None:
        """Drain the daemon's stdout on its own thread so `_call` can wait with a deadline."""
        # Each process owns its reply queue; a retiring reader cannot poison its successor.
        self._replies = queue.Queue()
        replies = self._replies
        def pump() -> None:
            try:
                for line in proc.stdout:  # type: ignore[union-attr]
                    replies.put(line)
            except Exception:
                pass
            finally:
                replies.put(None)  # EOF

        self._reader = threading.Thread(target=pump, name="macobserver-reader", daemon=True)
        self._reader.start()

    def ensure_binary(self) -> Path:
        if self.binary_path.exists():
            return self.binary_path
        if not self.auto_build:
            raise MacObserverError(
                f"MacObserver binary not found at {self.binary_path}. "
                f"Build it with: swift build -c release --package-path {NATIVE_DIR}"
            )
        subprocess.run(
            ["swift", "build", "-c", "release", "--package-path", str(NATIVE_DIR)],
            check=True,
        )
        return self.binary_path

    def start(self) -> None:
        with self._lock:
            self._check_cancelled()
            if self._proc is not None and self._proc.poll() is None:
                return
            binary = self.ensure_binary()
            self._proc = subprocess.Popen(
                [str(binary), "--daemon"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            self._start_reader(self._proc)
            self._check_cancelled()

    def cancel_pending(self) -> None:
        """Permanent shutdown cancellation; safe while another thread waits in `_call`."""
        self._cancelled.set()
        proc = self._proc
        if proc is not None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass

    def _check_cancelled(self) -> None:
        if self._cancelled.is_set():
            self._stop_locked()
            raise MacObserverError("MacObserver client was cancelled")

    def close(self) -> None:
        with self._lock:
            self._stop_locked()

    def reset(self) -> None:
        """Restart the daemon to release cached Apple Vision neural-engine buffers."""
        with self._lock:
            self._stop_locked()

    def _stop_locked(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write('{"cmd":"quit"}\n')
                self._proc.stdin.flush()
                self._proc.wait(timeout=1.5)
        except Exception:
            try:
                self._proc.kill()
                self._proc.wait(timeout=1.0)
            except Exception:
                pass
        finally:
            self._proc = None
            self._reader = None
            while True:  # drop replies belonging to the daemon just stopped
                try:
                    self._replies.get_nowait()
                except queue.Empty:
                    break

    def _call(self, payload: dict[str, Any], timeout_s: float | None = None) -> dict[str, Any]:
        with self._lock:
            self._check_cancelled()
            if self._proc is None or self._proc.poll() is not None:
                binary = self.ensure_binary()
                self._proc = subprocess.Popen(
                    [str(binary), "--daemon"],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                )
                self._start_reader(self._proc)
            self._check_cancelled()
            assert self._proc.stdin is not None and self._proc.stdout is not None
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
            except BrokenPipeError as exc:
                self._stop_locked()
                raise MacObserverError("MacObserver daemon pipe closed unexpectedly") from exc
            try:
                deadline = self.REPLY_TIMEOUT_S if timeout_s is None else timeout_s
                line = self._replies.get(timeout=deadline)
            except queue.Empty:
                self.timeouts += 1
                self._stop_locked()  # recycle it; the next call starts a fresh daemon
                raise MacObserverError(
                    f"MacObserver daemon did not answer {payload.get('cmd', '?')!r} "
                    f"within {deadline:.0f}s; recycled it"
                ) from None
            if not line:
                self._stop_locked()
                raise MacObserverError("MacObserver daemon returned EOF.")
            return json.loads(line)

    def permissions(self) -> Permissions:
        res = self._call({"cmd": "permissions"})
        return Permissions(
            screen_recording=bool(res.get("screen_recording", False)),
            accessibility=bool(res.get("accessibility", False)),
            frontmost_app=res.get("frontmost_app"),
            frontmost_bundle_id=res.get("frontmost_bundle_id"),
        )

    def snapshot(self) -> dict[str, Any]:
        raw = self._call({"cmd": "snapshot"})
        windows = [WindowInfo.from_dict(w) for w in raw.get("windows") or []]
        front = WindowInfo.from_dict(raw["frontmost"]) if raw.get("frontmost") else None
        return {
            "timestamp": float(raw.get("timestamp", 0.0)),
            "idle_seconds": float(raw.get("idle_seconds", 0.0)),
            # Counts of input events, never their identity. See WindowInspector.eventCount.
            "key_events": int(raw.get("key_events", 0)),
            "click_events": int(raw.get("click_events", 0)),
            "scroll_events": int(raw.get("scroll_events", 0)),
            "frontmost": front,
            "windows": windows,
            "process_rss_bytes": int(raw.get("process_rss_bytes", 0)),
            "elapsed_ms": float(raw.get("elapsed_ms", 0.0)),
        }

    def ax_extract(self, pid: int, *, max_nodes: int = 250) -> dict[str, Any]:
        return self._call({"cmd": "ax", "pid": pid, "max_nodes": max_nodes})

    def ocr_window(
        self,
        window_id: int,
        *,
        level: str = "fast",
        max_width: int = 1280,
        prev_dhash: str | None = None,
        dhash_threshold: int = 4,
        save_image: str | None = None,
        save_max_width: int = 0,
        save_jpeg_quality: float = 0.75,
        include_lines: bool = False,
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "cmd": "ocr_window",
            "window_id": window_id,
            "level": level,
            "max_width": max_width,
            "dhash_threshold": dhash_threshold,
            "include_lines": include_lines,
        }
        if prev_dhash:
            req["prev_dhash"] = prev_dhash
        if save_image:
            req["save_image"] = save_image
            if save_max_width > 0:
                req["save_max_width"] = save_max_width
            req["save_jpeg_quality"] = save_jpeg_quality
        return self._call(req, timeout_s=self.OCR_TIMEOUT_S)

    def ocr_file(
        self,
        file_path: str | Path,
        *,
        level: str = "fast",
        max_width: int = 0,
        include_lines: bool = False,
    ) -> dict[str, Any]:
        return self._call(
            {
                "cmd": "ocr_file",
                "file_path": str(file_path),
                "level": level,
                "max_width": max_width,
                "include_lines": include_lines,
            }
        )

    def __enter__(self) -> "MacObserverClient":
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
