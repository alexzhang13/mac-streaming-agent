"""Real StreamingLLM background agent wrapper with live on-the-fly mitigations.

All MLX calls (load, prefill, decode, clear_cache, shrink_kv, unload) run on ONE
dedicated MLX worker thread to avoid MLX thread-local Metal stream errors.
The main thread submits synchronous control commands (pause, pace, clear_cache,
shrink_kv, qos, unload) that execute between individual tokens (~15 ms latency).
"""

from __future__ import annotations

import ctypes
import gc
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["HF_HUB_OFFLINE"] = "1"

import mlx.core as mx

from core.harness.streaming import SinkCache, StreamingLLM
from core.runtime.loading import DEFAULT_MODEL, load_model

_libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
_libc.pthread_set_qos_class_self_np.argtypes = [ctypes.c_uint32, ctypes.c_int]
_libc.pthread_set_qos_class_self_np.restype = ctypes.c_int

QOS_BACKGROUND = 0x09
QOS_UTILITY = 0x11
QOS_USER_INTERACTIVE = 0x21

SYSTEM_PROMPT = (
    "You are McJarvis, a local background assistant running on Apple Silicon. "
    "Summarize observations concisely and keep notes."
)

FILLER_PARAGRAPH = (
    "In an always-on local assistant on unified memory, the background language model "
    "shares DRAM bandwidth, GPU execution units, and thermal headroom with interactive "
    "user applications such as web browsers, compilers, video calls, and editors. "
    "Tracking compression rates, GPU active residency, subsystem power, and die temperatures "
    "allows the runtime to adapt before foreground responsiveness degrades. "
)


class BackgroundAgent:
    def __init__(self, model_repo: str = DEFAULT_MODEL, budget: int = 8192, cache_limit_mb: int = 256) -> None:
        self.model_repo = model_repo
        self.budget = budget
        self.cache_limit_mb = cache_limit_mb
        self.model = None
        self.tokenizer = None
        self.chat: StreamingLLM | None = None
        self._last_logprobs = None

        self._cmd_q: queue.Queue[tuple[Callable[[], Any], threading.Event, list]] = queue.Queue()
        self._shutdown = threading.Event()
        self._metrics_lock = threading.Lock()

        # Dynamic controls (read by worker between every token)
        self._decoding = False
        self.duty_cycle: float = 1.0
        self.qos: int = QOS_UTILITY
        self._qos_dirty = False

        # Live rolling metrics
        self._tok_times: list[float] = []
        self._tok_dts_ms: list[float] = []
        self.total_tokens: int = 0
        self._last_kv_mb: float = 0.0
        self._last_ctx: int = 0
        self.state: str = "unloaded"

        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def _call(self, fn: Callable[[], Any]) -> Any:
        done = threading.Event()
        box: list = []
        self._cmd_q.put((fn, done, box))
        done.wait()
        if box and isinstance(box[0], BaseException):
            raise box[0]
        return box[0] if box else None

    def _drain_commands(self) -> None:
        while True:
            try:
                fn, done, box = self._cmd_q.get_nowait()
            except queue.Empty:
                break
            try:
                box.append(fn())
            except BaseException as exc:
                box.append(exc)
            finally:
                done.set()

    def _loop(self) -> None:
        _libc.pthread_set_qos_class_self_np(self.qos, 0)
        while not self._shutdown.is_set():
            self._drain_commands()
            if self._qos_dirty:
                _libc.pthread_set_qos_class_self_np(self.qos, 0)
                self._qos_dirty = False

            if not self._decoding or self.duty_cycle <= 0.0 or self.chat is None or self.model is None:
                try:
                    fn, done, box = self._cmd_q.get(timeout=0.015)
                except queue.Empty:
                    continue
                try:
                    box.append(fn())
                except BaseException as exc:
                    box.append(exc)
                finally:
                    done.set()
                continue

            # Execute ONE decode step on this thread
            if self._last_logprobs is None:
                turn = self.chat._render(
                    [
                        {
                            "role": "user",
                            "content": (
                                "Write a detailed technical analysis of Apple Silicon unified memory, "
                                "GPU scheduling, memory compression, and thermal management."
                            ),
                        }
                    ]
                )
                ids = self.chat.pending + self.chat._encode(turn)
                self.chat.pending = []
                self._last_logprobs = self.chat._feed(ids)

            t0 = time.perf_counter()
            tok = self.chat.sampler(self._last_logprobs).item()
            if tok in self.tokenizer.eos_token_ids:
                turn = self.chat._render(
                    [
                        {
                            "role": "user",
                            "content": "Continue with deeper technical detail on memory compression, caching, and QoS.",
                        }
                    ]
                )
                self._last_logprobs = self.chat._feed(self.chat.closer + self.chat._encode(turn))
            else:
                self._last_logprobs = self.chat._feed([tok])
            dt = time.perf_counter() - t0

            now = time.perf_counter()
            ctx = self.chat.context
            kv_mb = self.chat.cache_bytes / 1e6
            with self._metrics_lock:
                self.total_tokens += 1
                self._last_ctx = ctx
                self._last_kv_mb = kv_mb
                self._tok_times.append(now)
                self._tok_dts_ms.append(dt * 1e3)
                if len(self._tok_dts_ms) > 10:
                    self._tok_dts_ms.pop(0)
                cutoff = now - 1.0
                while self._tok_times and self._tok_times[0] < cutoff:
                    self._tok_times.pop(0)

            dc = self.duty_cycle
            if 0.0 < dc < 0.99:
                sleep_s = min(0.5, dt * (1.0 - dc) / dc)
                # Sleep in small interruptible slices so control commands act within ~5 ms
                end_sleep = time.perf_counter() + sleep_s
                while time.perf_counter() < end_sleep and not self._shutdown.is_set():
                    if not self._cmd_q.empty():
                        break
                    time.sleep(min(0.005, max(0.0, end_sleep - time.perf_counter())))

    def load(self, cache_limit_mb: int | None = None) -> float:
        def _do() -> float:
            t0 = time.perf_counter()
            cap = self.cache_limit_mb if cache_limit_mb is None else cache_limit_mb
            self.cache_limit_mb = cap
            model, tokenizer = load_model(self.model_repo, loader="download")
            mx.set_cache_limit(cap << 20)
            chat = StreamingLLM(model, tokenizer, SYSTEM_PROMPT, budget=self.budget)
            self.model = model
            self.tokenizer = tokenizer
            self.chat = chat
            self._last_logprobs = None
            self.state = "loaded"
            with self._metrics_lock:
                self._last_ctx = chat.context
                self._last_kv_mb = chat.cache_bytes / 1e6
            return time.perf_counter() - t0

        return self._call(_do)

    def prefill_tokens(self, target_tokens: int) -> tuple[float, int]:
        def _do() -> tuple[float, int]:
            assert self.chat is not None
            t0 = time.perf_counter()
            chunk_ids = self.chat._encode(FILLER_PARAGRAPH * 6)
            if self.chat.pending:
                self._last_logprobs = self.chat._feed(self.chat.pending)
                self.chat.pending = []
            while self.chat.context < min(target_tokens, self.chat.budget - 256):
                need = min(len(chunk_ids), target_tokens - self.chat.context)
                if need <= 0:
                    break
                self._last_logprobs = self.chat._feed(chunk_ids[:need])
            mx.synchronize()
            with self._metrics_lock:
                self._last_ctx = self.chat.context
                self._last_kv_mb = self.chat.cache_bytes / 1e6
            return time.perf_counter() - t0, self.chat.context

        return self._call(_do)

    def start_decoding(self, duty_cycle: float = 1.0, qos: int = QOS_UTILITY) -> None:
        def _do() -> None:
            self.duty_cycle = max(0.0, min(1.0, duty_cycle))
            self.qos = qos
            self._qos_dirty = True
            self._decoding = True
            self.state = "paused" if duty_cycle <= 0 else ("decode" if duty_cycle >= 0.99 else f"paced-{int(duty_cycle*100)}")

        self._call(_do)

    def set_duty_cycle(self, duty_cycle: float) -> float:
        """Immediately change pacing/pause. Returns latency (s) until GPU is synchronized."""
        t0 = time.perf_counter()

        def _do() -> None:
            self.duty_cycle = max(0.0, min(1.0, duty_cycle))
            if self.duty_cycle <= 0.0:
                self.state = "paused"
                mx.synchronize()
            else:
                if self.duty_cycle > 0.0 and self.state == "paused":
                    with self._metrics_lock:
                        self._tok_dts_ms.clear()
                self._decoding = True
                self.state = "decode" if self.duty_cycle >= 0.99 else f"paced-{int(self.duty_cycle*100)}"

        self._call(_do)
        return time.perf_counter() - t0

    def set_qos(self, qos: int) -> None:
        def _do() -> None:
            self.qos = qos
            _libc.pthread_set_qos_class_self_np(qos, 0)
            self._qos_dirty = False

        self._call(_do)

    def clear_cache(self, new_limit_mb: int | None = None) -> float:
        t0 = time.perf_counter()

        def _do() -> None:
            if new_limit_mb is not None:
                self.cache_limit_mb = new_limit_mb
                mx.set_cache_limit(new_limit_mb << 20)
            mx.clear_cache()
            mx.synchronize()

        self._call(_do)
        return time.perf_counter() - t0

    def shrink_kv(self, new_budget: int) -> tuple[float, int, int]:
        t0 = time.perf_counter()

        def _do() -> tuple[int, int]:
            assert self.chat is not None
            old_ctx = self.chat.context
            min_allowed = len(self.chat.sink) + SinkCache.block
            target = max(new_budget, min_allowed)
            self.chat.budget = target
            for c in self.chat.windows:
                c.size = target
                if c.offset > target:
                    c.evict_for_space(0)
            mx.eval([c.state for c in self.chat.windows if c.keys is not None])
            mx.clear_cache()
            mx.synchronize()
            with self._metrics_lock:
                self._last_ctx = self.chat.context
                self._last_kv_mb = self.chat.cache_bytes / 1e6
            return old_ctx, self.chat.context

        old_c, new_c = self._call(_do)
        return time.perf_counter() - t0, old_c, new_c

    def stop_decoding(self) -> float:
        t0 = time.perf_counter()

        def _do() -> None:
            self._decoding = False
            mx.synchronize()
            self.state = "idle"

        self._call(_do)
        return time.perf_counter() - t0

    def unload(self) -> float:
        t0 = time.perf_counter()

        def _do() -> None:
            self._decoding = False
            self._last_logprobs = None
            self.chat = None
            self.model = None
            self.tokenizer = None
            self.state = "unloaded"
            gc.collect()
            mx.clear_cache()
            mx.synchronize()
            with self._metrics_lock:
                self._last_ctx = 0
                self._last_kv_mb = 0.0

        if not self._shutdown.is_set():
            self._call(_do)
        return time.perf_counter() - t0

    def close(self) -> None:
        self.unload()
        self._shutdown.set()
        self._worker.join(timeout=2.0)

    def tok_s(self) -> float:
        now = time.perf_counter()
        cutoff = now - 1.0
        with self._metrics_lock:
            while self._tok_times and self._tok_times[0] < cutoff:
                self._tok_times.pop(0)
            return float(len(self._tok_times))

    def recent_token_ms(self) -> float:
        with self._metrics_lock:
            if not self._tok_dts_ms:
                return 0.0
            vals = sorted(self._tok_dts_ms[-5:])
            return vals[len(vals) // 2]

    def mlx_mem_mb(self) -> tuple[float, float]:
        return mx.get_active_memory() / 1e6, mx.get_cache_memory() / 1e6

    def kv_mb(self) -> float:
        with self._metrics_lock:
            return self._last_kv_mb

    def context_tokens(self) -> int:
        with self._metrics_lock:
            return self._last_ctx
