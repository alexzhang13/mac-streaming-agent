"""Global KV & recurrent-state memory pool across the main StreamingLLM and depth-1 sub-agents.

Conserves total active state memory (`main_state + B * sub_state <= global_pool_bytes`)
on consumer Apple Silicon unified memory using one of five selectable policies:

  - `auto` (default): Hybrid rule derived from Benchmark G:
                    * Fits in headroom (`headroom_slots >= requested_slots`): `cap_parallel` (`0 ms`, zero eviction).
                    * Multi-batch burst (`num_tasks >= spill_min_tasks`) needing more slots: `spill_main`
                      (`~185 ms` NVMe offload unlocks full `B` with 100% bit-exact main KV retention).
                    * Small 1–2 task call with `>= 1` slot headroom: `cap_parallel` (`0 ms`, lowest RAM).
                    * Small 1–2 task call with zero headroom: `evict_main` (`~6 ms` shrink, avoids SSD round-trip).
  - `evict_main`:   Immediately shrink the main SinkCache (`~6 ms`) to carve out room
                    for `B` sub-agents, then restore the main ceiling once sub-agents finish.
  - `cap_parallel`: Keep the main agent's live KV window intact (zero eviction), and instead
                    lower sub-agent batch parallelism `B` to fit remaining headroom.
  - `spill_main`:   Save the main KV cache to SSD (`stream.save()`), free main KV in RAM
                    so sub-agents get 100% of the pool, then restore exact main KV afterward.
  - `unbounded`:    No global enforcement (baseline for measuring RAM savings).

Model-agnostic: measures exact `kv_bytes_per_token` and `fixed_state_bytes` (e.g., Gated
DeltaNet recurrent arrays on Qwen3.5) directly from the live `StreamingLLM` caches.
"""

from __future__ import annotations

import contextlib
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import mlx.core as mx

from core.harness.streaming import SinkCache, StreamingLLM

VALID_POLICIES = ("auto", "evict_main", "cap_parallel", "spill_main", "unbounded")


@dataclass
class PoolReservation:
    """Telemetry returned when reserving global KV/state capacity for sub-agent execution."""

    policy: str
    pool_mb: float
    requested_slots: int
    granted_slots: int
    sub_budget_tokens: int
    main_tokens_before: int
    main_tokens_during: int
    resolved_policy: str = ""
    evicted_tokens: int = 0
    shrink_or_spill_ms: float = 0.0
    restore_ms: float = 0.0
    main_bytes_before: int = 0
    main_bytes_during: int = 0
    est_sub_bytes: int = 0


def estimate_stream_geometry(stream: StreamingLLM) -> tuple[int, int]:
    """Return `(kv_bytes_per_token, fixed_state_bytes)` from a live `StreamingLLM`."""
    kv_per_tok = 0
    for c in stream.windows:
        if hasattr(c, "bytes_per_token") and c.bytes_per_token() > 0:
            kv_per_tok += int(c.bytes_per_token())
        elif c.keys is not None and c.keys.shape[2] > 0:
            # keys + values: shape is (1, n_kv_heads, seq, head_dim)
            kv_per_tok += 2 * int(c.keys.shape[1]) * int(c.keys.shape[3]) * int(c.keys.dtype.size)
    if kv_per_tok == 0:
        # Fallback before first token is fed: 32 KB/tok (Qwen3.5-4B: 8 attn layers * 2 * 4 * 256 * 2B)
        kv_per_tok = max(1, len(stream.windows)) * 4096
    fixed_bytes = sum(int(c.nbytes) for c in stream.cache if not isinstance(c, SinkCache))
    return kv_per_tok, fixed_bytes


class GlobalKVPool:
    """Manages a global byte budget shared between the main `StreamingLLM` and sub-agents."""

    def __init__(
        self,
        *,
        policy: str = "auto",
        pool_mb: float | None = None,
        min_main_window: int = 1024,
        spill_min_tasks: int = 3,
        spill_dir: str | Path | None = None,
    ) -> None:
        if policy not in VALID_POLICIES:
            raise ValueError(f"Unknown KV pool policy {policy!r}; expected one of {VALID_POLICIES}")
        self.policy = policy
        self.pool_mb = pool_mb
        self.min_main_window = max(SinkCache.block, int(min_main_window))
        self.spill_min_tasks = max(2, int(spill_min_tasks))
        self.spill_dir = Path(spill_dir) if spill_dir is not None else None
        self.last_reservation: PoolReservation | None = None

    def _effective_pool_bytes(self, stream: StreamingLLM, kv_per_tok: int, fixed_bytes: int) -> int:
        if self.pool_mb is not None:
            return int(self.pool_mb * (1024**2))
        # Default global pool = main stream's full budget (so sub-agents stay inside main's solo RAM envelope)
        return stream.budget * kv_per_tok + fixed_bytes

    def _resolve_policy(
        self,
        *,
        pool_bytes: int,
        main_bytes_before: int,
        per_slot_bytes: int,
        requested_slots: int,
        num_tasks: int,
    ) -> str:
        if self.policy != "auto":
            return self.policy
        headroom = max(0, pool_bytes - main_bytes_before)
        headroom_slots = headroom // per_slot_bytes
        if headroom_slots >= requested_slots:
            return "cap_parallel"
        spill_slots = min(requested_slots, pool_bytes // per_slot_bytes)
        if num_tasks >= self.spill_min_tasks and spill_slots > headroom_slots and main_bytes_before > 0:
            return "spill_main"
        if headroom_slots >= 1:
            return "cap_parallel"
        return "evict_main"

    @contextlib.contextmanager
    def reserve(
        self,
        stream: StreamingLLM | None,
        *,
        requested_slots: int,
        sub_budget_tokens: int,
        num_tasks: int | None = None,
    ) -> Iterator[PoolReservation]:
        """Reserve global state capacity for `requested_slots` parallel depth-1 sub-agents."""
        requested_slots = max(1, int(requested_slots))
        sub_budget_tokens = max(SinkCache.block, int(sub_budget_tokens))
        n_tasks = max(requested_slots, int(num_tasks)) if num_tasks is not None else requested_slots

        if stream is None or self.policy == "unbounded":
            res = PoolReservation(
                policy=self.policy,
                resolved_policy="unbounded",
                pool_mb=self.pool_mb or 0.0,
                requested_slots=requested_slots,
                granted_slots=requested_slots,
                sub_budget_tokens=sub_budget_tokens,
                main_tokens_before=stream.context if stream is not None else 0,
                main_tokens_during=stream.context if stream is not None else 0,
                main_bytes_before=stream.cache_bytes if stream is not None else 0,
                main_bytes_during=stream.cache_bytes if stream is not None else 0,
            )
            self.last_reservation = res
            yield res
            return

        kv_per_tok, fixed_bytes = estimate_stream_geometry(stream)
        pool_bytes = self._effective_pool_bytes(stream, kv_per_tok, fixed_bytes)
        per_slot_bytes = max(1, fixed_bytes + sub_budget_tokens * kv_per_tok)
        main_tokens_before = stream.context
        main_bytes_before = stream.cache_bytes
        prev_sizes = [c.size for c in stream.windows]
        min_main_tokens = min(stream.budget, len(stream.sink) + self.min_main_window)
        min_main_bytes = min_main_tokens * kv_per_tok + fixed_bytes

        active_policy = self._resolve_policy(
            pool_bytes=pool_bytes,
            main_bytes_before=main_bytes_before,
            per_slot_bytes=per_slot_bytes,
            requested_slots=requested_slots,
            num_tasks=n_tasks,
        )

        res = PoolReservation(
            policy=self.policy,
            resolved_policy=active_policy,
            pool_mb=round(pool_bytes / (1024**2), 1),
            requested_slots=requested_slots,
            granted_slots=requested_slots,
            sub_budget_tokens=sub_budget_tokens,
            main_tokens_before=main_tokens_before,
            main_tokens_during=main_tokens_before,
            main_bytes_before=main_bytes_before,
            main_bytes_during=main_bytes_before,
        )

        spill_file: Path | None = None
        tmp_ctx = None

        if active_policy == "cap_parallel":
            headroom = max(0, pool_bytes - main_bytes_before)
            res.granted_slots = max(1, min(requested_slots, headroom // per_slot_bytes))
            res.est_sub_bytes = res.granted_slots * per_slot_bytes
            self.last_reservation = res
            try:
                yield res
            finally:
                mx.clear_cache()
            return

        if active_policy == "evict_main":
            max_slots_under_floor = max(1, (max(0, pool_bytes - min_main_bytes)) // per_slot_bytes)
            granted = max(1, min(requested_slots, max_slots_under_floor))
            sub_bytes = granted * per_slot_bytes
            avail_main_kv = max(min_main_tokens * kv_per_tok, pool_bytes - sub_bytes - fixed_bytes)
            target_tokens = min(stream.budget, max(min_main_tokens, avail_main_kv // max(1, kv_per_tok)))

            t0 = time.perf_counter()
            evicted = stream.set_window_size(target_tokens)
            mx.clear_cache()
            res.shrink_or_spill_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            res.granted_slots = granted
            res.evicted_tokens = evicted
            res.main_tokens_during = stream.context
            res.main_bytes_during = stream.cache_bytes
            res.est_sub_bytes = sub_bytes
            self.last_reservation = res
            try:
                yield res
            finally:
                t1 = time.perf_counter()
                mx.clear_cache()
                for c, sz in zip(stream.windows, prev_sizes):
                    c.size = sz
                res.restore_ms = round((time.perf_counter() - t1) * 1000.0, 2)
            return

        if active_policy == "spill_main":
            granted = max(1, min(requested_slots, pool_bytes // per_slot_bytes))
            t0 = time.perf_counter()
            if self.spill_dir is not None:
                self.spill_dir.mkdir(parents=True, exist_ok=True)
                spill_file = self.spill_dir / f"main_kv_spill_{int(time.time() * 1000)}.safetensors"
            else:
                tmp_ctx = tempfile.TemporaryDirectory()
                spill_file = Path(tmp_ctx.name) / "main_kv_spill.safetensors"

            stream.save(spill_file, tag="kv_pool_spill")
            # Drop main KV + recurrent tensors from RAM so sub-agents get 100% of the memory pool
            for c in stream.cache:
                if isinstance(c, SinkCache):
                    c.drop_storage()
                elif hasattr(c, "cache"):
                    c.cache = [None] * len(c.cache)
            mx.clear_cache()

            res.shrink_or_spill_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            res.granted_slots = granted
            res.main_tokens_during = 0
            res.main_bytes_during = stream.cache_bytes
            res.est_sub_bytes = granted * per_slot_bytes
            self.last_reservation = res
            try:
                yield res
            finally:
                t1 = time.perf_counter()
                mx.clear_cache()
                if spill_file is not None and spill_file.exists():
                    stream.restore(spill_file, tag="kv_pool_spill")
                    for c, sz in zip(stream.windows, prev_sizes):
                        c.size = sz
                    spill_file.unlink(missing_ok=True)
                if tmp_ctx is not None:
                    tmp_ctx.cleanup()
                res.restore_ms = round((time.perf_counter() - t1) * 1000.0, 2)
            return
