"""StreamingLLM: an always-on token stream over a pre-allocated fixed-size Ring KV cache.

The harness keeps the true history, every token the model has seen. The model attends to
the compact system prompt + tools (the attention sink) plus the most recent window, both
packed inside a SINGLE pre-allocated fixed-size ring buffer of exact capacity `budget`
(specialized at compile time for 8K = 8192, 16K = 16384, and 32K = 32768 tokens).

Key properties of `RingSinkCache`:
  - Fixed pre-allocated buffer: `[0, keep)` holds the permanent sink; `[keep, budget)` is
    a circular ring for the sliding window. Total allocated slots == `budget` (zero growth,
    zero reallocation, peak RAM == steady-state RAM).
  - Unrotated K storage + on-the-fly NeoX partial RoPE: eviction is O(1) pointer arithmetic
    (`0.000 ms`, `0 B` copied, zero RoPE drift or re-rotation stalls).
  - Compile-time specialized Metal Ring FlashAttention (`core/harness/ring_attention.py`)
    for `budget in {8192, 16384, 32768}` in `bf16` (lossless), `q8` (1.94x less KV RAM &
    DRAM traffic), or `q4` (3.56x less KV RAM & DRAM traffic).
  - Tracks exact per-step and cumulative KV unified-memory data movement (reads, writes,
    and eviction copies).

Legacy `SinkCache` (dynamic copy+re-RoPE) is retained for direct unit tests and A/B
benchmarking against `RingSinkCache`.
"""

from __future__ import annotations

import json
import os
import time
from typing import Literal

import mlx.core as mx
from mlx_lm.models.cache import KVCache, make_prompt_cache
from mlx_lm.sample_utils import make_sampler

from core.harness.ring_attention import (
    QWEN35_HEAD_DIM,
    QWEN35_HKV,
    QWEN35_HQ,
    QWEN35_ROTARY_DIM,
    SPECIALIZED_BUDGET_SPLITS,
    KVMode,
    get_ring_write_kernel,
    ring_flash_decode,
    ring_fused_decode,
)
from core.harness.ring_prefill import nax_available, ring_prefill_attention

# Fused M5 neural-accelerator chunk-prefill attention over the ring (see core/harness/ring_prefill.py).
# TINYJARVIS_NAX_PREFILL=0 (old name MACJARVIS_NAX_PREFILL also accepted) forces the materializing fallback everywhere.
NAX_PREFILL_ENABLED = os.environ.get("TINYJARVIS_NAX_PREFILL", os.environ.get("MACJARVIS_NAX_PREFILL", "1")) != "0" and nax_available()


def _dequantize_q8_sym(q: mx.array, s: mx.array) -> mx.array:
    b, h, t, d = q.shape
    return (q.reshape(b, h, t, d // 64, 64).astype(mx.float32) * s.astype(mx.float32)[..., None]).reshape(b, h, t, d).astype(mx.bfloat16)


def _quantize_q8_sym(x: mx.array) -> tuple[mx.array, mx.array]:
    b, h, t, d = x.shape
    xg = x.reshape(b, h, t, d // 64, 64).astype(mx.float32)
    scales = mx.maximum(mx.max(mx.abs(xg), axis=-1) / 127.0, 1e-8)
    q = mx.round(mx.clip(xg / scales[..., None], -127.0, 127.0)).astype(mx.int8).reshape(b, h, t, d)
    return q, scales.astype(mx.bfloat16)


class SinkCache:
    """Legacy growing/copying KV cache for one attention layer (kept for tests & A/B baseline).

    The first `keep` entries are permanent. The rest is a window of recent tokens,
    evicted oldest-first. `rope` is the layer's rotary embedding: keys arrive already
    rotated to their position, so when entries are evicted the keys behind them are
    rotated back to the positions they move to.
    """

    block = 256  # grow and evict this many entries at a time, so a token is one in-place write

    def __init__(self, keep: int, size: int, rope):
        self.keep, self.size, self.rope = keep, size, rope
        self.keys = self.values = None
        self.offset = 0  # entries in use; the model reads this as the position of the next token
        self.last_read_bytes = 0
        self.last_write_bytes = 0
        self.last_evict_bytes = 0
        self.total_read_bytes = 0
        self.total_write_bytes = 0
        self.total_evict_bytes = 0

    def evict_for_space(self, n: int):
        """Evict the oldest of the window so n more entries fit. Call before the model runs."""
        self.last_evict_bytes = 0
        over = self.offset + n - self.size
        if over <= 0:
            return
        drop = min(-(-over // self.block) * self.block, self.offset - self.keep)
        if drop < over:
            raise ValueError(f"{n} tokens do not fit: size {self.size}, {self.keep} kept")
        keys, values = self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        # Shift each key as its own one-token sequence, from a contiguous copy. In MLX 0.32.5,
        # mx.fast.rope is wrong for a negative offset on a longer sequence and for a sliced input.
        window = mx.contiguous(keys[..., self.keep + drop :, :])
        moved = self.rope(mx.expand_dims(window, 3), offset=-drop).squeeze(3)
        self.keys = mx.concatenate([keys[..., : self.keep, :], moved], axis=2)
        self.values = mx.concatenate([values[..., : self.keep, :], values[..., self.keep + drop :, :]], axis=2)
        surviving = self.offset - drop
        bytes_per_tok = 2 * int(keys.shape[1]) * int(keys.shape[3]) * int(keys.dtype.size)
        # Copy + RoPE reads old surviving K/V and writes new contiguous K/V (+ intermediate window copy)
        evict_bytes = surviving * bytes_per_tok * 2 + (surviving - self.keep) * (bytes_per_tok // 2) * 2
        self.last_evict_bytes = evict_bytes
        self.total_evict_bytes += evict_bytes
        self.offset -= drop

    def update_and_fetch(self, keys, values):
        n = keys.shape[2]
        if self.offset + n > self.size:
            raise ValueError("The cache is full. Call evict_for_space before running the model.")
        if self.keys is None or self.offset + n > self.keys.shape[2]:
            self.keys, self.values = self._grow(self.keys, keys), self._grow(self.values, values)
        self.keys[..., self.offset : self.offset + n, :] = keys
        self.values[..., self.offset : self.offset + n, :] = values
        self.offset += n
        bytes_per_tok = 2 * int(keys.shape[1]) * int(keys.shape[3]) * int(keys.dtype.size)
        self.last_write_bytes = n * bytes_per_tok
        self.last_read_bytes = self.offset * bytes_per_tok
        self.total_write_bytes += self.last_write_bytes
        self.total_read_bytes += self.last_read_bytes
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def _grow(self, old, new):
        capacity = min(self.size, -(-(self.offset + new.shape[2]) // self.block) * self.block)
        spare = mx.zeros((*new.shape[:2], capacity - self.offset, new.shape[3]), new.dtype)
        return spare if old is None else mx.concatenate([old[..., : self.offset, :], spare], axis=2)

    def drop_storage(self):
        self.keys = self.values = None
        self.offset = 0

    @property
    def state(self):
        return self.keys, self.values

    @property
    def nbytes(self):
        return 0 if self.keys is None else self.keys.nbytes + self.values.nbytes


class RingSinkCache(SinkCache):
    """Pre-allocated fixed-size Ring-Buffer KV cache with O(1) eviction and custom Metal FlashAttention.

    Physical layout of the pre-allocated `capacity`-slot buffer (`capacity == budget`):
      - `[0, keep)`          : permanent attention sink (compact system prompt + tools)
      - `[keep, capacity)`   : circular sliding window (`win_cap = capacity - keep`)

    Keys are stored UNROTATED; relative NeoX partial RoPE is applied on the fly during
    attention. Eviction (`evict_for_space`) only advances `ring_start` and decrements
    `offset`: 0.000 ms, 0 B copied, zero RoPE re-rotation, and zero peak-RAM spikes.
    """

    def __init__(
        self,
        keep: int,
        size: int,
        rope,
        *,
        n_kv_heads: int | None = None,
        head_dim: int | None = None,
        dtype: mx.Dtype = mx.bfloat16,
        kv_mode: KVMode = "bf16",
        preallocate: bool = True,
        use_custom_kernels: bool = True,
    ):
        super().__init__(keep, size, rope)
        if kv_mode not in ("bf16", "q8", "q4"):
            raise ValueError(f"Unsupported kv_mode={kv_mode!r}; expected 'bf16', 'q8', or 'q4'")
        self.capacity = int(size)
        self.size = int(size)  # active logical ceiling (<= capacity; can shrink in O(1) for TRIM_MEMORY)
        self.kv_mode: KVMode = kv_mode
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.use_custom_kernels = bool(use_custom_kernels)
        self.use_nax_prefill = bool(use_custom_kernels)
        self.ring_start = keep
        self.write_pos = 0
        self.last_write_dep: mx.array | None = None

        # Storage arrays: BF16 uses (self.keys, self.values); Q8 uses (k_q, k_s, v_q, v_s);
        # Q4 uses (k_q, k_s, k_b, v_q, v_s, v_b).
        self.k_q = self.k_s = self.k_b = None
        self.v_q = self.v_s = self.v_b = None

        if preallocate and n_kv_heads is not None and head_dim is not None:
            self._allocate(n_kv_heads, head_dim, dtype)

    @property
    def win_cap(self) -> int:
        return self.capacity - self.keep

    @property
    def uses_specialized_metal(self) -> bool:
        """True when this layer matches our compile-time 8K/16K/32K Metal FlashAttention kernels."""
        if not self.use_custom_kernels:
            return False
        rope_dims = getattr(self.rope, "dims", None)
        return (
            self.capacity in SPECIALIZED_BUDGET_SPLITS
            and self.n_kv_heads == QWEN35_HKV
            and self.head_dim == QWEN35_HEAD_DIM
            and self.dtype == mx.bfloat16
            and (rope_dims is None or rope_dims == QWEN35_ROTARY_DIM)
        )

    def _allocate(self, n_kv_heads: int, head_dim: int, dtype: mx.Dtype) -> None:
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        cap = self.capacity
        # Only use quantized ring storage when head_dim is a multiple of 64 (group_size=64)
        eff_mode: KVMode = self.kv_mode if (head_dim % 64 == 0) else "bf16"
        self.kv_mode = eff_mode

        if eff_mode == "bf16":
            self.keys = mx.zeros((1, n_kv_heads, cap, head_dim), dtype=dtype)
            self.values = mx.zeros((1, n_kv_heads, cap, head_dim), dtype=dtype)
            self.k_q = self.k_s = self.k_b = self.v_q = self.v_s = self.v_b = None
            mx.eval(self.keys, self.values)
        elif eff_mode == "q8":
            n_grp = head_dim // 64
            self.keys = self.values = None
            self.k_q = mx.zeros((1, n_kv_heads, cap, head_dim), dtype=mx.int8)
            self.k_s = mx.zeros((1, n_kv_heads, cap, n_grp), dtype=mx.bfloat16)
            self.v_q = mx.zeros((1, n_kv_heads, cap, head_dim), dtype=mx.int8)
            self.v_s = mx.zeros((1, n_kv_heads, cap, n_grp), dtype=mx.bfloat16)
            self.k_b = self.v_b = None
            mx.eval(self.k_q, self.k_s, self.v_q, self.v_s)
        else:  # q4
            n_grp = head_dim // 64
            self.keys = self.values = None
            self.k_q = mx.zeros((1, n_kv_heads, cap, head_dim // 8), dtype=mx.uint32)
            self.k_s = mx.zeros((1, n_kv_heads, cap, n_grp), dtype=mx.bfloat16)
            self.k_b = mx.zeros((1, n_kv_heads, cap, n_grp), dtype=mx.bfloat16)
            self.v_q = mx.zeros((1, n_kv_heads, cap, head_dim // 8), dtype=mx.uint32)
            self.v_s = mx.zeros((1, n_kv_heads, cap, n_grp), dtype=mx.bfloat16)
            self.v_b = mx.zeros((1, n_kv_heads, cap, n_grp), dtype=mx.bfloat16)
            mx.eval(self.k_q, self.k_s, self.k_b, self.v_q, self.v_s, self.v_b)

    def _kv_buffers(self) -> tuple[mx.array, ...]:
        if self.kv_mode == "bf16":
            return (self.keys, self.values)
        if self.kv_mode == "q8":
            return (self.k_q, self.k_s, self.v_q, self.v_s)
        return (self.k_q, self.k_s, self.k_b, self.v_q, self.v_s, self.v_b)

    def _has_storage(self) -> bool:
        return (self.keys is not None) if self.kv_mode == "bf16" else (self.k_q is not None)

    def bytes_per_token(self) -> int:
        if self.n_kv_heads is None or self.head_dim is None:
            return 0
        h, d = self.n_kv_heads, self.head_dim
        if self.kv_mode == "bf16":
            return 2 * h * d * int(self.dtype.size)
        if self.kv_mode == "q8":
            return 2 * h * (d + (d // 64) * 2)
        return 2 * h * (d // 2 + (d // 64) * 4)

    def evict_for_space(self, n: int):
        """O(1) zero-copy ring eviction: advances `ring_start` with 0 B moved and 0 ms stall."""
        self.last_evict_bytes = 0
        eff_limit = min(self.size, self.capacity)
        over = self.offset + n - eff_limit
        if over <= 0:
            return
        avail_window = self.offset - self.keep
        if over > avail_window or n > eff_limit - self.keep:
            raise ValueError(f"{n} tokens do not fit: size {eff_limit}, {self.keep} kept")
        if self.win_cap <= 0:
            raise ValueError(f"ring has no window capacity: capacity {self.capacity}, keep {self.keep}")
        self.ring_start = self.keep + ((self.ring_start - self.keep + over) % self.win_cap)
        self.offset -= over

    def append_unrotated(self, keys: mx.array, values: mx.array) -> None:
        """Write `n` incoming UNROTATED (K, V) tokens into the pre-allocated ring buffer."""
        n = int(keys.shape[2])
        eff_limit = min(self.size, self.capacity)
        if self.offset + n > eff_limit:
            raise ValueError("The cache is full. Call evict_for_space before running the model.")
        if not self._has_storage():
            self._allocate(int(keys.shape[1]), int(keys.shape[3]), keys.dtype)

        wpos = self.write_pos
        if self.uses_specialized_metal and keys.dtype == mx.bfloat16:
            # Flush any prior un-evaluated in-place write so two back-to-back appends never drop a write
            if self.last_write_dep is not None:
                mx.eval(self.last_write_dep)
                self.last_write_dep = None
            # Zero-copy in-place Metal kernel (handles wrap + online Q8/Q4 quantize with 0 extra RAM!)
            wk = get_ring_write_kernel(self.kv_mode)
            wparams = mx.array([self.keep, self.capacity, wpos, n], dtype=mx.int32)
            self.last_write_dep = wk(
                inputs=[*self._kv_buffers(), mx.contiguous(keys), mx.contiguous(values), wparams],
                grid=(32, n, QWEN35_HKV),
                threadgroup=(32, 1, 1),
                output_shapes=[(1,)],
                output_dtypes=[mx.int32],
            )[0]
        else:
            # Generic fallback for tiny test models or non-8K/16K/32K budgets
            self._write_generic(keys, values, wpos, n)
            self.last_write_dep = None

        # Advance write cursor and logical length
        if self.offset + n <= self.keep:
            self.write_pos = self.offset + n
        elif self.offset < self.keep:
            win_written = (self.offset + n) - self.keep
            self.ring_start = self.keep
            self.write_pos = self.keep + (win_written % self.win_cap)
        else:
            self.write_pos = self.keep + (((self.write_pos - self.keep) + n) % self.win_cap)
        self.offset += n

        bpt = self.bytes_per_token()
        self.last_write_bytes = n * bpt
        self.total_write_bytes += self.last_write_bytes

    def _write_generic(self, keys: mx.array, values: mx.array, wpos: int, n: int) -> None:
        # Compute physical slot indices for each of the n tokens (handles sink->window and wrap)
        slots: list[int] = []
        for t in range(n):
            if wpos + t < self.keep:
                slots.append(wpos + t)
            elif wpos < self.keep:
                slots.append(self.keep + (((wpos + t) - self.keep) % self.win_cap))
            else:
                slots.append(self.keep + (((wpos - self.keep) + t) % self.win_cap))

        # Write contiguous runs cleanly
        run_start = 0
        while run_start < n:
            run_end = run_start + 1
            while run_end < n and slots[run_end] == slots[run_end - 1] + 1:
                run_end += 1
            p0, p1 = slots[run_start], slots[run_end - 1] + 1
            ks = keys[:, :, run_start:run_end, :]
            vs = values[:, :, run_start:run_end, :]
            if self.kv_mode == "bf16":
                self.keys[:, :, p0:p1, :] = ks
                self.values[:, :, p0:p1, :] = vs
            elif self.kv_mode == "q8":
                kq, ksc = _quantize_q8_sym(ks)
                vq, vsc = _quantize_q8_sym(vs)
                self.k_q[:, :, p0:p1, :] = kq
                self.k_s[:, :, p0:p1, :] = ksc
                self.v_q[:, :, p0:p1, :] = vq
                self.v_s[:, :, p0:p1, :] = vsc
            else:
                kq, ksc, kb = mx.quantize(ks, group_size=64, bits=4, mode="affine")
                vq, vsc, vb = mx.quantize(vs, group_size=64, bits=4, mode="affine")
                self.k_q[:, :, p0:p1, :] = kq
                self.k_s[:, :, p0:p1, :] = ksc
                self.k_b[:, :, p0:p1, :] = kb
                self.v_q[:, :, p0:p1, :] = vq
                self.v_s[:, :, p0:p1, :] = vsc
                self.v_b[:, :, p0:p1, :] = vb
            run_start = run_end

    def _logical_segments(self) -> list[tuple[int, int]]:
        """Physical `[start, end)` segments in logical order `[0..offset)`."""
        length = self.offset
        if length <= 0:
            return []
        segs: list[tuple[int, int]] = []
        seg0_end = min(length, self.keep)
        if seg0_end > 0:
            segs.append((0, seg0_end))
        win_len = max(0, length - self.keep)
        if win_len > 0:
            seg1_len = min(win_len, self.capacity - self.ring_start)
            if seg1_len > 0:
                segs.append((self.ring_start, self.ring_start + seg1_len))
            seg2_len = win_len - seg1_len
            if seg2_len > 0:
                segs.append((self.keep, self.keep + seg2_len))
        return segs

    def export_logical(self) -> tuple[mx.array, mx.array]:
        """Materialize logical unrotated `(keys, values)` of shape `(1, H_kv, offset, D)`."""
        segs = self._logical_segments()
        if not segs:
            return mx.zeros((1, self.n_kv_heads or 1, 0, self.head_dim or 1), dtype=self.dtype), mx.zeros(
                (1, self.n_kv_heads or 1, 0, self.head_dim or 1), dtype=self.dtype
            )

        def _slice_bf16(a0: int, a1: int) -> tuple[mx.array, mx.array]:
            if self.kv_mode == "bf16":
                return self.keys[:, :, a0:a1, :], self.values[:, :, a0:a1, :]
            if self.kv_mode == "q8":
                return (
                    _dequantize_q8_sym(self.k_q[:, :, a0:a1, :], self.k_s[:, :, a0:a1, :]),
                    _dequantize_q8_sym(self.v_q[:, :, a0:a1, :], self.v_s[:, :, a0:a1, :]),
                )
            return (
                mx.dequantize(
                    self.k_q[:, :, a0:a1, :],
                    self.k_s[:, :, a0:a1, :],
                    self.k_b[:, :, a0:a1, :],
                    group_size=64,
                    bits=4,
                    mode="affine",
                ).astype(mx.bfloat16),
                mx.dequantize(
                    self.v_q[:, :, a0:a1, :],
                    self.v_s[:, :, a0:a1, :],
                    self.v_b[:, :, a0:a1, :],
                    group_size=64,
                    bits=4,
                    mode="affine",
                ).astype(mx.bfloat16),
            )

        if len(segs) == 1:
            return _slice_bf16(*segs[0])
        parts = [_slice_bf16(a, b) for a, b in segs]
        return mx.concatenate([p[0] for p in parts], axis=2), mx.concatenate([p[1] for p in parts], axis=2)

    def load_logical(self, keys: mx.array, values: mx.array) -> None:
        """Restore logical unrotated `(keys, values)` into slots `[0, len)` of the pre-allocated ring."""
        n = int(keys.shape[2])
        if n > self.capacity:
            raise ValueError(f"Cannot restore {n} tokens into capacity {self.capacity}")
        if not self._has_storage():
            self._allocate(int(keys.shape[1]), int(keys.shape[3]), keys.dtype)
        self.offset = 0
        self.ring_start = self.keep
        self.write_pos = 0
        self.last_write_dep = None
        if n > 0:
            self.append_unrotated(keys, values)
            if self.last_write_dep is not None:
                mx.eval(self.last_write_dep)
                self.last_write_dep = None

    def attend(self, q_rot: mx.array, scale: float, mask: mx.array | str | None = None) -> mx.array:
        """Compute attention output over the ring buffer (specialized Metal for L==1 at 8K/16K/32K)."""
        q_len = int(q_rot.shape[2])
        bpt = self.bytes_per_token()
        self.last_read_bytes = self.offset * bpt
        self.total_read_bytes += self.last_read_bytes

        if (
            q_len == 1
            and q_rot.shape[0] == 1
            and q_rot.shape[1] == QWEN35_HQ
            and q_rot.dtype == mx.bfloat16
            and self.uses_specialized_metal
        ):
            rope_base = float(getattr(self.rope, "base", 1e7))
            dep = self.last_write_dep
            self.last_write_dep = None
            return ring_flash_decode(
                mx.contiguous(q_rot),
                self._kv_buffers(),
                kv_mode=self.kv_mode,
                budget=self.capacity,
                keep=self.keep,
                ring_start=self.ring_start,
                length=self.offset,
                scale=scale,
                rope_base=rope_base,
                write_dep=dep,
            )

        # Chunk prefill (L > 1) on M5+ GPUs: fused neural-accelerator kernel that reads the ring in
        # place (no materialized logical K/V, no re-RoPE copy, no CPU sync on the ring write).
        if (
            q_len > 1
            and NAX_PREFILL_ENABLED
            and self.use_nax_prefill
            and (mask is None or (isinstance(mask, str) and mask == "causal"))
            and self.kv_mode in ("bf16", "q8", "q4")
            and q_rot.shape[0] == 1
            and q_rot.shape[1] == QWEN35_HQ
            and q_rot.dtype == mx.bfloat16
            and self.n_kv_heads == QWEN35_HKV
            and self.head_dim == QWEN35_HEAD_DIM
            and self.dtype == mx.bfloat16
            and getattr(self.rope, "dims", QWEN35_ROTARY_DIM) == QWEN35_ROTARY_DIM
            and not getattr(self.rope, "traditional", False)
        ):
            dep = self.last_write_dep
            self.last_write_dep = None
            out = ring_prefill_attention(
                q_rot,
                self._kv_buffers(),
                kv_mode=self.kv_mode,
                keep=self.keep,
                capacity=self.capacity,
                ring_start=self.ring_start,
                length=self.offset,
                scale=scale,
                rope_base=float(getattr(self.rope, "base", 1e7)),
                dep=dep,
            )
            return out.transpose(0, 2, 1, 3)  # [1, HQ, L, D] view; the caller's transpose back is free

        # Chunk prefill fallback (pre-M5 GPU, explicit mask, or tiny test model):
        # materialize the logical view and apply RoPE on the fly.
        if self.last_write_dep is not None:
            mx.eval(self.last_write_dep)
            self.last_write_dep = None
        k_unrot, v_log = self.export_logical()
        k_rot = self.rope(k_unrot, offset=0)
        return mx.fast.scaled_dot_product_attention(q_rot, k_rot, v_log, scale=scale, mask=mask)

    def append_and_attend_fused(
        self,
        q_proj_out: mx.array,
        k_raw: mx.array,
        v_raw: mx.array,
        q_norm_w: mx.array,
        k_norm_w: mx.array,
        *,
        scale: float,
        eps: float = 1e-6,
    ) -> mx.array:
        """Fused Ring-FA v3 single-token decode: norm + RoPE + in-place write + attend + sigmoid(gate).

        Collapses 12 ops/layer into 2 Metal dispatches with 0 copies and 0 extra KV allocations.
        """
        eff_limit = min(self.size, self.capacity)
        if self.offset + 1 > eff_limit:
            raise ValueError("The cache is full. Call evict_for_space before running the model.")
        if not self._has_storage():
            self._allocate(QWEN35_HKV, QWEN35_HEAD_DIM, mx.bfloat16)
        if self.last_write_dep is not None:
            mx.eval(self.last_write_dep)
            self.last_write_dep = None

        wpos = self.write_pos
        old_ring_start = self.ring_start
        # Advance ring cursor and logical length identically to append_unrotated(n=1)
        if self.offset + 1 <= self.keep:
            self.write_pos = self.offset + 1
            if self.offset + 1 == self.keep:
                self.ring_start = self.keep
        elif self.offset < self.keep:
            self.ring_start = self.keep
            self.write_pos = self.keep + (((self.offset + 1) - self.keep) % self.win_cap)
        else:
            self.write_pos = self.keep + (((self.write_pos - self.keep) + 1) % self.win_cap)
        self.offset += 1

        bpt = self.bytes_per_token()
        self.last_write_bytes = bpt
        self.total_write_bytes += bpt
        self.last_read_bytes = self.offset * bpt
        self.total_read_bytes += self.last_read_bytes

        rope_base = float(getattr(self.rope, "base", 1e7))
        step_params = getattr(self, "_step_params", None)
        self._step_params = None
        return ring_fused_decode(
            q_proj_out,
            k_raw,
            v_raw,
            q_norm_w,
            k_norm_w,
            self._kv_buffers(),
            kv_mode=self.kv_mode,
            budget=self.capacity,
            keep=self.keep,
            ring_start=old_ring_start,
            length=self.offset,
            wpos=wpos,
            scale=scale,
            eps=eps,
            rope_base=rope_base,
            params_arr=step_params,
        )

    def drop_storage(self):
        self.keys = self.values = None
        self.k_q = self.k_s = self.k_b = None
        self.v_q = self.v_s = self.v_b = None
        self.last_write_dep = None
        self.offset = 0
        self.ring_start = self.keep
        self.write_pos = 0

    @property
    def state(self):
        bufs = [a for a in self._kv_buffers() if a is not None]
        if self.last_write_dep is not None:
            bufs.append(self.last_write_dep)
        return tuple(bufs)

    @property
    def nbytes(self) -> int:
        return sum(int(a.nbytes) for a in self._kv_buffers() if a is not None)


def install_ring_attention(model) -> None:
    """Idempotently enable `RingSinkCache` unrotated-K + specialized Ring FlashAttention on `model`.

    Non-`RingSinkCache` calls (`KVCache`, legacy `SinkCache`, or `None`) delegate verbatim to
    the original attention `__call__` with zero behavioral change.
    """
    for layer in getattr(model, "layers", ()):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        cls = type(attn)
        if getattr(cls, "_tinyjarvis_ring_patched", False):
            continue
        orig_call = cls.__call__

        def _ring_call(self, x: mx.array, mask=None, cache=None):
            if not isinstance(cache, RingSinkCache):
                return orig_call(self, x, mask=mask, cache=cache)
            B, L, _ = x.shape
            q_proj_output = self.q_proj(x)
            keys, values = self.k_proj(x), self.v_proj(x)

            # Fused Ring-FA v3 fast path for L==1 decode on fixed 8K/16K/32K budgets:
            # 2 Metal kernels total (q_norm+RoPE+k_norm+ring_write+FA -> reduce+sigmoid(gate)).
            if (
                B == 1
                and L == 1
                and cache.uses_specialized_metal
                and q_proj_output.dtype == mx.bfloat16
                and self.num_attention_heads == QWEN35_HQ
                and self.num_key_value_heads == QWEN35_HKV
                and self.head_dim == QWEN35_HEAD_DIM
                and self.q_norm.weight.dtype == mx.bfloat16
                and self.k_norm.weight.dtype == mx.bfloat16
            ):
                gated_out = cache.append_and_attend_fused(
                    q_proj_output,
                    keys,
                    values,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    scale=self.scale,
                    eps=float(getattr(self.q_norm, "eps", 1e-6)),
                )
                return self.o_proj(gated_out)

            queries, gate = mx.split(
                q_proj_output.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1
            )
            gate = gate.reshape(B, L, -1)

            queries = self.q_norm(queries).transpose(0, 2, 1, 3)
            keys = self.k_norm(keys.reshape(B, L, self.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
            values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)

            # Rotate ONLY queries; store UNROTATED keys in the pre-allocated ring buffer!
            queries = self.rope(queries, offset=cache.offset)
            cache.append_unrotated(keys, values)
            output = cache.attend(queries, scale=self.scale, mask=mask)
            output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
            return self.o_proj(output * mx.sigmoid(gate))

        cls.__call__ = _ring_call
        cls._tinyjarvis_ring_patched = True


def _infer_layer_kv_shape(layer) -> tuple[int | None, int | None, mx.Dtype]:
    attn = getattr(layer, "self_attn", None)
    if attn is None:
        return None, None, mx.bfloat16
    n_kv = getattr(attn, "num_key_value_heads", None)
    hd = getattr(attn, "head_dim", None)
    if hd is None and hasattr(attn, "k_proj") and n_kv:
        w = getattr(attn.k_proj, "weight", None)
        if w is not None:
            hd = int(w.shape[0]) // int(n_kv)
    # Infer activation dtype from q_norm/k_norm weight (survives 4-bit weight quantization!)
    dtype = mx.bfloat16
    for norm_name in ("q_norm", "k_norm"):
        norm = getattr(attn, norm_name, None)
        w = getattr(norm, "weight", None) if norm is not None else None
        if w is not None and w.dtype in (mx.bfloat16, mx.float16, mx.float32):
            dtype = w.dtype
            break
    return n_kv, hd, dtype


class StreamingLLM:
    """A chatbot over one endless token stream (text + optional explicit vision)."""

    def __init__(
        self,
        model,
        tokenizer,
        system_prompt: str,
        budget: int = 8192,
        sampler=None,
        tools=None,
        *,
        vision=None,
        vision_max_pixels: int = 245_760,
        kv_mode: KVMode = "bf16",
        use_ring: bool = True,
        use_custom_kernels: bool = True,
        speculative: bool | None = None,
        sampling: dict | None = None,
        draft_model=None,
    ):
        self.model, self.tokenizer, self.budget = model, tokenizer, int(budget)
        # `sampling` (temp/top_p/top_k) builds the sampler and tells speculative decoding the exact target
        # distribution; a custom `sampler` callable cannot be speculated over without it.
        if sampler is not None and speculative and sampling is None:
            raise ValueError("speculative=True with a custom sampler needs `sampling` (temp/top_p/top_k)")
        self.sampling = dict(sampling) if sampling is not None else {"temp": 0.7, "top_p": 0.8, "top_k": 20}
        # Speculative decoding (speculative.py) is lossless, so it is on by default wherever it is exact: a ring
        # cache and a sampler whose distribution we know (built from `sampling`). None = that automatic choice;
        # a custom `sampler` without `sampling` turns it off silently unless speculative=True was asked for.
        self._speculative_requested = speculative
        self._spec = None
        self.speculative = False  # the sampler setter reads this; the real value is set just below
        self.sampler = sampler or make_sampler(**self.sampling)
        if speculative is None:
            speculative = sampler is None or sampling is not None
        self.speculative = bool(speculative) and use_ring
        self.draft_model = draft_model  # optional small same-tokenizer model for speculation on free text
        self._draft = None
        self.pace = None  # called with the token count after every model step; it can sleep, or raise to stop
        self.vision = vision if vision is not None else getattr(model, "vision_tower", None)
        self.vision_max_pixels = vision_max_pixels
        self.kv_mode: KVMode = kv_mode
        self.use_ring = use_ring
        self.use_custom_kernels = bool(use_custom_kernels)

        tok_ids = getattr(model, "vision_token_ids", None) or {}
        self.vision_start_id = int(tok_ids.get("vision_start_token_id", self._special_id("<|vision_start|>", 248053)))
        self.vision_end_id = int(tok_ids.get("vision_end_token_id", self._special_id("<|vision_end|>", 248054)))
        self.image_token_id = int(tok_ids.get("image_token_id", self._special_id("<|image_pad|>", 248056)))

        # Split the chat template into the pieces we append to the stream.
        system = {"role": "system", "content": system_prompt}
        user = {"role": "user", "content": "x"}
        with_system, without = self._render([system, user], tools=tools), self._render([user])
        if not with_system.endswith(without):
            raise ValueError("The chat template does not put the system prompt first.")
        self.sink = self._encode(with_system[: -len(without)])  # compact system prompt + tools (INSIDE `budget`)
        turn = self._render([user], generate=False)
        if not without.startswith(turn):
            raise ValueError("The chat template does not end a user turn before the reply starts.")
        self.user_open, _, self.user_close = turn.rpartition("x")  # what wraps a user turn
        self.opener = self._encode(without[len(turn) :])  # what starts an assistant turn
        closed = self._render([user, {"role": "assistant", "content": "REPLY"}], generate=False)
        self.closer = self._encode(closed.rpartition("REPLY")[2])  # what ends an assistant turn
        if self.budget < len(self.sink) + 2 * SinkCache.block:
            raise ValueError(f"budget {self.budget} is too small for a {len(self.sink)}-token system prompt")
        if self.use_ring:
            install_ring_attention(self.model)
        self.reset()

    @property
    def has_vision(self) -> bool:
        return self.vision is not None

    def reset(self):
        """Start a new stream with a pre-allocated `budget`-slot ring buffer (sink + window inside `budget`)."""
        self.tokens = []  # the true history: every token the model has seen
        self.pending = list(self.sink)  # tokens to feed before the next user turn
        self.fed = 0  # total tokens ever fed through the model (not decremented by rollback)
        self._spec = None  # speculative decoder state (n-gram index) is per stream
        if getattr(self, "_draft", None) is not None:
            self._draft.reset()
        caches = []
        for layer, c in zip(self.model.layers, make_prompt_cache(self.model)):
            if isinstance(c, KVCache):
                if self.use_ring:
                    n_kv, hd, dtype = _infer_layer_kv_shape(layer)
                    caches.append(
                        RingSinkCache(
                            len(self.sink),
                            self.budget,
                            layer.self_attn.rope,
                            n_kv_heads=n_kv,
                            head_dim=hd,
                            dtype=dtype,
                            kv_mode=self.kv_mode,
                            preallocate=True,
                            use_custom_kernels=self.use_custom_kernels,
                        )
                    )
                else:
                    caches.append(SinkCache(len(self.sink), self.budget, layer.self_attn.rope))
            else:
                caches.append(c)
        self.cache = caches
        self.windows = [c for c in self.cache if isinstance(c, SinkCache)]

    def feed(self, user_text: str, *, images: list | None = None, max_pixels: int | None = None):
        """Add a user turn (optionally with raw images) to the stream without asking for a reply."""
        input_embeddings = None
        if images:
            if self.vision is None:
                raise RuntimeError(
                    "Raw images were passed to StreamingLLM.feed(), but no vision tower is loaded. "
                    "Enable vision explicitly with `load_model(..., with_vision=True)` or pass `vision=...`."
                )
            px_cap = self.vision_max_pixels if max_pixels is None else max_pixels
            encoded = [self.vision.encode_image(img, max_pixels=px_cap) for img in images]

            prefix = self.pending + self._encode(self.user_open)
            img_tokens: list[int] = []
            spans: list[tuple[int, int, mx.array]] = []
            cursor = len(prefix)
            for emb in encoded:
                n_vis = int(emb.shape[0])
                img_tokens.append(self.vision_start_id)
                cursor += 1
                spans.append((cursor, cursor + n_vis, emb))
                img_tokens.extend([self.image_token_id] * n_vis)
                cursor += n_vis
                img_tokens.append(self.vision_end_id)
                cursor += 1
            suffix = self._encode(user_text.strip() + self.user_close)
            tokens = prefix + img_tokens + suffix

            text_embeds = self._embed_tokens(tokens)
            pieces: list[mx.array] = []
            pos = 0
            for start, end, emb in spans:
                if start > pos:
                    pieces.append(text_embeds[:, pos:start, :])
                pieces.append(emb[None, :, :].astype(text_embeds.dtype))
                pos = end
            if pos < len(tokens):
                pieces.append(text_embeds[:, pos:, :])
            input_embeddings = mx.concatenate(pieces, axis=1)
        else:
            tokens = self.pending + self._encode(self.user_open + user_text.strip() + self.user_close)

        self.pending, fed = [], len(self.tokens)
        try:
            self._feed(tokens, input_embeddings=input_embeddings)
        except BaseException:  # `pace` stopped us: finish the turn first, so the stream stays well formed
            pace, self.pace = self.pace, None
            try:
                done = len(self.tokens) - fed
                # `pace` runs after a chunk is committed, including the final chunk.
                # In that case there is nothing left to finish; `_feed([])` has no logits.
                if done < len(tokens):
                    rem_emb = input_embeddings[:, done:, :] if input_embeddings is not None else None
                    self._feed(tokens[done:], input_embeddings=rem_emb)
            finally:
                self.pace = pace
            raise

    @property
    def sampler(self):
        """The callable that draws the next token. See the setter for what replacing it means."""
        return self._sampler

    @sampler.setter
    def sampler(self, fn) -> None:
        # Speculation never calls this: it verifies draft tokens against the distribution named by
        # `sampling`, which is what makes it lossless. Replacing the sampler after construction
        # therefore changes what is generated while speculation is on, and the reply stops being
        # the one this sampler would have drawn -- silently, which is the worst way to be wrong.
        # So a replacement turns speculation off, unless the caller asked for it by name.
        replacing = getattr(self, "_sampler", None) is not None
        self._sampler = fn
        if replacing and self._speculative_requested is not True:
            self.speculative = False
            self._spec = None

    def respond(self, max_tokens: int = 1024):
        """Yield the assistant's reply to what has been fed, as it is generated."""
        detokenizer = self.tokenizer.detokenizer
        detokenizer.reset()
        try:
            logprobs = self._feed(self.pending + self.opener)
            if self.speculative:
                # Lossless prompt-lookup speculation verified by the ring-prefill kernels (speculative.py)
                if self._spec is None:
                    from core.harness.speculative import DraftModel, SpecDecoder

                    if self.draft_model is not None and self._draft is None:
                        self._draft = DraftModel(self.draft_model, len(self.sink))
                    self._spec = SpecDecoder(self, **{k: self.sampling.get(k, 0) for k in ("temp", "top_p", "top_k")},
                                             draft=self._draft)
                for token in self._spec.stream(logprobs, max_tokens):
                    if token in self.tokenizer.eos_token_ids:
                        break
                    detokenizer.add_token(token)
                    if text := detokenizer.last_segment:
                        yield text
                tokens_iter = ()
            else:
                tokens_iter = range(max_tokens)
            for _ in tokens_iter:
                token = self.sampler(logprobs).item()
                if token in self.tokenizer.eos_token_ids:
                    break
                logprobs = self._feed([token])
                detokenizer.add_token(token)
                if text := detokenizer.last_segment:
                    yield text
            detokenizer.finalize()
            if text := detokenizer.last_segment:
                yield text
        finally:
            self.pending = list(self.closer)  # holds even if the reply was cut short

    def reply(self, user_text: str, max_tokens: int = 1024, *, images: list | None = None, max_pixels: int | None = None):
        """Feed a user turn (optionally with images) and yield the assistant's reply as it is generated."""
        self.feed(user_text, images=images, max_pixels=max_pixels)
        yield from self.respond(max_tokens)

    def save(self, path, tag: str = ""):
        """Write the KV cache and the tokens it holds, so the stream can continue after a restart.

        `tag` names the model. A file is only restored under the same tag.
        """
        arrays, held, keep = {}, self.context, len(self.sink)
        for i, cache in enumerate(self.cache):
            if isinstance(cache, RingSinkCache):
                if cache.offset > 0 and cache._has_storage():
                    k_log, v_log = cache.export_logical()
                    arrays[f"{i}.keys"] = k_log
                    arrays[f"{i}.values"] = v_log
            elif isinstance(cache, SinkCache):
                if cache.keys is not None:
                    arrays[f"{i}.keys"] = cache.keys[..., : cache.offset, :]
                    arrays[f"{i}.values"] = cache.values[..., : cache.offset, :]
            else:
                arrays.update({f"{i}.{j}": a for j, a in enumerate(cache.cache) if a is not None})
        tokens = self.tokens[: min(keep, held)] + (self.tokens[keep - held :] if held > keep else [])
        meta = {
            "tag": tag,
            "sink": str(keep),
            "tokens": json.dumps(tokens),
            "pending": json.dumps(self.pending),
            "ring_unrotated": "1" if self.use_ring else "0",
        }
        partial = f"{path}.partial.safetensors"
        mx.save_safetensors(partial, arrays, metadata=meta)
        os.replace(partial, path)

    def restore(self, path, tag: str = "", max_age_s: float | None = None) -> str:
        """Continue from a saved stream. Returns "restored", "replayed", "stale" or "fresh".

        The cache is reused when the model, sink, and key-rotation convention match. If
        only the sink changed (or format differs), the saved window is replayed behind the sink.

        `max_age_s` refuses a cache older than that many seconds, returning "stale". An old
        window is worse than no window: the model answers about what the user was doing in an
        earlier session. Observed 2026-12-03, where a 15 800-token cache from a run 40 minutes
        earlier had the agent asking about a web page the user had long since closed.
        """
        if max_age_s is not None:
            try:
                if time.time() - os.path.getmtime(path) > max_age_s:
                    return "stale"
            except OSError:
                return "fresh"
        try:
            arrays, meta = mx.load(str(path), return_metadata=True)
            tokens, pending, saved_keep = json.loads(meta["tokens"]), json.loads(meta["pending"]), int(meta["sink"])
        except (OSError, RuntimeError, ValueError, KeyError):
            return "fresh"
        self.reset()
        keep = len(self.sink)
        if meta.get("tag") != tag or len(tokens) < saved_keep:
            return "fresh"
        saved_ring = meta.get("ring_unrotated", "0") == "1"
        if tokens[:saved_keep] != self.sink or len(tokens) > self.budget or saved_ring != self.use_ring:
            window = self._strip_vision_tokens(tokens[saved_keep:])[-(self.budget - keep - SinkCache.block) :]
            self._feed(self.pending + window)
            self.pending = pending
            return "replayed"
        for i, cache in enumerate(self.cache):
            if isinstance(cache, RingSinkCache):
                if f"{i}.keys" in arrays:
                    cache.load_logical(arrays[f"{i}.keys"], arrays[f"{i}.values"])
            elif isinstance(cache, SinkCache):
                cache.keys, cache.values = arrays[f"{i}.keys"], arrays[f"{i}.values"]
                cache.offset = len(tokens)
            else:
                for j in range(len(cache.cache)):
                    cache.cache[j] = arrays.get(f"{i}.{j}")
        mx.eval([c.state for c in self.cache])
        self.tokens, self.pending = tokens, pending
        return "restored"

    @property
    def window(self):
        """The ranges of the history the model can still attend to: sink, then recent."""
        total, held = len(self.tokens), self.context
        keep = min(len(self.sink), held)
        return [(0, keep), (total - (held - keep), total)]

    @property
    def context(self):
        """Tokens in the KV cache."""
        return self.windows[0].offset

    @property
    def cache_bytes(self):
        return sum(c.nbytes for c in self.cache)

    def data_movement_stats(self) -> dict[str, float]:
        """Return per-step and cumulative KV unified-memory traffic (MB / GB) across all attention layers."""
        read_last = sum(c.last_read_bytes for c in self.windows)
        write_last = sum(c.last_write_bytes for c in self.windows)
        evict_last = sum(c.last_evict_bytes for c in self.windows)
        read_tot = sum(c.total_read_bytes for c in self.windows)
        write_tot = sum(c.total_write_bytes for c in self.windows)
        evict_tot = sum(c.total_evict_bytes for c in self.windows)
        return {
            "kv_cache_mb": round(self.cache_bytes / (1024**2), 2),
            "last_kv_read_mb": round(read_last / (1024**2), 3),
            "last_kv_write_mb": round(write_last / (1024**2), 4),
            "last_evict_copy_mb": round(evict_last / (1024**2), 3),
            "cum_kv_read_gb": round(read_tot / (1024**3), 4),
            "cum_kv_write_gb": round(write_tot / (1024**3), 5),
            "cum_evict_copy_gb": round(evict_tot / (1024**3), 4),
            "cum_kv_total_gb": round((read_tot + write_tot + evict_tot) / (1024**3), 4),
        }

    def mark(self):
        """Snapshot the stream position so a scratch/background turn can be rolled back cleanly."""
        recurrent = []
        windows = []
        for c in self.cache:
            if isinstance(c, RingSinkCache):
                windows.append((c.offset, c.write_pos, c.ring_start))
            elif isinstance(c, SinkCache):
                windows.append((c.offset, None, None))
            else:
                recurrent.append([mx.array(a) if a is not None else None for a in c.cache])
        return (len(self.tokens), list(self.pending), windows, recurrent)

    def rollback(self, mark) -> None:
        """Undo tokens fed since `mark()`, restoring attention pointers and recurrent states."""
        n_tokens, saved_pending, saved_windows, saved_recurrent = mark
        added = max(0, len(self.tokens) - n_tokens)
        win_i = rec_i = 0
        for c in self.cache:
            if isinstance(c, RingSinkCache):
                old_offset, old_wpos, old_rstart = saved_windows[win_i]
                win_i += 1
                if added > 0:
                    if old_offset <= c.keep:
                        c.offset = old_offset
                        c.write_pos = old_wpos
                        c.ring_start = old_rstart
                    else:
                        new_offset = max(c.keep, c.offset - added)
                        c.offset = new_offset
                        c.write_pos = old_wpos
                        if new_offset == c.keep:
                            c.ring_start = old_wpos
                    c.last_write_dep = None
            elif isinstance(c, SinkCache):
                old_offset, _, _ = saved_windows[win_i]
                win_i += 1
                if added > 0:
                    c.offset = max(min(c.keep, old_offset), c.offset - added)
            else:
                saved = saved_recurrent[rec_i]
                rec_i += 1
                for j in range(len(c.cache)):
                    c.cache[j] = saved[j]
        self.tokens = self.tokens[:n_tokens]
        self.pending = list(saved_pending)

    def set_window_size(self, new_size: int) -> int:
        """Dynamically resize the active window ceiling (O(1) zero-copy on RingSinkCache)."""
        target = max(len(self.sink) + SinkCache.block, min(self.budget, int(new_size)))
        before = self.context
        changed = False
        for c in self.windows:
            c.size = target
            if c.offset > target:
                c.evict_for_space(0)
                changed = True
        if changed and not self.use_ring:
            mx.eval([c.state for c in self.windows])
        return max(0, before - self.context)

    def _feed(self, tokens, input_embeddings=None):
        """Run tokens (and optional pre-spliced embeddings) through the model.

        None when there was nothing to run: `logits` only exists once a chunk has gone through.
        An empty feed is reachable -- `feed` finishes a stopped turn by running whatever is left
        over, and `pace` raises *after* the chunk is committed, so a stop on the last chunk leaves
        nothing to finish -- and it used to raise UnboundLocalError out of the agent loop.
        """
        logits = None
        for i in range(0, len(tokens), SinkCache.block):
            chunk = tokens[i : i + SinkCache.block]
            chunk_emb = input_embeddings[:, i : i + SinkCache.block, :] if input_embeddings is not None else None
            for cache in self.windows:
                cache.evict_for_space(len(chunk))
            # Share one tiny 16-byte params array across all RingSinkCache layers on L==1 decode
            if len(chunk) == 1 and self.use_ring and self.windows:
                w0 = self.windows[0]
                if isinstance(w0, RingSinkCache) and w0.uses_specialized_metal:
                    step_params = mx.array([w0.keep, w0.ring_start, w0.offset + 1, w0.write_pos], dtype=mx.int32)
                    for cache in self.windows:
                        cache._step_params = step_params
            if chunk_emb is not None:
                logits = self.model(mx.array([chunk]), cache=self.cache, input_embeddings=chunk_emb)[:, -1, :]
            else:
                logits = self.model(mx.array([chunk]), cache=self.cache)[:, -1, :]
            mx.eval(logits, [c.state for c in self.cache])
            self.tokens += chunk
            self.fed += len(chunk)
            if self.pace:
                self.pace(len(chunk))
        return None if logits is None else logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    def _embed_tokens(self, tokens: list[int]) -> mx.array:
        for attr_chain in (
            ("language_model", "model", "embed_tokens"),
            ("model", "embed_tokens"),
            ("embed_tokens",),
        ):
            obj = self.model
            for name in attr_chain:
                obj = getattr(obj, name, None)
                if obj is None:
                    break
            if obj is not None:
                return obj(mx.array([tokens]))
        raise RuntimeError(f"Could not locate embed_tokens on model {type(self.model).__name__}")

    def _special_id(self, token_str: str, default: int) -> int:
        try:
            ids = self.tokenizer.encode(token_str, add_special_tokens=False)
            if len(ids) == 1:
                return int(ids[0])
        except Exception:
            pass
        return default

    def _strip_vision_tokens(self, tokens: list[int]) -> list[int]:
        """Remove un-replayable raw image placeholder tokens when replaying text-only history."""
        drop = {self.vision_start_id, self.vision_end_id, self.image_token_id}
        return [t for t in tokens if t not in drop]

    def _render(self, messages, generate=True, tools=None):
        return self.tokenizer.apply_chat_template(
            messages, tools=tools, tokenize=False, add_generation_prompt=generate, enable_thinking=False
        )

    def _encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)
