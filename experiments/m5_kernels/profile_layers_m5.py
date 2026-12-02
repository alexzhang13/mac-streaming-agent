"""Per-layer M5 profile of a synthetic Qwen3.5-4B-4bit stack (no model download, one layer at a time).

Times, for chunk sizes L (1 = decode), the real mlx_lm DecoderLayer of each type with 4-bit
affine weights (group 64, bf16) and random values:
  * GDN layer (24x in the model): input norm + GatedDeltaNet + post norm + SwiGLU MLP
  * FA layer (8x): input norm + gated attention over a wrapped 16K Q8 RingSinkCache + MLP
    - `harness`: current core.harness path (fused Metal decode for L=1, materialize+SDPA for L>1)
    - `nax`    : L>1 attention replaced by the fused M5 NAX ring prefill kernel (v5)
  * sub-blocks: MLP alone, GDN mixer alone, LM head (tied 248320x2560, last token only)
Projects a 32-layer forward = 24*GDN + 8*FA + head.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen3_5 import DecoderLayer

from core.harness.streaming import RingSinkCache, install_ring_attention
from experiments.metal_kernels.profile_ops import qwen35_4b_args, quantize_4bit
from experiments.m5_kernels import ring_prefill_nax as R

OUT = Path(__file__).parent / "results"


class _Holder:
    def __init__(self, layers):
        self.layers = layers


def timeit(fn, warm=2, iters=9, reps=4):
    for _ in range(warm):
        mx.eval(*[fn() for _ in range(reps)])
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(*[fn() for _ in range(reps)])
        ts.append((time.perf_counter() - t0) / reps * 1e3)
    return statistics.median(ts)


def make_ring(cap=16384, keep=256, kv="q8"):
    rope = nn.RoPE(64, traditional=False, base=1e7)
    c = RingSinkCache(keep, cap, rope, n_kv_heads=R.HKV, head_dim=R.D, dtype=mx.bfloat16, kv_mode=kv)
    written = 0
    while written < cap + 3000:
        n = 2048
        c.evict_for_space(n)
        c.append_unrotated(mx.random.normal((1, R.HKV, n, R.D)).astype(mx.bfloat16),
                           mx.random.normal((1, R.HKV, n, R.D)).astype(mx.bfloat16))
        if c.last_write_dep is not None:
            mx.eval(c.last_write_dep)
            c.last_write_dep = None
        written += n
    return c


_NAX_ON = {"on": False}
_orig_attend = RingSinkCache.attend


def _attend_nax(self, q_rot, scale, mask=None):
    if _NAX_ON["on"] and q_rot.shape[2] > 1 and self.kv_mode == "q8":
        if self.last_write_dep is not None:
            dep = self.last_write_dep
            self.last_write_dep = None
        else:
            dep = None
        out = R.ring_prefill_attention(
            q_rot, self._kv_buffers(), kv_mode="q8", keep=self.keep, capacity=self.capacity,
            ring_start=self.ring_start, length=self.offset, scale=scale, version=5, flags=("ROPE2",), dep=dep,
        )
        return out.transpose(0, 2, 1, 3)  # [1, HQ, L, D] view, so the caller's transpose is free
    return _orig_attend(self, q_rot, scale, mask)


RingSinkCache.attend = _attend_nax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", default="1,16,64,256")
    ap.add_argument("--out", default="layer_profile_m5.json")
    a = ap.parse_args()
    mx.set_cache_limit(256 * 2**20)
    args = qwen35_4b_args()
    Ls = [int(x) for x in a.L.split(",")]
    rows = []

    # ---- GDN layer
    gdn = quantize_4bit(DecoderLayer(args, 0))
    gdn.eval()
    # ---- FA layer
    fa = quantize_4bit(DecoderLayer(args, 3))
    fa.eval()
    install_ring_attention(_Holder([fa]))
    ring = make_ring()
    # ---- LM head (tied embedding, quantized like the 4-bit checkpoint)
    # NOTE: nn.quantize leaves a bare nn.Embedding in bf16, so quantize the tied head explicitly.
    w = (mx.random.normal((args.vocab_size, args.hidden_size)) * 0.02).astype(mx.bfloat16)
    hq, hs, hb = mx.quantize(w, group_size=64, bits=4)
    del w
    mx.eval(hq, hs, hb)
    print(f"resident after build: {mx.get_active_memory() / 2**20:.0f} MiB", flush=True)

    for L in Ls:
        x = (mx.random.normal((1, L, args.hidden_size)) * 0.5).astype(mx.bfloat16)
        mx.eval(x)
        gcache = ArraysCache(size=2)
        mx.eval(gdn(x, None, gcache))

        def run_gdn():
            return gdn(x, None, gcache)

        def run_gdn_mixer():
            return gdn.linear_attn(gdn.input_layernorm(x), None, gcache)

        def run_mlp():
            return gdn.mlp(gdn.post_attention_layernorm(x))

        mask = "causal" if L > 1 else None

        def run_fa():
            ring.evict_for_space(L)
            return fa(x, mask, ring)

        def run_head():
            return mx.quantized_matmul(x[:, -1:, :], hq, hs, hb, transpose=True, group_size=64, bits=4)

        r = {"L": L}
        r["gdn_layer_ms"] = timeit(run_gdn)
        r["gdn_mixer_ms"] = timeit(run_gdn_mixer)
        r["mlp_ms"] = timeit(run_mlp)
        _NAX_ON["on"] = False
        r["fa_layer_harness_ms"] = timeit(run_fa)
        _NAX_ON["on"] = True
        r["fa_layer_nax_ms"] = timeit(run_fa)
        _NAX_ON["on"] = False
        r["head_ms"] = timeit(run_head)
        for k in ("harness", "nax"):
            r[f"model_{k}_ms"] = 24 * r["gdn_layer_ms"] + 8 * r[f"fa_layer_{k}_ms"] + r["head_ms"]
            r[f"model_{k}_tok_s"] = L / r[f"model_{k}_ms"] * 1e3
        rows.append(r)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        mx.clear_cache()
    print(f"peak: {mx.get_peak_memory() / 2**20:.0f} MiB")
    OUT.mkdir(exist_ok=True)
    (OUT / a.out).write_text(json.dumps({"device": mx.device_info(), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
