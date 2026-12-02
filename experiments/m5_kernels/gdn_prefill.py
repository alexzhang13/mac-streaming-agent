"""Chunk-staged gated-delta recurrence for Qwen3.5 GDN prefill (Dk = Dv = 128, scalar gate), M5.

MLX's packed kernel (mlx_lm gated_delta._make_gated_delta_packed_kernel) runs the T-step recurrence with
every lane re-loading its q/k slice, v, g and beta from device memory at each serial step, so each step
pays a dependent device-load latency. This variant:
  * a threadgroup = NSG simdgroups x 8 value rows (4 lanes x 32 state elements per row, as MLX packs it)
    of one value head; all its simdgroups share the head's q/k stream;
  * stages C timesteps of q, k (float), v rows, g, beta into threadgroup memory cooperatively, double
    buffered: chunk c+1 is loaded while chunk c is consumed (one barrier per chunk);
  * the serial loop then reads only threadgroup memory.
Same arithmetic order as MLX's packed kernel inside a step (4-element partial chains, butterfly).
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

SRC = r"""
  constexpr int LPR = 4;                 // lanes per value row
  constexpr int RPS = 32 / LPR;          // rows per simdgroup
  constexpr int VPL = Dk / LPR;          // state values per lane (32)
  constexpr int NPART = VPL / 4;
  const int T = Tn[0];
  const uint sg = simdgroup_index_in_threadgroup;
  const uint lane = thread_index_in_simdgroup;
  const uint tid = sg * 32 + lane;
  const uint n = threadgroup_position_in_grid.z;          // b * Hv + hv
  const uint b_idx = n / Hv, hv_idx = n % Hv, hk_idx = hv_idx / (Hv / Hk);
  const uint row_in_sg = lane / LPR, lane_in_row = lane & (LPR - 1);
  const uint row0 = threadgroup_position_in_grid.y * (NSG * RPS);   // first value row of this TG
  const uint dv_idx = row0 + sg * RPS + row_in_sg;

  threadgroup InT Ks[2][C][Dk];   // raw input dtype (bf16): exact, half the bytes
  threadgroup InT Qs[2][C][Dk];
  threadgroup float Vs[2][C][NSG * RPS];
  threadgroup float Gs[2][C], Bs[2][C];

  const device InT* qb = q + (b_idx * T * Hk + hk_idx) * Dk;
  const device InT* kb = k + (b_idx * T * Hk + hk_idx) * Dk;
  const device InT* vb = v + (b_idx * T * Hv + hv_idx) * Dv + row0;
  device InT* yb = y + (b_idx * T * Hv + hv_idx) * Dv;

  float state[VPL];
  const device StT* i_state = state_in + (n * Dv + dv_idx) * Dk + lane_in_row * VPL;
  for (int i = 0; i < VPL; ++i) state[i] = float(i_state[i]);

  auto stage = [&](int buf, int t0) {
    const int nt = min(C, T - t0);
    for (uint e = tid; e < (uint)(C * Dk); e += NSG * 32) {
      const uint tt = e / Dk, d = e % Dk;
      const bool ok = (int)tt < nt;
      Ks[buf][tt][d] = ok ? kb[(t0 + tt) * Hk * Dk + d] : InT(0);
      Qs[buf][tt][d] = ok ? qb[(t0 + tt) * Hk * Dk + d] : InT(0);
    }
    for (uint e = tid; e < (uint)(C * NSG * RPS); e += NSG * 32) {
      const uint tt = e / (NSG * RPS), r = e % (NSG * RPS);
      Vs[buf][tt][r] = (int)tt < nt ? float(vb[(t0 + tt) * Hv * Dv + r]) : 0.f;
    }
    for (uint e = tid; e < (uint)C; e += NSG * 32) {
      const bool ok = (int)e < nt;
      Gs[buf][e] = ok ? float(g[(b_idx * T + t0 + e) * Hv + hv_idx]) : 1.f;
      Bs[buf][e] = ok ? float(beta[(b_idx * T + t0 + e) * Hv + hv_idx]) : 0.f;
    }
  };

  stage(0, 0);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint off = lane_in_row * VPL;
  const uint vr = sg * RPS + row_in_sg;
  int buf = 0;
  for (int t0 = 0; t0 < T; t0 += C) {
    if (t0 + C < T) stage(buf ^ 1, t0 + C);
    const int nt = min(C, T - t0);
    for (int tt = 0; tt < nt; ++tt) {
      const float gt = Gs[buf][tt];
      const threadgroup InT* kr = &Ks[buf][tt][off];
      const threadgroup InT* qr = &Qs[buf][tt][off];
      float part[NPART];
      for (int pb = 0; pb < NPART; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          const int e = pb * 4 + i;
          state[e] = state[e] * gt;
          acc += state[e] * float(kr[e]);
        }
        part[pb] = acc;
      }
      float kv_mem = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
      kv_mem += simd_shuffle_xor(kv_mem, 1);
      kv_mem += simd_shuffle_xor(kv_mem, 2);
      const float delta = (Vs[buf][tt][vr] - kv_mem) * Bs[buf][tt];
      for (int pb = 0; pb < NPART; ++pb) {
        float acc = 0.0f;
        for (int i = 0; i < 4; ++i) {
          const int e = pb * 4 + i;
          state[e] = state[e] + float(kr[e]) * delta;
          acc += state[e] * float(qr[e]);
        }
        part[pb] = acc;
      }
      float out = ((part[0] + part[1]) + (part[2] + part[3])) + ((part[4] + part[5]) + (part[6] + part[7]));
      out += simd_shuffle_xor(out, 1);
      out += simd_shuffle_xor(out, 2);
      if (lane_in_row == 0) yb[(t0 + tt) * Hv * Dv + dv_idx] = static_cast<InT>(out);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    buf ^= 1;
  }
  device StT* o_state = state_out + (n * Dv + dv_idx) * Dk + lane_in_row * VPL;
  for (int i = 0; i < VPL; ++i) o_state[i] = static_cast<StT>(state[i]);
"""


@lru_cache(maxsize=8)
def _kernel(nsg: int, chunk: int):
    return mx.fast.metal_kernel(
        name=f"m5_gdn_staged_s{nsg}_c{chunk}",
        input_names=["q", "k", "v", "g", "beta", "state_in", "Tn"],
        output_names=["y", "state_out"],
        source=SRC,
        header=f"#define NSG {nsg}\n#define C {chunk}\n",
    )


def gdn_staged(q, k, v, g, beta, state, nsg: int = 4, chunk: int = 8):
    """q, k: [B, T, Hk, 128]; v: [B, T, Hv, 128]; g, beta: [B, T, Hv] (g float32); state [B, Hv, 128, 128] f32."""
    B, T, Hk, Dk = k.shape
    Hv, Dv = v.shape[2:]
    assert Dk == 128 and Dv % (nsg * 8) == 0 and g.ndim == 3
    return _kernel(nsg, chunk)(
        inputs=[q, k, v, g, beta, state, mx.array([T], dtype=mx.int32)],
        template=[("InT", q.dtype), ("StT", state.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv)],
        grid=(nsg * 32, Dv // (nsg * 8), B * Hv),
        threadgroup=(nsg * 32, 1, 1),
        output_shapes=[(B, T, Hv, Dv), state.shape],
        output_dtypes=[q.dtype, state.dtype],
    )


if __name__ == "__main__":
    import statistics
    import sys
    import time

    from mlx_lm.models.gated_delta import compute_g, gated_delta_kernel

    Ts = [int(t) for t in sys.argv[1].split(",")] if len(sys.argv) > 1 else [16, 64, 256]
    B, Hk, Hv, D = 1, 16, 32, 128
    mx.random.seed(0)

    def tm(f, n=9, R=24):  # R calls per sync, like the 24 GDN layers of one forward
        for _ in range(2):
            mx.eval([f() for _ in range(R)])
        ts = []
        for _ in range(n):
            t = time.perf_counter(); mx.eval([f() for _ in range(R)]); ts.append((time.perf_counter() - t) / R)
        return statistics.median(ts) * 1e3

    for T in Ts:
        q = (mx.random.normal((B, T, Hk, D)) * 0.1).astype(mx.bfloat16)
        k = mx.random.normal((B, T, Hk, D))
        k = (k / mx.linalg.norm(k, axis=-1, keepdims=True)).astype(mx.bfloat16)
        v = mx.random.normal((B, T, Hv, D)).astype(mx.bfloat16)
        a = mx.random.normal((B, T, Hv)).astype(mx.bfloat16)
        bb = mx.random.normal((B, T, Hv)).astype(mx.bfloat16)
        A_log = mx.random.uniform(shape=(Hv,)) * 2
        dt_bias = mx.random.normal((Hv,)) * 0.1
        g = compute_g(A_log, a, dt_bias)
        beta = mx.sigmoid(bb)
        st = mx.random.normal((B, Hv, D, D)) * 0.05
        mx.eval(q, k, v, g, beta, st)
        y0, s0 = gated_delta_kernel(q, k, v, g, beta, st)
        t_ref = tm(lambda: gated_delta_kernel(q, k, v, g, beta, st))
        row = [f"T={T:4d} mlx packed {t_ref:.3f} ms (g {g.dtype})"]
        for nsg, c in ((4, 8), (4, 16), (2, 16), (8, 8), (8, 4)):
            y1, s1 = gdn_staged(q, k, v, g, beta, st, nsg, c)
            ey = (mx.abs(y1.astype(mx.float32) - y0.astype(mx.float32)).max() / mx.abs(y0.astype(mx.float32)).max()).item()
            es = (mx.abs(s1 - s0).max() / mx.abs(s0).max()).item()
            t1 = tm(lambda: gdn_staged(q, k, v, g, beta, st, nsg, c))
            row.append(f"s{nsg}c{c} {t1:.3f} ms x{t_ref / t1:.2f} (err y {ey:.1e} s {es:.1e})")
        print(" | ".join(row), flush=True)
