"""Opt-in fused decode path for Qwen3.5 (GatedDeltaNet layers + all SwiGLU MLPs). Not installed by default.

Decode on the M5 is GPU-bound by many small dependent kernels, not by weight bandwidth: MLX's 4-bit
GEMV already streams at ~98% of peak, but a GDN decoder layer issues ~28 dispatches. This module
cuts that to ~11 per GDN layer and saves 1 GEMV + 2 elementwise kernels per MLP:

  * GatedDeltaNet: the four input projections (qkv | z | b | a) are packed into ONE 4-bit matrix
    (12352 x 2560) and the original matrices are dropped (no extra memory). For T == 1 the
    conv-state shift + depthwise conv(k=4) + SiLU + l2-normalize(q, k) + beta/g gates run in one
    kernel, and the gated-delta recurrence + RMSNormGated(out, z) in a second one. For T > 1 the
    packed projection is split and the stock mlx-lm recurrence path is used unchanged.
  * MLP: gate | up packed into ONE 4-bit matrix (2 * 9216 x 2560); SwiGLU on the split halves is
    compiled into one elementwise kernel.

The fused kernels are the verified `experiments/metal_kernels/fused_gdn.py` kernels (outputs
match stock within bf16 rounding). Install with `install_fused_decode(model)` before building caches.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

_PREP_SRC = r"""
    constexpr int C = 8192;
    constexpr int D = 128;
    constexpr float INV_SCALE = 0.08838834764831845f;
    constexpr float INV_SCALE_SQ = 0.0078125f;
    constexpr float RMS_EPS = 1e-6f * INV_SCALE_SQ;
    uint lane = thread_position_in_threadgroup.x;
    uint head = thread_position_in_grid.y;
    uint base_c = head * D + lane * 4;
    float4 s0 = float4(*(const device bfloat4*)(conv_st + 0 * C + base_c));
    float4 s1 = float4(*(const device bfloat4*)(conv_st + 1 * C + base_c));
    float4 s2 = float4(*(const device bfloat4*)(conv_st + 2 * C + base_c));
    float4 s3 = float4(*(const device bfloat4*)(qkv_new + base_c));
    *(device bfloat4*)(conv_next + 0 * C + base_c) = bfloat4(s1);
    *(device bfloat4*)(conv_next + 1 * C + base_c) = bfloat4(s2);
    *(device bfloat4*)(conv_next + 2 * C + base_c) = bfloat4(s3);
    float4 acc;
    for (int i = 0; i < 4; ++i) {
        bfloat4 w = *(const device bfloat4*)(conv_w + (base_c + i) * 4);
        acc[i] = s0[i] * float(w[0]) + s1[i] * float(w[1]) + s2[i] * float(w[2]) + s3[i] * float(w[3]);
    }
    float4 y = acc / (1.0f + metal::exp(-acc));
    if (head < 32) {
        float ss = simd_sum(dot(y, y));
        float rrms = metal::rsqrt(ss * (1.0f / 128.0f) + RMS_EPS);
        float mult = (head < 16) ? (INV_SCALE_SQ * rrms) : (INV_SCALE * rrms);
        bfloat4 out4 = bfloat4(y * mult);
        if (head < 16) *(device bfloat4*)(q_out + head * D + lane * 4) = out4;
        else *(device bfloat4*)(k_out + (head - 16) * D + lane * 4) = out4;
    } else {
        *(device bfloat4*)(v_out + (head - 32) * D + lane * 4) = bfloat4(y);
    }
    if (head == 0) {
        float av = float(a_in[lane]) + float(dt_bias[lane]);
        float sp = (av > 20.0f) ? av : metal::log(1.0f + metal::exp(av));
        g_out[lane] = metal::exp(-metal::exp(A_log[lane]) * sp);
        float bv = float(b_in[lane]);
        beta_out[lane] = bfloat16_t(1.0f / (1.0f + metal::exp(-bv)));
    }
"""

_STEP_SRC = r"""
    constexpr int Dk = 128;
    constexpr int Dv = 128;
    constexpr int VALS_PER_LANE = 32;
    constexpr int ROWS_PER_SG = 8;
    uint lane = thread_position_in_threadgroup.x;
    uint sg = thread_position_in_threadgroup.y;
    uint hv = thread_position_in_grid.z;
    uint hk = hv >> 1;
    uint row_in_sg = lane >> 2;
    uint lane_in_row = lane & 3;
    uint k_off = lane_in_row * VALS_PER_LANE;
    threadgroup float y_shared[Dv];
    threadgroup float sg_sq[8];
    const device bfloat16_t* qp = q_in + hk * Dk + k_off;
    const device bfloat16_t* kp = k_in + hk * Dk + k_off;
    float q_reg[VALS_PER_LANE], k_reg[VALS_PER_LANE];
    for (int i = 0; i < VALS_PER_LANE; i += 4) {
        float4 qv = float4(*(const device bfloat4*)(qp + i));
        float4 kv = float4(*(const device bfloat4*)(kp + i));
        q_reg[i] = qv[0]; q_reg[i + 1] = qv[1]; q_reg[i + 2] = qv[2]; q_reg[i + 3] = qv[3];
        k_reg[i] = kv[0]; k_reg[i + 1] = kv[1]; k_reg[i + 2] = kv[2]; k_reg[i + 3] = kv[3];
    }
    float gt = g_in[hv];
    float bt = float(beta_in[hv]);
    const device bfloat16_t* vp = v_in + hv * Dv;
    for (int pass = 0; pass < 2; ++pass) {
        uint dv = (pass * 64) + sg * ROWS_PER_SG + row_in_sg;
        size_t st_off = (size_t(hv) * Dv + dv) * Dk + k_off;
        const device float* ist = state_in + st_off;
        device float* ost = state_out + st_off;
        float st[VALS_PER_LANE];
        float kv_mem = 0.0f;
        for (int i = 0; i < VALS_PER_LANE; ++i) {
            float s = ist[i] * gt;
            st[i] = s;
            kv_mem = fma(s, k_reg[i], kv_mem);
        }
        kv_mem += simd_shuffle_xor(kv_mem, 1);
        kv_mem += simd_shuffle_xor(kv_mem, 2);
        float delta = (float(vp[dv]) - kv_mem) * bt;
        float out_v = 0.0f;
        for (int i = 0; i < VALS_PER_LANE; ++i) {
            float s = fma(k_reg[i], delta, st[i]);
            ost[i] = s;
            out_v = fma(s, q_reg[i], out_v);
        }
        out_v += simd_shuffle_xor(out_v, 1);
        out_v += simd_shuffle_xor(out_v, 2);
        if (lane_in_row == 0) y_shared[dv] = out_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 4) {
        float yv = y_shared[sg * 32 + lane];
        float ss = simd_sum(yv * yv);
        if (lane == 0) sg_sq[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 4) {
        uint dv = sg * 32 + lane;
        float total_sq = sg_sq[0] + sg_sq[1] + sg_sq[2] + sg_sq[3];
        float rrms = metal::rsqrt(total_sq * (1.0f / 128.0f) + EPS_NORM);
        float normed = y_shared[dv] * rrms * float(norm_w[dv]);
        float zv = float(z_in[hv * Dv + dv]);
        out_gated[hv * Dv + dv] = bfloat16_t(normed * (zv / (1.0f + metal::exp(-zv))));
    }
"""


@lru_cache(maxsize=4)
def _kernels(eps: float):
    prep = mx.fast.metal_kernel(
        name="tinyjarvis_gdn_decode_prep",
        input_names=["qkv_new", "conv_st", "conv_w", "a_in", "b_in", "A_log", "dt_bias"],
        output_names=["q_out", "k_out", "v_out", "conv_next", "g_out", "beta_out"],
        source=_PREP_SRC,
    )
    step = mx.fast.metal_kernel(
        name=f"tinyjarvis_gdn_decode_step_norm_{abs(hash(eps)) % 10**8}",
        input_names=["q_in", "k_in", "v_in", "g_in", "beta_in", "state_in", "z_in", "norm_w"],
        output_names=["out_gated", "state_out"],
        source=_STEP_SRC,
        header=f"#define EPS_NORM {eps!r}f\n",
    )
    return prep, step


@mx.compile
def _swiglu(gu: mx.array) -> mx.array:
    g, u = mx.split(gu, 2, axis=-1)
    return nn.silu(g) * u


def _pack(layers: list[nn.QuantizedLinear]) -> tuple[mx.array, mx.array, mx.array, int, int]:
    gs, bits = layers[0].group_size, layers[0].bits
    w = mx.concatenate([l.weight for l in layers], axis=0)
    s = mx.concatenate([l.scales for l in layers], axis=0)
    b = mx.concatenate([l.biases for l in layers], axis=0)
    mx.eval(w, s, b)
    return w, s, b, gs, bits


def _qmm(x, packed):
    w, s, b, gs, bits = packed
    return mx.quantized_matmul(x, w, scales=s, biases=b, transpose=True, group_size=gs, bits=bits)


def _fused_gdn_call(self, inputs, mask=None, cache=None):
    if not hasattr(self, "_tinyjarvis_in"):
        return _ORIG[type(self)](self, inputs, mask, cache)
    B, S, _ = inputs.shape
    allp = _qmm(inputs, self._tinyjarvis_in)
    kd, vd, hv = self.key_dim, self.value_dim, self.num_v_heads
    qkv = allp[..., : 2 * kd + vd]
    z = allp[..., 2 * kd + vd : 2 * kd + 2 * vd]
    b = allp[..., 2 * kd + 2 * vd : 2 * kd + 2 * vd + hv]
    a = allp[..., 2 * kd + 2 * vd + hv :]
    conv_state = cache[0] if (cache is not None and cache[0] is not None) else mx.zeros(
        (B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
    )
    if (
        S == 1 and B == 1 and mask is None and cache is not None and getattr(cache, "lengths", None) is None
        and self._tinyjarvis_fusable
    ):
        state = cache[1] if cache[1] is not None else mx.zeros((1, hv, self.head_v_dim, self.head_k_dim), dtype=mx.float32)
        prep, step = _kernels(float(self.norm.eps))
        q, k, v, conv_next, g, beta = prep(
            inputs=[qkv.reshape(-1), conv_state, self._tinyjarvis_conv_w, a.reshape(-1), b.reshape(-1), self.A_log, self.dt_bias],
            grid=(32, 64, 1), threadgroup=(32, 4, 1),
            output_shapes=[(1, 1, 16, 128), (1, 1, 16, 128), (1, 1, 32, 128), (1, 3, 8192), (1, 1, 32), (1, 1, 32)],
            output_dtypes=[mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.bfloat16, mx.float32, mx.bfloat16],
        )
        out_gated, st_next = step(
            inputs=[q, k, v, g, beta, state.astype(mx.float32), z.reshape(-1), self.norm.weight],
            grid=(32, 8, 32), threadgroup=(32, 8, 1),
            output_shapes=[(1, 1, 4096), (1, hv, self.head_v_dim, self.head_k_dim)],
            output_dtypes=[mx.bfloat16, mx.float32],
        )
        cache[0] = conv_next
        cache[1] = st_next
        cache.advance(1)
        return self.out_proj(out_gated)
    # T > 1 (prefill) or anything unusual: the stock mlx-lm path on the packed projections
    from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

    z = z.reshape(B, S, hv, self.head_v_dim)
    if mask is not None:
        qkv = mx.where(mask[..., None], qkv, 0)
    conv_input = mx.concatenate([conv_state, qkv], axis=1)
    if cache is not None:
        n_keep = self.conv_kernel_size - 1
        if cache.lengths is not None:
            ends = mx.clip(cache.lengths, 0, S)
            positions = (ends[:, None] + mx.arange(n_keep))[..., None]
            cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
        else:
            cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
    conv_out = nn.silu(self.conv1d(conv_input))
    q, k, v = [
        t.reshape(B, S, h, d)
        for t, h, d in zip(
            mx.split(conv_out, [kd, 2 * kd], -1),
            [self.num_k_heads, self.num_k_heads, hv],
            [self.head_k_dim, self.head_k_dim, self.head_v_dim],
        )
    ]
    state = cache[1] if cache else None
    q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
    out, state = gated_delta_update(q, k, v, a, b, self.A_log, self.dt_bias, state, mask, use_kernel=not self.training)
    if cache is not None:
        cache[1] = state
        cache.advance(S)
    out = self.norm(out, z)
    return self.out_proj(out.reshape(B, S, -1))


_ORIG = {}


def _fused_mlp_call(self, x):
    if not hasattr(self, "_tinyjarvis_gu"):
        return _ORIG[type(self)](self, x)
    return self.down_proj(_swiglu(_qmm(x, self._tinyjarvis_gu)))


def install_fused_decode(model) -> int:
    """Pack projections and route GDN/MLP calls through the fused path. Returns layers changed."""
    from mlx_lm.models.qwen3_5 import GatedDeltaNet

    n = 0
    for layer in getattr(model, "layers", ()):
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and isinstance(getattr(mlp, "gate_proj", None), nn.QuantizedLinear) and not hasattr(mlp, "_tinyjarvis_gu"):
            mlp._tinyjarvis_gu = _pack([mlp.gate_proj, mlp.up_proj])
            del mlp.gate_proj, mlp.up_proj
            if type(mlp) not in _ORIG:
                _ORIG[type(mlp)] = type(mlp).__call__
                type(mlp).__call__ = _fused_mlp_call
            n += 1
        gdn = getattr(layer, "linear_attn", None)
        if isinstance(gdn, GatedDeltaNet) and isinstance(gdn.in_proj_qkv, nn.QuantizedLinear) and not hasattr(gdn, "_tinyjarvis_in"):
            gdn._tinyjarvis_in = _pack([gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a])
            del gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a
            gdn._tinyjarvis_conv_w = mx.contiguous(gdn.conv1d.weight.squeeze(-1))
            gdn._tinyjarvis_fusable = (
                gdn.num_k_heads == 16 and gdn.num_v_heads == 32 and gdn.head_k_dim == 128 and gdn.head_v_dim == 128
                and gdn.conv_kernel_size == 4
            )
            mx.eval(gdn._tinyjarvis_conv_w)
            if type(gdn) not in _ORIG:
                _ORIG[type(gdn)] = type(gdn).__call__
                type(gdn).__call__ = _fused_gdn_call
            n += 1
    mx.clear_cache()
    return n
