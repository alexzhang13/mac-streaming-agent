"""Opt-in fused decode path (core/harness/fused_decode.py) vs the stock mlx-lm layers."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.qwen3_5 import DecoderLayer, TextModelArgs

from core.harness import fused_decode


def _args():
    return TextModelArgs(
        model_type="qwen3_5_text", hidden_size=2560, intermediate_size=9216, num_hidden_layers=4,
        num_attention_heads=16, num_key_value_heads=4, head_dim=256, rms_norm_eps=1e-6, vocab_size=1024,
        linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128,
        linear_conv_kernel_dim=4, tie_word_embeddings=True, attention_bias=False, full_attention_interval=4,
        max_position_embeddings=262144,
        rope_parameters={"type": "default", "mrope_section": [11, 11, 10], "rope_theta": 10000000, "partial_rotary_factor": 0.25},
    )


class _Holder:
    def __init__(self, layers):
        self.layers = layers


def _layer():
    mx.random.seed(0)
    layer = DecoderLayer(_args(), 0)
    layer.set_dtype(mx.bfloat16)
    layer.linear_attn.A_log = layer.linear_attn.A_log.astype(mx.float32)
    nn.quantize(layer, group_size=64, bits=4)
    layer.eval()
    mx.eval(layer.parameters())
    return layer


@pytest.fixture(scope="module")
def layers():
    ref, layer = _layer(), _layer()  # same seed -> identical weights
    fused_decode.install_fused_decode(_Holder([layer]))
    return ref, layer


def _run(layer, xs):
    cache = ArraysCache(size=2)
    outs = [layer(x, None, cache) for x in xs]  # GDN layers take the SSM mask, None without padding
    mx.eval(outs, cache[0], cache[1])
    return outs, cache


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal kernels")
def test_prefill_then_decode_matches_stock(layers):
    ref, fused = layers
    mx.random.seed(1)
    xs = [(mx.random.normal((1, 37, 2560)) * 0.5).astype(mx.bfloat16)]
    xs += [(mx.random.normal((1, 1, 2560)) * 0.5).astype(mx.bfloat16) for _ in range(6)]
    a, ca = _run(ref, xs)
    b, cb = _run(fused, xs)
    for i, (ya, yb) in enumerate(zip(a, b)):
        err = mx.abs(ya.astype(mx.float32) - yb.astype(mx.float32)).max().item()
        scale = mx.abs(ya.astype(mx.float32)).max().item()
        assert err <= 0.02 * scale + 0.02, (i, err, scale)
    assert mx.abs(ca[1] - cb[1]).max().item() < 1e-2
    assert mx.abs(ca[0].astype(mx.float32) - cb[0].astype(mx.float32)).max().item() < 1e-2


def test_packing_drops_original_matrices(layers):
    _, fused = layers
    assert not hasattr(fused.linear_attn, "in_proj_qkv")
    assert not hasattr(fused.mlp, "gate_proj")
    assert fused.linear_attn._tinyjarvis_in[0].shape[0] == 8192 + 4096 + 32 + 32
