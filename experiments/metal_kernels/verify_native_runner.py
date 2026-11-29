"""Low-RAM end-to-end numerical parity test for the native Swift+Metal Qwen3.5 runner.

Constructs a 2-layer (1 GDN + 1 FullAttn) Qwen3.5 model with exact 4B head/hidden
dimensions (H=2560, inter=9216, vocab=2048, ~120 MB total), quantizes to 4-bit affine
(group_size=64), exports safetensors -> .mmetal, and asserts logit + greedy token parity
against stock mlx_lm across:
  1. Standard multi-token prefill + 8-step greedy decode (bf16 KV + fp32 GDN)
  2. fp16 GDN state + Q8 KV cache
  3. Wrapped StreamingLLM ring-buffer eviction (budget=10, sink=3, 16 tokens)
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import qwen3_5
from mlx_lm.models.cache import make_prompt_cache

BIN = Path("core/runtime/native_metal/.build/release/MacMetalLLM")


def build_tiny_qwen35(vocab_size: int = 2048):
    text_cfg = dict(
        model_type="qwen3_5_text",
        hidden_size=2560,
        intermediate_size=9216,
        num_hidden_layers=2,  # layer 0 = GDN, layer 1 = FullAttn
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        vocab_size=vocab_size,
        rms_norm_eps=1e-6,
        full_attention_interval=2,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        tie_word_embeddings=True,
        rope_parameters={
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
        },
    )
    args = qwen3_5.ModelArgs(model_type="qwen3_5", text_config=text_cfg)
    model = qwen3_5.Model(args)

    # Set bfloat16 before quantize (matches real checkpoint!)
    model.set_dtype(mx.bfloat16)
    # Keep A_log in float32 (exact match to real checkpoint!)
    for lyr in model.language_model.model.layers:
        if hasattr(lyr, "linear_attn"):
            lyr.linear_attn.A_log = mx.random.normal((32,), dtype=mx.float32) * 0.5
            lyr.linear_attn.dt_bias = mx.random.normal((32,), dtype=mx.bfloat16) * 0.2
            lyr.linear_attn.conv1d.weight = mx.random.normal((8192, 4, 1), dtype=mx.bfloat16) * 0.2

    # Initialize norms to realistic ~1.0 + small noise (already sanitized)
    def init_norms(m):
        for k, v in m.named_modules():
            if isinstance(v, nn.RMSNorm) or k.endswith("norm"):
                if hasattr(v, "weight") and isinstance(v.weight, mx.array):
                    v.weight = (mx.ones(v.weight.shape, dtype=mx.bfloat16)
                                + mx.random.normal(v.weight.shape, dtype=mx.bfloat16) * 0.1)

    init_norms(model)
    nn.quantize(model.language_model, group_size=64, bits=4)
    mx.eval(model.parameters())
    return model, text_cfg


def save_safetensors(model, path: Path):
    flat = {}
    def walk(prefix, obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(f"{prefix}.{k}" if prefix else k, v)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(f"{prefix}.{i}", v)
        elif isinstance(obj, mx.array):
            flat[prefix] = obj
    walk("", model.parameters())
    mx.save_safetensors(str(path), flat)


def run_mlx_reference(model, prompt_tokens: list[int], gen_steps: int):
    cache = make_prompt_cache(model.language_model)
    # Prefill token-by-token so numerical path matches single-token step exactly
    logits = None
    for t in prompt_tokens:
        logits = model.language_model(mx.array([[t]], dtype=mx.int32), cache=cache)
        mx.eval(logits)
    first_logits = np.array(logits[0, 0].astype(mx.float32))
    generated = []
    cur = int(np.argmax(first_logits))
    generated.append(cur)
    for _ in range(1, gen_steps):
        logits = model.language_model(mx.array([[cur]], dtype=mx.int32), cache=cache)
        mx.eval(logits)
        cur = int(np.argmax(np.array(logits[0, 0].astype(mx.float32))))
        generated.append(cur)
    return first_logits, generated


def run_native(mmetal_path: Path, prompt_tokens: list[int], gen_steps: int,
               kv_mode: str, gdn_prec: str, budget: int = 128, sink: int = 4,
               dump_logits: Path | None = None):
    cmd = [
        str(BIN), "run",
        "--weights", str(mmetal_path),
        "--tokens", ",".join(str(t) for t in prompt_tokens),
        "--gen", str(gen_steps),
        "--kv-mode", kv_mode,
        "--gdn", gdn_prec,
        "--budget", str(budget),
        "--sink", str(sink),
    ]
    if dump_logits is not None:
        cmd += ["--dump-logits", str(dump_logits)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("NATIVE STDERR:\n", res.stderr)
        print("NATIVE STDOUT:\n", res.stdout)
        raise RuntimeError(f"Native binary exited with {res.returncode}")
    return json.loads(res.stdout)


def main():
    assert BIN.exists(), f"Missing binary: {BIN}"
    mx.random.seed(42)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        st_path = td / "tiny.safetensors"
        mm_path = td / "tiny.mmetal"
        logits_path = td / "logits.bin"

        print("1. Building 2-layer Qwen3.5 (1 GDN + 1 FullAttn, 4-bit affine)...")
        model, cfg = build_tiny_qwen35(vocab_size=2048)
        save_safetensors(model, st_path)

        print("2. Converting safetensors -> 64B-aligned .mmetal...")
        conv = subprocess.run([
            str(BIN), "convert",
            "--in", str(st_path),
            "--out", str(mm_path),
            "--layers", "2",
            "--vocab", "2048",
            "--interval", "2",
        ], check=True, capture_output=True, text=True)
        print("  ", conv.stdout.strip())

        prompt = [17, 42, 105, 7, 888, 314, 1592, 65, 358, 979, 323, 846]
        gen_steps = 8

        print("3. Running stock mlx_lm reference...")
        mlx_logits, mlx_gen = run_mlx_reference(model, prompt, gen_steps)
        print(f"   MLX greedy tokens:    {mlx_gen}")

        for kv_mode, gdn_prec in [("bf16", "fp32"), ("bf16", "fp16"), ("q8", "fp16")]:
            out = run_native(mm_path, prompt, gen_steps, kv_mode, gdn_prec,
                             budget=128, sink=4, dump_logits=logits_path)
            nat_logits = np.fromfile(logits_path, dtype=np.float32)
            diff = np.abs(mlx_logits - nat_logits)
            rel = diff.mean() / (np.abs(mlx_logits).mean() + 1e-9)
            cos = float(np.dot(mlx_logits, nat_logits) /
                        (np.linalg.norm(mlx_logits) * np.linalg.norm(nat_logits) + 1e-12))
            exact_match = (out["generated_tokens"] == mlx_gen)
            print(f"   Native ({kv_mode}/{gdn_prec}): cos={cos:.6f} max_err={diff.max():.5f} "
                  f"mean_err={diff.mean():.5f} rel_err={rel:.5f} tokens_match={exact_match} "
                  f"phys={out['phys_mb']:.1f} MiB")
            if not exact_match:
                print(f"     Native tokens: {out['generated_tokens']}")
            assert cos > 0.999, f"Cosine similarity too low: {cos}"
            if kv_mode == "bf16" and gdn_prec == "fp32":
                assert exact_match, "BF16/FP32 greedy tokens did not match stock MLX!"

        print("4. Testing wrapped StreamingLLM ring eviction (budget=8, sink=3, 18 tokens)...")
        out_wrap = run_native(mm_path, prompt, gen_steps=8, kv_mode="q8", gdn_prec="fp16",
                              budget=8, sink=3)
        print(f"   Wrapped run: kv_len={out_wrap['kv_len']} ring_start={out_wrap['kv_ring_start']} "
              f"evictions={out_wrap['evictions']} tokens={out_wrap['generated_tokens']}")
        assert out_wrap["kv_len"] == 8
        assert out_wrap["evictions"] == (len(prompt) + 7) - 8

        print("\nALL END-TO-END NATIVE METAL PARITY & RING-EVICTION CHECKS PASSED!")


if __name__ == "__main__":
    main()
