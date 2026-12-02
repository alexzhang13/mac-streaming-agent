"""Verify + time the opt-in fused decode path (core/harness/fused_decode.py) on the real Qwen3.5-4B.

One model copy: run the stock path, record teacher-forced log-probs (prefill + 64 decode steps at a
full 16K Q8 ring) and decode speed; then install the fused path in place, replay the identical token
sequence from a fresh stream, and compare (KL, top-1, PPL) and speed. Decode speed: 3 reps x 256
tokens after warm-up, alternating is impossible with one copy, so reps are back to back per mode.
"""

import json
import math
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

from core.harness.fused_decode import install_fused_decode
from core.harness.streaming import StreamingLLM
from core.runtime.loading import load_model

kv = sys.argv[1] if len(sys.argv) > 1 else "q8"
model, tok = load_model("mlx-community/Qwen3.5-4B-MLX-4bit")
ids = tok.encode("\n\n".join(p.read_text() for p in sorted(Path("core").rglob("*.py")) + sorted(Path("wiki").rglob("*.md"))))
while len(ids) < 20000:
    ids += ids
PRE, DEC = 17000, 64


def run(tag):
    llm = StreamingLLM(model, tok, "You are a helpful background assistant.", budget=16384, kv_mode=kv)
    for i in range(0, PRE, 256):
        mx.eval(llm._feed(ids[i : min(i + 256, PRE)]))
    lps = []
    for t in range(DEC):  # teacher-forced decode
        lps.append(llm._feed([ids[PRE + t]])[0].astype(mx.float32))
    mx.eval(lps)
    # speed: greedy decode
    nxt = int(mx.argmax(lps[-1]).item())
    for _ in range(16):
        nxt = int(mx.argmax(llm._feed([nxt])[0]).item())
    reps = []
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(256):
            nxt = int(mx.argmax(llm._feed([nxt])[0]).item())
        reps.append(256 / (time.perf_counter() - t0))
    print(f"[{tag}] decode {statistics.median(reps):.2f} tok/s {['%.2f' % r for r in reps]}", flush=True)
    return mx.stack(lps), reps


lp_a, rep_a = run("stock")
mx.clear_cache()
n = install_fused_decode(model)
print(f"fused path installed on {n} modules", flush=True)
lp_b, rep_b = run("fused")
pa = mx.exp(lp_a)
kl = mx.sum(pa * (lp_a - lp_b), axis=-1)
tgt = mx.array(ids[PRE + 1 : PRE + 1 + DEC])
nll = lambda lp: -mx.take_along_axis(lp, tgt[:, None], axis=-1)[:, 0]
res = {
    "kv": kv,
    "decode_tok_s": {"stock": rep_a, "fused": rep_b},
    "speedup": statistics.median(rep_b) / statistics.median(rep_a),
    "kl_mean": kl.mean().item(), "kl_max": kl.max().item(),
    "top1_agree": (mx.argmax(lp_a, -1) == mx.argmax(lp_b, -1)).mean().item(),
    "ppl_stock": math.exp(nll(lp_a).mean().item()), "ppl_fused": math.exp(nll(lp_b).mean().item()),
}
print(json.dumps(res), flush=True)
Path(f"experiments/m5_kernels/results/e2e_fused_decode_{kv}.json").write_text(json.dumps(res, indent=1))
