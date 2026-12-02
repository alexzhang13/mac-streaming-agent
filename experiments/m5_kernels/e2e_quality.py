"""Teacher-forced quality check of the fused NAX ring prefill on the real Qwen3.5-4B-MLX-4bit.

Three StreamingLLM streams are fed the same tokens in lockstep (chunks of L, 16K ring, wrapped):
  A = NAX prefill ON, B = OFF (old materializing path), C = OFF again (determinism control).
Per position: NLL of the true next token, top-1 prediction, and KL(B || A), KL(B || C).
Reports perplexity per stream, mean/p99/max KL, and top-1 agreement. One model copy in memory.

Run: PYTHONPATH=. uv run python experiments/m5_kernels/e2e_quality.py [kv_modes] [L] [n_tokens]
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx

from core.harness.streaming import RingSinkCache, StreamingLLM
from core.monitor import process_bytes
from core.runtime.loading import load_model

REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
OUT = Path(__file__).parent / "results"


def corpus_tokens(tok, n):
    files = sorted(Path("core").rglob("*.py")) + sorted(Path("wiki").rglob("*.md"))
    ids = tok.encode("\n\n".join(p.read_text() for p in files))
    while len(ids) < n + 1:
        ids = ids + ids
    return ids[: n + 1]


_orig_attend = RingSinkCache.attend


def _attend_ref(self, q_rot, scale, mask=None):
    """fp32 reference: materialize the logical ring and run SDPA in float32 (L > 1 only)."""
    if getattr(self, "_fp32_ref", False) and q_rot.shape[2] > 1:
        if self.last_write_dep is not None:
            mx.eval(self.last_write_dep)
            self.last_write_dep = None
        k_un, v = self.export_logical()
        k = self.rope(k_un.astype(mx.float32), offset=0)
        out = mx.fast.scaled_dot_product_attention(
            q_rot.astype(mx.float32), k, v.astype(mx.float32), scale=scale, mask=mask
        )
        return out.astype(q_rot.dtype)
    return _orig_attend(self, q_rot, scale, mask)


RingSinkCache.attend = _attend_ref


def stream(model, tok, kv, nax, ref=False):
    llm = StreamingLLM(model, tok, "You are a helpful background assistant.", budget=16384, kv_mode=kv)
    for c in llm.cache:
        if isinstance(c, RingSinkCache):
            c.use_nax_prefill = nax
            c._fp32_ref = ref
    # feed the system-prompt sink first (as the harness does before any user text)
    llm._feed(llm.pending)
    llm.pending = []
    return llm


def step(llm, chunk):
    for c in llm.windows:
        c.evict_for_space(len(chunk))
    logits = llm.model(mx.array([chunk]), cache=llm.cache)[0].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return lp


def main():
    kvs = sys.argv[1].split(",") if len(sys.argv) > 1 else ["bf16", "q8", "q4"]
    L = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 24576
    model, tok = load_model(REPO)
    ids = corpus_tokens(tok, n)
    results = {"model": REPO, "L": L, "n_tokens": n, "budget": 16384, "modes": []}
    for kv in kvs:
        A, B, C = (stream(model, tok, kv, True), stream(model, tok, kv, False), stream(model, tok, kv, False))
        R = stream(model, tok, kv, False, ref=True)
        nll = {"on": [], "off": [], "off2": [], "ref_fp32": []}
        kl_ab, kl_cb, top_ab, top_cb = [], [], [], []
        kl_ra, kl_rb, top_ra, top_rb = [], [], [], []
        t0 = time.time()
        for i in range(0, n, L):
            chunk = ids[i : i + L]
            target = mx.array(ids[i + 1 : i + 1 + len(chunk)])
            lps = {k: step(s, chunk) for k, s in (("on", A), ("off", B), ("off2", C), ("ref_fp32", R))}
            for k, lp in lps.items():
                nll[k] += (-mx.take_along_axis(lp, target[:, None], axis=-1)[:, 0]).tolist()
            pb = mx.exp(lps["off"])
            kl_ab += mx.sum(pb * (lps["off"] - lps["on"]), axis=-1).tolist()
            kl_cb += mx.sum(pb * (lps["off"] - lps["off2"]), axis=-1).tolist()
            top_ab += (mx.argmax(lps["on"], -1) == mx.argmax(lps["off"], -1)).tolist()
            top_cb += (mx.argmax(lps["off2"], -1) == mx.argmax(lps["off"], -1)).tolist()
            pr = mx.exp(lps["ref_fp32"])
            kl_ra += mx.sum(pr * (lps["ref_fp32"] - lps["on"]), axis=-1).tolist()
            kl_rb += mx.sum(pr * (lps["ref_fp32"] - lps["off"]), axis=-1).tolist()
            top_ra += (mx.argmax(lps["on"], -1) == mx.argmax(lps["ref_fp32"], -1)).tolist()
            top_rb += (mx.argmax(lps["off"], -1) == mx.argmax(lps["ref_fp32"], -1)).tolist()
            if process_bytes() > 9 * 2**30:
                raise SystemExit("footprint over 9 GiB; stopping")
        def q(xs, p):
            s = sorted(xs)
            return s[min(len(s) - 1, int(p * len(s)))]
        r = {
            "kv": kv,
            "ppl": {k: math.exp(sum(v) / len(v)) for k, v in nll.items()},
            "ppl_after_wrap": {k: math.exp(sum(v[16384:]) / max(1, len(v[16384:]))) for k, v in nll.items()},
            "kl_on_vs_off": {"mean": sum(kl_ab) / len(kl_ab), "p99": q(kl_ab, 0.99), "max": max(kl_ab)},
            "kl_off2_vs_off": {"mean": sum(kl_cb) / len(kl_cb), "p99": q(kl_cb, 0.99), "max": max(kl_cb)},
            "top1_agree_on_vs_off": sum(top_ab) / len(top_ab),
            "top1_agree_off2_vs_off": sum(top_cb) / len(top_cb),
            "kl_ref_vs_on": {"mean": sum(kl_ra) / len(kl_ra), "p99": q(kl_ra, 0.99), "max": max(kl_ra)},
            "kl_ref_vs_off": {"mean": sum(kl_rb) / len(kl_rb), "p99": q(kl_rb, 0.99), "max": max(kl_rb)},
            "top1_agree_on_vs_ref": sum(top_ra) / len(top_ra),
            "top1_agree_off_vs_ref": sum(top_rb) / len(top_rb),
            "seconds": time.time() - t0,
        }
        results["modes"].append(r)
        print(json.dumps(r), flush=True)
        del A, B, C, R
        mx.clear_cache()
        OUT.mkdir(exist_ok=True)
        (OUT / f"e2e_quality_L{L}.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
