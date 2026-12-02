"""Decode time per component of the real Qwen3.5-4B at a full 16K Q8 ring, against bandwidth floors.

Each component runs alone over all its layers, chained through the hidden state as in the model,
for R tokens per eval (no per-token sync), so its ms/token is GPU time plus encode overhead. The
bytes column counts weights read and cache/state read (+ written for GDN state).
"""
import json, statistics, sys, time
from pathlib import Path
import mlx.core as mx
from mlx.utils import tree_flatten
from core.harness.streaming import StreamingLLM
from core.runtime.loading import load_model

kv = sys.argv[1] if len(sys.argv) > 1 else "q8"
model, tok = load_model("mlx-community/Qwen3.5-4B-MLX-4bit")
ids = tok.encode("\n\n".join(p.read_text() for p in sorted(Path("wiki").rglob("*.md"))))
while len(ids) < 20000: ids += ids
llm = StreamingLLM(model, tok, "You are a helpful background assistant.", budget=16384, kv_mode=kv)
for i in range(0, 17500, 256):
    mx.eval(llm._feed(ids[i:i + 256]))
lm = model.language_model; tm = lm.model; cache = llm.cache; layers = tm.layers
nb = lambda m: sum(v.nbytes for _, v in tree_flatten(m.parameters()))

def evict():
    for c in llm.windows: c.evict_for_space(1)

h0 = tm.embed_tokens(mx.array([[1000]])); mx.eval(h0)
R = 32
def timeit(step, n=7):
    def run():
        x = h0
        for _ in range(R):
            x = step(x)
        return x
    for _ in range(2): mx.eval(run())
    ts = []
    for _ in range(n):
        t = time.perf_counter(); mx.eval(run()); ts.append((time.perf_counter() - t) / R)
    return statistics.median(ts) * 1e3

def full(x):
    evict()
    return lm(mx.array([[1000]]), cache=cache)[:, -1:, :2560] * 0 + x  # keep chain
def gdn(x):
    for l, c in zip(layers, cache):
        if l.is_linear: x = x + l.linear_attn(l.input_layernorm(x), None, c)
    return x
def fa(x):
    evict()
    for l, c in zip(layers, cache):
        if not l.is_linear: x = x + l.self_attn(l.input_layernorm(x), None, c)
    return x
def mlp(x):
    for l in layers: x = x + l.mlp(l.post_attention_layernorm(x))
    return x
def head(x):
    return tm.embed_tokens.as_linear(tm.norm(x))[..., :2560] * 0 + x

gdn_w = sum(nb(l.linear_attn) for l in layers if l.is_linear)
fa_w = sum(nb(l.self_attn) for l in layers if not l.is_linear)
mlp_w = sum(nb(l.mlp) for l in layers)
head_w = nb(tm.embed_tokens)
gdn_state = sum(c[1].nbytes * 2 + c[0].nbytes * 2 for l, c in zip(layers, cache) if l.is_linear)
fa_cache = 0
for l, c in zip(layers, cache):
    if not l.is_linear:
        fa_cache += sum(v.nbytes for v in c.state if v is not None) if hasattr(c, "state") else 0
res = {}
for name, fn, by in [("full", full, None), ("gdn", gdn, gdn_w + gdn_state), ("fa", fa, fa_w + fa_cache), ("mlp", mlp, mlp_w), ("lm_head", head, head_w)]:
    ms = timeit(fn)
    res[name] = {"ms": ms, "bytes": by, "GBps": (by / ms / 1e6) if by else None}
    print(name, f"{ms:.2f} ms", f"{by/1e6:.0f} MB" if by else "", f"{by/ms/1e6:.0f} GB/s" if by else "", flush=True)
res["sum_parts_ms"] = sum(res[k]["ms"] for k in ("gdn", "fa", "mlp", "lm_head"))
res.update(kv=kv, gdn_state_bytes=gdn_state, fa_cache_bytes=fa_cache, R=R, peak_gb=mx.get_peak_memory() / 1e9)
print(json.dumps(res, indent=1))
Path(f"experiments/m5_kernels/results/decode_component_{kv}.json").write_text(json.dumps(res, indent=1))
