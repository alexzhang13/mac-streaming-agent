"""Ingest (chunk prefill) time per component, real Qwen3.5-4B at a full 16K Q8 ring, chunk L tokens.
Each component runs alone over all its layers, chained through the hidden state, R chunks per sync;
reported as ms per chunk and achieved TFLOPS of its 4-bit GEMMs (2*L*params)."""
import json, statistics, sys, time
from pathlib import Path
import mlx.core as mx
from mlx.utils import tree_flatten
from core.harness.streaming import StreamingLLM
from core.runtime.loading import load_model
kv = sys.argv[1] if len(sys.argv) > 1 else "q8"
L = int(sys.argv[2]) if len(sys.argv) > 2 else 256
model, tok = load_model("mlx-community/Qwen3.5-4B-MLX-4bit")
ids = tok.encode("\n\n".join(p.read_text() for p in sorted(Path("wiki").rglob("*.md"))))
while len(ids) < 20000: ids += ids
llm = StreamingLLM(model, tok, "You are a helpful background assistant.", budget=16384, kv_mode=kv)
for i in range(0, 17500, 256): mx.eval(llm._feed(ids[i:i + 256]))
lm = model.language_model; tm = lm.model; cache = llm.cache; layers = tm.layers
def nparams(m):  # 4-bit packed: 8 weights per uint32
    return sum(v.size * 8 for k, v in tree_flatten(m.parameters()) if k.endswith("weight") and v.dtype == mx.uint32)
h0 = tm.embed_tokens(mx.array([ids[17600:17600 + L]])); mx.eval(h0)
R = 4
def evict():
    for c in llm.windows: c.evict_for_space(L)
def timeit(step, n=5):
    def run():
        x = h0
        for _ in range(R): x = step(x)
        return x
    for _ in range(2): mx.eval(run())
    ts = []
    for _ in range(n):
        t = time.perf_counter(); mx.eval(run()); ts.append((time.perf_counter() - t) / R)
    return statistics.median(ts) * 1e3
def full(x):
    evict()
    return lm(mx.array([ids[17600:17600 + L]]), cache=cache)[..., :2560] * 0 + x
def gdn(x):
    for l, c in zip(layers, cache):
        if l.is_linear: x = x + l.linear_attn(l.input_layernorm(x), None, c)
    return x
def gdn_proj(x):  # projections only (in/out GEMMs), no recurrence
    for l in layers:
        if l.is_linear:
            a = l.linear_attn; y = l.input_layernorm(x)
            q = a.in_proj_qkv(y); z = a.in_proj_z(y)
            x = x + a.out_proj(z) + (q[..., :2560] * 0)
    return x
def fa(x):
    evict()
    for l, c in zip(layers, cache):
        if not l.is_linear: x = x + l.self_attn(l.input_layernorm(x), "causal", c)
    return x
def fa_proj(x):
    for l in layers:
        if not l.is_linear:
            a = l.self_attn; y = l.input_layernorm(x)
            q = a.q_proj(y); k = a.k_proj(y); v = a.v_proj(y)
            x = x + a.o_proj(q[..., :4096]) + k[..., :1].sum() * 0 + v[..., :1].sum() * 0
    return x
def mlp(x):
    for l in layers: x = x + l.mlp(l.post_attention_layernorm(x))
    return x
def head(x):
    return tm.embed_tokens.as_linear(tm.norm(x[:, -1:]))[..., :2560] * 0 + x
P = {"gdn": sum(nparams(l.linear_attn) for l in layers if l.is_linear), "fa": sum(nparams(l.self_attn) for l in layers if not l.is_linear),
     "mlp": sum(nparams(l.mlp) for l in layers)}
P["gdn_proj"], P["fa_proj"] = P["gdn"], P["fa"]
res = {}
for name, fn in [("full", full), ("mlp", mlp), ("gdn", gdn), ("gdn_proj", gdn_proj), ("fa", fa), ("fa_proj", fa_proj), ("lm_head_last", head)]:
    ms = timeit(fn)
    tf = 2 * L * P[name] / ms / 1e9 if name in P else None
    res[name] = {"ms": ms, "tflops": tf}
    print(f"{name:12s} {ms:7.2f} ms/chunk" + (f"  {tf:5.1f} TFLOPS on its GEMMs" if tf else ""), flush=True)
res.update(L=L, kv=kv)
Path(f"experiments/m5_kernels/results/ingest_component_{kv}_L{L}.json").write_text(json.dumps(res, indent=1))
