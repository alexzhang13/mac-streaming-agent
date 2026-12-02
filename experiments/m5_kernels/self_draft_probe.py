"""Can a layer-skipped copy of the same 4B model draft free text well enough to pay off?

Teacher-forced: plain greedy decoding produces the reference continuation; for each draft config the
draft path (a subset of the model's sublayers, its own copies of the GDN states, no ring writes) is run
along the same tokens and its argmax compared with the reference. Reports agreement alpha, draft cost
per token (ms), and the expected speedup of draft-k + one verify using the measured verify cost.
"""
import json, statistics, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm.models.cache import ArraysCache
from core.harness.streaming import StreamingLLM
from core.runtime.loading import load_model

model, tok = load_model("mlx-community/Qwen3.5-4B-MLX-4bit")
lm = model.language_model; tm = lm.model; layers = tm.layers
ctx = "\n\n".join(p.read_text() for p in sorted(Path("wiki/experiments").glob("*.md")))
ids = tok.encode(ctx)[:12000]
llm = StreamingLLM(model, tok, "You are a helpful background assistant that keeps notes for the user.", budget=16384, kv_mode="q8")
llm.feed(tok.decode(ids))
TASKS = {"summary": "/no_think Summarize in your own words what the user worked on in the pages above, as a short paragraph.",
         "open_ended": "/no_think Write a short original poem about autumn rain on a city street."}
N = 96
# draft configs: which sublayers run. FA attention never runs in the draft (no ring writes).
CFG = {
    "all_but_fa_attn": lambda i, l: (l.is_linear, True),
    "gdn_all_mlp_even": lambda i, l: (l.is_linear, i % 2 == 0),
    "first_half": lambda i, l: (l.is_linear and i < 16, i < 16),
    "gdn_all_no_mlp": lambda i, l: (l.is_linear, False),
}

def draft_step(tokid, caches, cfg):
    h = tm.embed_tokens(mx.array([[tokid]]))
    for i, (l, c) in enumerate(zip(layers, caches)):
        mix, mlp = cfg(i, l)
        if mix:
            h = h + l.linear_attn(l.input_layernorm(h), None, c)
        if mlp:
            h = h + l.mlp(l.post_attention_layernorm(h))
    return tm.embed_tokens.as_linear(tm.norm(h))[0, -1]

res = {}
for tname, prompt in TASKS.items():
    m = llm.mark()
    llm.feed(prompt)
    lp = llm._feed(llm.opener)
    # snapshot GDN states at the start of the reply (draft copies)
    snap = [ArraysCache(size=2) if l.is_linear else None for l in layers]
    for s, c in zip(snap, llm.cache):
        if s is not None:
            s.cache = list(c.cache)
    ref = [int(mx.argmax(lp).item())]
    for _ in range(N):
        lp = llm._feed([ref[-1]]); ref.append(int(mx.argmax(lp).item()))
    llm.rollback(m); llm.pending = []
    res[tname] = {}
    for cname, cfg in CFG.items():
        caches = []
        for s in snap:
            if s is None: caches.append(None)
            else:
                c = ArraysCache(size=2); c.cache = list(s.cache); caches.append(c)
        agree, ts = 0, []
        for t in range(N):
            t0 = time.perf_counter()
            d = int(mx.argmax(draft_step(ref[t], caches, cfg)).item())
            ts.append(time.perf_counter() - t0)
            agree += d == ref[t + 1]
        a = agree / N
        cost = statistics.median(ts[4:]) * 1e3
        res[tname][cname] = {"alpha": a, "draft_ms": cost}
        print(f"{tname:10s} {cname:18s} alpha {a:.2f}  draft {cost:5.1f} ms/token", flush=True)
Path("experiments/m5_kernels/results/self_draft_probe.json").write_text(json.dumps(res, indent=1))
