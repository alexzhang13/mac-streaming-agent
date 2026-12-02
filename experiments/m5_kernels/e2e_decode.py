"""Decode throughput of the real Qwen3.5-4B-MLX-4bit at a full 16K context, per KV mode (interleaved reps)."""
import json, statistics, sys, time
from pathlib import Path
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from core.harness.streaming import StreamingLLM
from core.runtime.loading import load_model

REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
model, tok = load_model(REPO)
text = "\n\n".join(p.read_text() for p in sorted(Path("wiki").rglob("*.md")))
ids = tok.encode(text)
while len(ids) < 40000:
    ids += ids
modes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["bf16", "q8", "q4", "stock"]
N, REPS = 256, 3
streams = {}
for m in modes:
    if m == "stock":
        c = make_prompt_cache(model)
        for i in range(0, 16384, 256):
            mx.eval(model(mx.array([ids[i:i + 256]]), cache=c))
        streams[m] = ("stock", c)
    else:
        llm = StreamingLLM(model, tok, "You are a helpful background assistant.", budget=16384, kv_mode=m)
        for i in range(0, 18000, 256):
            mx.eval(llm._feed(ids[i:i + 256]))
        streams[m] = ("ring", llm)

def decode(kind, s, n):
    nxt = ids[0]
    t0 = time.perf_counter()
    for _ in range(n):
        if kind == "stock":
            lp = model(mx.array([[nxt]]), cache=s)[0, -1]
        else:
            lp = s._feed([nxt])[0]
        nxt = int(mx.argmax(lp).item())
    return n / (time.perf_counter() - t0)

for m, (k, s) in streams.items():
    decode(k, s, 16)  # warm-up
res = {m: [] for m in modes}
for r in range(REPS):
    for m in (modes if r % 2 == 0 else modes[::-1]):
        k, s = streams[m]
        res[m].append(decode(k, s, N))
        print(m, r, f"{res[m][-1]:.1f} tok/s", flush=True)
out = {m: {"median": statistics.median(v), "trials": v} for m, v in res.items()}
print(json.dumps({m: round(v["median"], 2) for m, v in out.items()}))
Path("experiments/m5_kernels/results/e2e_decode.json").write_text(json.dumps({"model": REPO, "depth": 16384, "n_tokens": N, "modes": out}, indent=1))
