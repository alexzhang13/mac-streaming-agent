"""Cost of one forward over L tokens at a full 16K ring (real Qwen3.5-4B), L = 1..32, rolled back each time.
This is the price of verifying L-1 drafted tokens; the ring prefill kernels make it nearly flat in L."""
import json, statistics, sys, time
from pathlib import Path
import mlx.core as mx
from core.harness.streaming import StreamingLLM
from core.runtime.loading import load_model
kv = sys.argv[1] if len(sys.argv) > 1 else "q8"
model, tok = load_model("mlx-community/Qwen3.5-4B-MLX-4bit")
ids = tok.encode("\n\n".join(p.read_text() for p in sorted(Path("wiki").rglob("*.md"))))
while len(ids) < 20000: ids += ids
llm = StreamingLLM(model, tok, "You are a helpful background assistant.", budget=16384, kv_mode=kv)
for i in range(0, 17500, 256): mx.eval(llm._feed(ids[i:i + 256]))
Ls = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
res = {L: [] for L in Ls}
for rep in range(6):
    for L in (Ls if rep % 2 == 0 else Ls[::-1]):
        m = llm.mark()
        toks = ids[17500 + rep: 17500 + rep + L]
        t = time.perf_counter(); llm._feed(toks); dt = time.perf_counter() - t
        llm.rollback(m)
        if rep: res[L].append(dt * 1e3)
out = {L: statistics.median(v) for L, v in res.items()}
for L, ms in out.items(): print(f"L={L:3d} {ms:6.2f} ms  x{ms/out[1]:.2f} of one token", flush=True)
Path(f"experiments/m5_kernels/results/verify_cost_{kv}.json").write_text(json.dumps({"kv": kv, "ms": out, "raw": res}, indent=1))
