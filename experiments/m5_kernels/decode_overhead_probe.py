"""Real Qwen3.5-4B decode at 16K: how much of a token is CPU graph construction vs GPU time?"""
import time, statistics
from pathlib import Path
import mlx.core as mx
from core.harness.streaming import StreamingLLM
from core.runtime.loading import load_model
model, tok = load_model("mlx-community/Qwen3.5-4B-MLX-4bit")
ids = tok.encode("\n\n".join(p.read_text() for p in sorted(Path("wiki").rglob("*.md"))))
llm = StreamingLLM(model, tok, "You are a helpful background assistant.", budget=16384, kv_mode="q8")
for i in range(0, 18000, 256):
    mx.eval(llm._feed(ids[i:i + 256]))
cache = llm.cache
def build(tokid):
    for c in llm.windows:
        c.evict_for_space(1)
    return model(mx.array([[tokid]]), cache=cache)[:, -1, :]
nxt = 1000
# warm
for _ in range(8):
    lg = build(nxt); mx.eval(lg); nxt = int(mx.argmax(lg).item())
b_t, e_t, tot = [], [], []
for _ in range(64):
    t0 = time.perf_counter(); lg = build(nxt); t1 = time.perf_counter()
    mx.eval(lg); t2 = time.perf_counter(); nxt = int(mx.argmax(lg).item()); t3 = time.perf_counter()
    b_t.append(t1 - t0); e_t.append(t2 - t1); tot.append(t3 - t0)
print(f"sync loop: build {statistics.median(b_t)*1e3:.2f} ms | eval {statistics.median(e_t)*1e3:.2f} ms | total {statistics.median(tot)*1e3:.2f} ms -> {1/statistics.median(tot):.1f} tok/s")
# pipelined: build token t+1 from the lazy argmax of t while the GPU runs t (mlx_lm generate_step style)
y = mx.argmax(build(nxt), axis=-1); mx.async_eval(y)
t0 = time.perf_counter(); n = 128
for _ in range(n):
    nxt_lazy = y
    y = mx.argmax(model(nxt_lazy.reshape(1, 1), cache=cache)[:, -1, :], axis=-1) if not llm.windows else None
    if y is None:
        for c in llm.windows: c.evict_for_space(1)
        y = mx.argmax(model(nxt_lazy.reshape(1, 1), cache=cache)[:, -1, :], axis=-1)
    mx.async_eval(y)
    _ = nxt_lazy.item()
mx.eval(y)
dt = (time.perf_counter() - t0) / n
print(f"pipelined (async_eval, lazy token): {dt*1e3:.2f} ms/token -> {1/dt:.1f} tok/s")
