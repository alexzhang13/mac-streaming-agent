"""Fewer weight bits: re-quantize the loaded Qwen3.5-4B 4-bit weights to `bits` (dequantize -> quantize,
group 64, in memory) and measure 16K steady-state decode and ingest plus quality vs the 4-bit model.

Quality: teacher-forced NLL on held-out wiki text (2,048 tokens, after a 14K-token stream) and top-1
agreement with the 4-bit model. Speed: StreamingLLM Q8 ring, 16K budget, greedy respond(256), 3 interleaved
reps after a warm-up; ingest = one 1,024-token user turn at a full ring.
Run: python lowbit_probe.py [bits=3]
"""
import json, statistics, sys, time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from core.harness.streaming import StreamingLLM
from core.runtime.loading import load_model

BITS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"
SYS = "You are a helpful background assistant that keeps notes for the user."


def requant(model, bits):
    n = 0
    for _, m in model.named_modules():
        if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding)) and m.bits != bits:
            w = mx.dequantize(m.weight, m.scales, m.biases, m.group_size, m.bits)
            m.weight, m.scales, m.biases = mx.quantize(w, m.group_size, bits)
            m.bits = bits
            mx.eval(m.weight, m.scales, m.biases)
            n += 1
    return n


def nbytes(model):
    return sum(v.nbytes for _, v in tree_flatten(model.parameters()))


m4, tok = load_model(REPO)
mlo, _ = load_model(REPO)
print("requantized", requant(mlo, BITS), "modules; weights", nbytes(m4) / 1e9, "->", nbytes(mlo) / 1e9, "GB", flush=True)

text = "\n\n".join(p.read_text() for p in sorted(Path("wiki/experiments").glob("*.md")))
ids = tok.encode(text)
ctx, held = ids[:14000], ids[14000:16048]

# quality: teacher-forced over held-out tokens after the same 14K context
def tf(model):
    llm = StreamingLLM(model, tok, SYS, budget=16384, kv_mode="q8", sampling={"temp": 0.0}, speculative=False)
    llm._feed(llm.sink + ctx)
    lps, tops = [], []
    for i in range(0, len(held) - 1, 256):
        chunk = held[i:i + 257]
        for c in llm.windows:
            c.evict_for_space(len(chunk) - 1)
        lg = llm.model(mx.array([chunk[:-1]]), cache=llm.cache)[0].astype(mx.float32)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        lps.append(mx.take_along_axis(lp, mx.array(chunk[1:])[:, None], axis=-1)[:, 0])
        tops.append(mx.argmax(lg, axis=-1))
        mx.eval(lps[-1], tops[-1])
    return mx.concatenate(lps), mx.concatenate(tops)

l4, t4 = tf(m4)
ll, tl = tf(mlo)
q = {"ppl_4bit": float(mx.exp(-l4.mean()).item()), f"ppl_{BITS}bit": float(mx.exp(-ll.mean()).item()),
     "top1_agree": float((t4 == tl).astype(mx.float32).mean().item()), "tokens": int(l4.size)}
print("quality", q, flush=True)

# speed at the 16K steady state
P = "/no_think Write a short original poem about autumn rain on a city street."
turn = tok.decode(ids[16048:17072])
llms = {}
for name, model in (("4bit", m4), (f"{BITS}bit", mlo)):
    llm = StreamingLLM(model, tok, SYS, budget=16384, kv_mode="q8", sampling={"temp": 0.0}, speculative=False)
    for i in range(0, 16000, 4000):
        llm.feed(tok.decode(ids[i:i + 4000]))
    llm.save(f"/private/tmp/claude-501/lowbit_{name}.safetensors")
    llms[name] = llm
res = {k: {"decode": [], "ingest": []} for k in llms}
for rep in range(4):
    for name in (list(llms) if rep % 2 == 0 else list(llms)[::-1]):
        llm = llms[name]
        llm.restore(f"/private/tmp/claude-501/lowbit_{name}.safetensors")
        n = len(tok.encode(turn))
        t = time.perf_counter(); llm.feed(turn); ti = time.perf_counter() - t
        llm.feed(P); n0 = len(llm.tokens)
        t = time.perf_counter(); "".join(llm.respond(256)); td = time.perf_counter() - t
        if rep:
            res[name]["ingest"].append(n / ti); res[name]["decode"].append((len(llm.tokens) - n0) / td)
for k, v in res.items():
    print(k, "decode", round(statistics.median(v["decode"]), 1), "tok/s | ingest", round(statistics.median(v["ingest"]), 1), "tok/s", flush=True)
out = {"bits": BITS, "quality": q, "speed": res, "weights_gb": {"4bit": nbytes(m4) / 1e9, f"{BITS}bit": nbytes(mlo) / 1e9},
       "peak_gb": mx.get_peak_memory() / 1e9}
Path(f"experiments/m5_kernels/results/lowbit_{BITS}.json").write_text(json.dumps(out, indent=1))
print("peak GB", out["peak_gb"])
