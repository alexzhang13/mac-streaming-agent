"""Speculative (prompt-lookup + NAX-ring verify) vs plain greedy decode on the real Qwen3.5-4B.

Context: ~15K tokens of this repo's wiki + core code fed once (below the 16K budget, so no eviction
and both modes see identical context). Each task: mark -> feed the task -> greedy decode N tokens ->
rollback; plain and speculative alternate, 2 reps each, after one untimed warm-up per mode.
Reports decode tok/s (excluding the task prompt prefill), token-level agreement with plain greedy,
and acceptance statistics.
"""
import json, statistics, sys
from pathlib import Path
import mlx.core as mx
from core.harness.streaming import StreamingLLM
from core.runtime.loading import load_model
from experiments.m5_kernels.spec_decode import SpecDecoder

kv = sys.argv[1] if len(sys.argv) > 1 else "q8"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
KS = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [15, 31, 63]
model, tok = load_model("mlx-community/Qwen3.5-4B-MLX-4bit")
src = Path("core/harness/fused_decode.py").read_text()
ctx = "\n\n".join(p.read_text() for p in sorted(Path("wiki/experiments").glob("*.md")))
ids = tok.encode(ctx)[:10000]  # + ~3.6K-token source file + task + reply stays under the 16K budget
llm = StreamingLLM(model, tok, "You are a helpful background assistant that keeps notes for the user.", budget=16384, kv_mode=kv)
llm.feed(tok.decode(ids) + "\n\nHere is a source file the user is editing:\n```python\n" + src + "\n```")
print("context tokens:", len(llm.tokens), flush=True)
assert len(llm.tokens) + 600 + N < 16384, "context must stay below the budget (no eviction)"
TASKS = {
    "code_edit": "/no_think Rewrite the source file above in full, adding a one-line comment above every function definition. Output only the code.",
    "notes_quote": "/no_think From the experiment pages above, list every rejected kernel variant with the exact reason given, quoting the page wording.",
    "summary": "/no_think Summarize in your own words what the user worked on in the pages above, as a short paragraph.",
    "open_ended": "/no_think Write a short original poem about autumn rain on a city street.",
}
res, prompts = {}, {}
MODES = ["plain"] + [f"spec{k}" for k in KS]
for name, prompt in TASKS.items():
    r = {m: [] for m in MODES}
    r["acc"] = {m: [] for m in MODES[1:]}
    outs = {}
    for rep in range(3):
        for mode in (MODES if rep % 2 == 0 else MODES[::-1]):
            m = llm.mark()
            llm.feed(prompt)
            if rep == 0 and mode == "plain":
                prompts[name] = llm.tokens + llm.pending + llm.opener  # exact token ids, for llama-server
            dec = SpecDecoder(llm, k=int(mode[4:]) if mode != "plain" else 1)
            toks = dec.generate(N, speculate=(mode != "plain"), record_margin=(rep == 0 and mode == "plain"))
            if rep == 0 and mode == "plain": margins = dec.margins
            llm.rollback(m)
            llm.pending = []
            if rep == 0:
                outs[mode] = toks
                continue  # warm-up
            r[mode].append((len(toks) - 1) / dec.decode_s)
            if mode != "plain":
                r["acc"][mode].append(dict(dec.stats))
    a = outs["plain"]
    best = max(MODES[1:], key=lambda m: statistics.median(r[m]))
    b = outs[best]
    same = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    r["first_divergence"] = same
    r["first_divergence_by_mode"] = {m: next((i for i, (x, y) in enumerate(zip(a, outs[m])) if x != y), min(len(a), len(outs[m]))) for m in MODES[1:]}
    r["plain_top2_margin_at_divergence"] = margins[same - 1] if 0 < same <= len(margins) else None
    assert max(c.offset for c in llm.windows) < 16384
    r["len"] = [len(a), len(b)]
    r["speedup"] = {m: statistics.median(r[m]) / statistics.median(r["plain"]) for m in MODES[1:]}
    r["sample"] = tok.decode(a[:80])
    res[name] = r
    print(f"{name:12s} plain {statistics.median(r['plain']):.1f} tok/s | " + " | ".join(
        f"{m} {statistics.median(r[m]):.1f} (x{r['speedup'][m]:.2f}, acc {r['acc'][m][-1]['accepted']}/{r['acc'][m][-1]['drafted']}, same {r['first_divergence_by_mode'][m]}/{len(a)})" for m in MODES[1:])
        + f" | plain top-2 gap at first divergence {r['plain_top2_margin_at_divergence']}", flush=True)
res.update(kv=kv, N=N, KS=KS, ctx_tokens=len(llm.tokens), peak_gb=mx.get_peak_memory() / 1e9)
Path(f"experiments/m5_kernels/results/spec_decode_{kv}.json").write_text(json.dumps(res, indent=1))
Path("experiments/m5_kernels/results/spec_prompts.json").write_text(json.dumps(prompts))
