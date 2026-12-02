"""The agent's real decode path, StreamingLLM.respond, with and without speculation (core/harness/speculative.py).

Steady state: ~20K tokens are streamed into a 16K Q8 ring (it wraps and evicts), the stream is saved once,
and every run restores that exact state, so plain and speculative runs start identical. Each task is fed
as a user turn and answered with respond(max_tokens=N). Sampling: the harness default (temp 0.7, top-p 0.8,
top-k 20; speculation is lossless for it) and greedy. Modes interleave; 1 warm-up + 3 timed reps per cell,
seed = rep. Decode tok/s = produced tokens / respond() wall time (includes the 2-token opener feed).
"""
import json, statistics, sys, time
from pathlib import Path
import mlx.core as mx
from core.harness.streaming import StreamingLLM
from core.runtime.loading import load_model

kv = sys.argv[1] if len(sys.argv) > 1 else "q8"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
SNAP = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/tmp/spec_snapshot.safetensors")
model, tok = load_model("mlx-community/Qwen3.5-4B-MLX-4bit")
SYSTEM = "You are a helpful background assistant that keeps notes for the user."
src = Path("core/harness/fused_decode.py").read_text()
ctx = "\n\n".join(p.read_text() for p in sorted(Path("wiki/experiments").glob("*.md")))
ids = tok.encode(ctx)
TASKS = {
    "code_edit": "/no_think Rewrite the source file above in full, adding a one-line comment above every function definition. Output only the code.",
    "notes_quote": "/no_think From the experiment pages above, list every rejected kernel variant with the exact reason given, quoting the page wording.",
    "summary": "/no_think Summarize in your own words what the user worked on in the pages above, as a short paragraph.",
    "open_ended": "/no_think Write a short original poem about autumn rain on a city street.",
}
SAMPLING = {"t0.7": {"temp": 0.7, "top_p": 0.8, "top_k": 20}, "greedy": {"temp": 0.0}}

llms = {(s, sp): StreamingLLM(model, tok, SYSTEM, budget=16384, kv_mode=kv, sampling=cfg, speculative=sp)
        for s, cfg in SAMPLING.items() for sp in (False, True)}
base = llms[("greedy", False)]
for i in range(0, 16000, 4000):  # stream ~16K tokens of notes, then the source file: the ring wraps
    base.feed(tok.decode(ids[i:i + 4000]))
base.feed("Here is a source file the user is editing:\n```python\n" + src + "\n```")
print("fed", base.fed, "tokens; ring holds", base.context, flush=True)
assert base.fed > 16384, "the ring must have wrapped"
base.save(SNAP)
del base  # only the save matters; every run restores it
res = {}
for (s, sp), llm in llms.items():
    pass
for task, prompt in TASKS.items():
    for s in SAMPLING:
        cell = {"plain": [], "spec": [], "stats": []}
        outs = {}
        for rep in range(4):
            for sp in ((False, True) if rep % 2 == 0 else (True, False)):
                llm = llms[(s, sp)]
                assert llm.restore(SNAP) == "restored"
                mx.random.seed(rep)
                llm.feed(prompt)
                n0 = len(llm.tokens)
                t0 = time.perf_counter()
                text = "".join(llm.respond(max_tokens=N))
                dt = time.perf_counter() - t0
                produced = len(llm.tokens) - n0 - len(llm.opener) + 1
                if rep == 0:
                    outs["spec" if sp else "plain"] = llm.tokens[n0:]
                    continue
                cell["spec" if sp else "plain"].append(produced / dt)
                if sp:
                    cell["stats"].append(dict(llm._spec.stats))
                    llm._spec.stats = {k: 0 for k in llm._spec.stats}
        cell["speedup"] = statistics.median(cell["spec"]) / statistics.median(cell["plain"])
        if s == "greedy":
            a, b = outs["plain"], outs["spec"]
            cell["identical_prefix"] = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            cell["len"] = [len(a), len(b)]
        res[f"{task}/{s}"] = cell
        st = cell["stats"][-1]
        print(f"{task:12s} {s:6s} plain {statistics.median(cell['plain']):6.1f} | spec {statistics.median(cell['spec']):6.1f} tok/s "
              f"x{cell['speedup']:.2f} | acc {st['accepted']}/{st['drafted']} in {st['verify']} verifies"
              + (f" | greedy identical prefix {cell['identical_prefix']}/{cell['len']}" if s == "greedy" else ""), flush=True)
res.update(kv=kv, N=N, peak_gb=mx.get_peak_memory() / 1e9)
Path(f"experiments/m5_kernels/results/spec_respond_{kv}.json").write_text(json.dumps(res, indent=1))
