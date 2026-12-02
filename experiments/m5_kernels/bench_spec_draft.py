"""Draft-model speculation (Qwen3.5-0.8B drafting for the 4B) in the real StreamingLLM.respond() path.

Same protocol as bench_spec_respond.py: ~20K tokens streamed into a 16K Q8 ring, saved once, every run
restores that state, modes interleave (rotated order per rep), 1 warm-up + R timed reps, seed = rep.
The draft model is warmed on the restored stream before the user turn (untimed: in the agent it catches up
incrementally while idle); the timed respond() includes its catch-up of the new turn.
Configs: plain; lookup-only speculation (the previous harness); lookup + draft model (adaptive k, or a
confidence threshold). Usage: python bench_spec_draft.py [reps] [N] [configs,comma] [tasks,comma]
"""
import json, statistics, sys, time
from pathlib import Path
import mlx.core as mx
from core.harness.speculative import DraftModel
from core.harness.streaming import StreamingLLM
from core.runtime.loading import load_model

R = int(sys.argv[1]) if len(sys.argv) > 1 else 3
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256
SNAP = Path("/private/tmp/claude-501/spec_snapshot_q8.safetensors")
model, tok = load_model("mlx-community/Qwen3.5-4B-MLX-4bit")
dmodel, _ = load_model("mlx-community/Qwen3.5-0.8B-MLX-4bit")
SYSTEM = "You are a helpful background assistant that keeps notes for the user."
TASKS = {
    "code_edit": "/no_think Rewrite the source file above in full, adding a one-line comment above every function definition. Output only the code.",
    "notes_quote": "/no_think From the experiment pages above, list every rejected kernel variant with the exact reason given, quoting the page wording.",
    "summary": "/no_think Summarize in your own words what the user worked on in the pages above, as a short paragraph.",
    "open_ended": "/no_think Write a short original poem about autumn rain on a city street.",
}
CONFIGS = {"plain": None, "lookup": None, "dm_adapt": 0.0, "dm_t0.3": 0.3, "dm_t0.5": 0.5, "dm_t0.7": 0.7}
if len(sys.argv) > 3:
    CONFIGS = {c: CONFIGS[c] for c in sys.argv[3].split(",")}
if len(sys.argv) > 4:
    TASKS = {t: TASKS[t] for t in sys.argv[4].split(",")}
SAMPLING = {"t0.7": {"temp": 0.7, "top_p": 0.8, "top_k": 20}, "greedy": {"temp": 0.0}}

llm = StreamingLLM(model, tok, SYSTEM, budget=16384, kv_mode="q8", sampling=SAMPLING["greedy"])
if not SNAP.exists():
    src = Path("core/harness/fused_decode.py").read_text()
    ids = tok.encode("\n\n".join(p.read_text() for p in sorted(Path("wiki/experiments").glob("*.md"))))
    for i in range(0, 16000, 4000):
        llm.feed(tok.decode(ids[i:i + 4000]))
    llm.feed("Here is a source file the user is editing:\n```python\n" + src + "\n```")
    assert llm.fed > 16384
    llm.save(SNAP)
draft = DraftModel(dmodel, len(llm.sink))
from mlx_lm.sample_utils import make_sampler


def run(cfg, s, prompt, seed):
    llm._draft = None  # keep restore() from resetting our draft; we manage it here
    assert llm.restore(SNAP) == "restored"
    llm.sampling = dict(SAMPLING[s]); llm.sampler = make_sampler(**llm.sampling)
    llm.speculative = cfg != "plain"
    llm._spec = None
    if CONFIGS[cfg] is not None:
        draft.thresh = CONFIGS[cfg]
        draft.reset(); draft.warm(llm.tokens)
        llm._draft = draft
    mx.random.seed(seed)
    llm.feed(prompt)
    n0 = len(llm.tokens)
    t0 = time.perf_counter()
    "".join(llm.respond(max_tokens=N))
    dt = time.perf_counter() - t0
    produced = len(llm.tokens) - n0 - len(llm.opener) + 1
    return produced / dt, llm.tokens[n0:], dict(llm._spec.stats) if llm._spec else {}


res = {}
for task, prompt in TASKS.items():
    for s in SAMPLING:
        cell = {c: [] for c in CONFIGS}
        cell["stats"] = {c: [] for c in CONFIGS}
        outs = {}
        order = list(CONFIGS)
        for rep in range(R + 1):
            for cfg in order[rep % len(order):] + order[:rep % len(order)]:
                tps, toks, st = run(cfg, s, prompt, rep)
                if rep == 0:
                    outs[cfg] = toks
                    continue
                cell[cfg].append(tps)
                cell["stats"][cfg].append(st)
        med = {c: statistics.median(cell[c]) for c in CONFIGS}
        if "plain" in med:
            cell["speedup"] = {c: med[c] / med["plain"] for c in CONFIGS}
        if s == "greedy" and "plain" in outs:
            cell["identical_prefix"] = {c: next((i for i, (x, y) in enumerate(zip(outs["plain"], o)) if x != y), min(len(o), len(outs["plain"])))
                                        for c, o in outs.items()}
            cell["len"] = {c: len(o) for c, o in outs.items()}
        res[f"{task}/{s}"] = cell
        print(f"{task:12s} {s:6s} " + " | ".join(f"{c} {med[c]:6.1f}" + (f" x{cell['speedup'][c]:.2f}" if 'speedup' in cell else "") for c in CONFIGS), flush=True)
res.update(N=N, R=R, peak_gb=mx.get_peak_memory() / 1e9, configs=CONFIGS)
out = Path("experiments/m5_kernels/results/spec_draft_q8.json")
out.write_text(json.dumps(res, indent=1))
print("peak GB", mx.get_peak_memory() / 1e9)
