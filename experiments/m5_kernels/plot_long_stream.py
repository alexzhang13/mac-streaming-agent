"""fig29: throughput vs stream length — bounded ring + our kernels vs growing-cache baselines.

Ours / stock mlx-lm / ring + stock attention: the eval session's context sweep
(experiments/benchmarks/results/streaming_suite/paper/context_sweep/, profile_context.py: ~3.2K-token
turns of real ProAgentBench desktop text, decode = median of the last 48 of 64 greedy tokens).
llama.cpp (5b1ba66, Q4_K_M, flash attention): llama-bench at depth d, ingest of one 256-token chunk
(-p 256 -b 256 -ub 256) and decode (-n 64 at 32K+, -n 128 at 16K); e2e_llamacpp.jsonl + llamacpp_long_context.jsonl.
Run: uv run --with matplotlib python experiments/m5_kernels/plot_long_stream.py
"""
import json
import shutil
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parents[2]
SW = ROOT / "experiments/benchmarks/results/streaming_suite/paper/context_sweep"
RES = Path(__file__).parent / "results"
FIG = Path(__file__).parent / "figures"
PAPER = ROOT / "wiki/report/figures"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
})
SERIES = [  # (file, label, color, style)
    ("ring_q8", "Ours: 16K Q8 ring + NAX ring kernels (bounded)", "#2a78d6", "-"),
    ("ring_q8_stock", "16K Q8 ring + stock MLX attention (bounded)", "#6250d6", "--"),
    ("stock_bf16", "stock mlx-lm, growing bf16 KV", "#eb6834", "-"),
    ("stock_q8", "stock mlx-lm, growing Q8 KV", "#eb6834", ":"),
]


def llama():
    pts = {}
    for f in ("e2e_llamacpp.jsonl", "llamacpp_long_context.jsonl"):
        p = RES / f
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r["type_k"] not in ("q8_0", "f16"):
                continue
            key = (r["type_k"], r["n_depth"])
            d = pts.setdefault(key, {})
            if r["n_gen"]:
                d["decode"] = r["avg_ts"]
            elif r["n_batch"] == 256:
                d["ingest"] = r["avg_ts"]
    return pts


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8))
    for name, lab, col, ls in SERIES:
        d = json.loads((SW / f"{name}.json").read_text())["points"]
        x = [p["fed_tokens"] / 1000 for p in d]
        a.plot(x, [p["decode_tok_s"] for p in d], color=col, ls=ls, lw=2, label=lab)
        b.plot(x, [p["prefill_tok_s_segment"] for p in d], color=col, ls=ls, lw=2, label=lab)
    lp = llama()
    for kvt, mk, lab in (("q8_0", "s", "llama.cpp, growing q8_0 KV"), ("f16", "D", "llama.cpp, growing f16 KV")):
        xs = sorted(dd for (t, dd) in lp if t == kvt)
        if not xs:
            continue
        a.plot([x / 1000 for x in xs], [lp[(kvt, x)].get("decode") for x in xs], color="#eda100", marker=mk, ms=6,
               lw=1.5, ls="-" if kvt == "q8_0" else ":", label=lab)
        b.plot([x / 1000 for x in xs], [lp[(kvt, x)].get("ingest") for x in xs], color="#eda100", marker=mk, ms=6,
               lw=1.5, ls="-" if kvt == "q8_0" else ":", label=lab)
    a.set_title("Decode speed as the stream grows", loc="left", fontsize=10.5, color=INK)
    a.set_ylabel("decode tokens / s")
    b.set_title("Ingest speed as the stream grows", loc="left", fontsize=10.5, color=INK)
    b.set_ylabel("ingest tokens / s (256-token chunks)")
    for ax in (a, b):
        ax.set_xlabel("tokens streamed so far (thousands)")
        ax.set_ylim(bottom=0)
    a.legend(fontsize=7.8, loc="lower left")
    fig.text(0.01, -0.04, "Apple M5, 32 GB. Qwen3.5-4B: MLX 4-bit (group 64) / llama.cpp Q4_K_M (not weight-identical). "
             "Ring configs attend to the last 16K tokens (StreamingLLM window); growing caches attend to everything. "
             "MLX series: context sweep of the eval session; llama.cpp: llama-bench at depth.", fontsize=7.2, color=INK2)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "fig29_m5_long_stream.png", dpi=180, bbox_inches="tight")
    if PAPER.exists():
        shutil.copy(FIG / "fig29_m5_long_stream.png", PAPER / "fig29_m5_long_stream.png")
    print("wrote fig29")


if __name__ == "__main__":
    main()
