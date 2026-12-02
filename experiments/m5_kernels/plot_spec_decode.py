"""Figures for NAX-verified speculative decoding and the decode breakdown (real Qwen3.5-4B, M5).

Reads results/spec_decode_q8.json, llamacpp_spec.json, verify_cost_q8.json, llamacpp_verify_cost.jsonl,
decode_component_q8.json. Writes fig22 (speculative decode) and fig27 (decode breakdown).
Run: uv run --with matplotlib python experiments/m5_kernels/plot_spec_decode.py
"""

from __future__ import annotations

import json
import shutil
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).parent / "results"
FIG = Path(__file__).parent / "figures"
PAPER = Path(__file__).parents[2] / "wiki/report/figures"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# fixed categorical order (same palette as plot_m5_suite.py)
C = {"llama": "#eda100", "llama_spec": "#c98a00", "ours": "#a9c6ec", "ours_spec": "#2a78d6", "harness": "#eb6834"}
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
})
TASK = {"code_edit": "Rewrite a source file\n(copy-heavy)", "notes_quote": "Quote rejected variants\nfrom notes",
        "summary": "Summarize notes\n(own words)", "open_ended": "Write a poem\n(nothing to copy)"}
FOOT = ("Apple M5 (10-core GPU, 32 GB). Qwen3.5-4B 4-bit (MLX) / Q4_K_M (llama.cpp 5b1ba66), Q8 KV, 16K budget, "
        "~14.4K-token context, identical prompt token ids, greedy, ≤256 tokens.")


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, dpi=180, bbox_inches="tight")
    plt.close(fig)
    if PAPER.exists():
        shutil.copy(FIG / name, PAPER / name)
    print("wrote", FIG / name)


def fig_spec():
    ours = json.loads((RES / "spec_decode_q8.json").read_text())
    lc = json.loads((RES / "llamacpp_spec.json").read_text())
    tasks = [t for t in TASK if t in ours]
    K = max(ours["KS"])
    best_lc = {t: max((c for c in lc if c != "none"), key=lambda c: lc[c][t]["tok_s"]) for t in tasks}
    series = [
        ("llama.cpp, no speculation", C["llama"], [lc["none"][t]["tok_s"] for t in tasks]),
        ("llama.cpp, best n-gram speculation per task", C["llama_spec"], [lc[best_lc[t]][t]["tok_s"] for t in tasks]),
        ("Ours, plain decode", C["ours"], [statistics.median(ours[t]["plain"]) for t in tasks]),
        (f"Ours, prompt-lookup speculation verified by NAX ring kernels (K={K}, fixed)", C["ours_spec"],
         [statistics.median(ours[t][f"spec{K}"]) for t in tasks]),
    ]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.45, 1]})
    n, w = len(series), 0.19
    for i, (lab, col, vals) in enumerate(series):
        xs = [j + (i - (n - 1) / 2) * (w + 0.012) for j in range(len(tasks))]
        ax.bar(xs, vals, width=w, color=col, label=lab, edgecolor="#fcfcfb", linewidth=1)
        for x, v in zip(xs, vals):
            ax.text(x, v + 8, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(tasks)), [TASK[t] for t in tasks], fontsize=8.5)
    ax.set_ylabel("decode tokens / s (median)")
    ax.set_title("Decode speed per agent task at a 14.4K-token context", loc="left", fontsize=10.5, color=INK)
    ax.legend(fontsize=8, loc="upper right")
    j = tasks.index("code_edit") if "code_edit" in tasks else 0
    s_ours = series[3][2][j] / series[2][2][j]
    s_lc = series[3][2][j] / series[1][2][j]
    ax.annotate(f"{s_ours:.1f}× our plain decode\n{s_lc:.1f}× llama.cpp's best", (j + 1.5 * (w + 0.012), series[3][2][j]),
                textcoords="data", xytext=(j + 0.45, series[3][2][j] * 0.62), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))

    vc = json.loads((RES / "verify_cost_q8.json").read_text())["ms"]
    Ls = sorted(int(k) for k in vc)
    bx.plot(Ls, [vc[str(L)] for L in Ls], color=C["ours_spec"], lw=2, marker="o", ms=5, label="Ours (NAX ring prefill kernels)")
    p = RES / "llamacpp_verify_cost.jsonl"
    if p.exists():
        pts = {}
        for line in p.read_text().splitlines():
            r = json.loads(line)
            L = r["n_prompt"] or 1
            pts[L] = 1000 * L / r["avg_ts"]
        Lk = sorted(pts)
        bx.plot(Lk, [pts[L] for L in Lk], color=C["llama"], lw=2, marker="s", ms=5, label="llama.cpp (flash attention)")
    bx.set_xscale("log", base=2)
    bx.set_xticks(Ls, [str(L) for L in Ls], fontsize=8)
    bx.set_xlabel("tokens per forward (1 + draft length)")
    bx.set_ylabel("ms per forward at 16K depth")
    bx.set_ylim(bottom=0)
    bx.set_title("Price of verifying a draft", loc="left", fontsize=10.5, color=INK)
    bx.legend(fontsize=8, loc="upper left")
    fig.text(0.01, -0.02, FOOT + " Ours: lossless greedy (same tokens as plain decoding up to bf16 ties); "
             "stock mlx-lm cannot speculate on Qwen3.5 (GDN caches are not trimmable).", fontsize=7.2, color=INK2)
    fig.tight_layout()
    save(fig, "fig22_m5_spec_decode.png")


def fig_breakdown():
    d = json.loads((RES / "decode_component_q8.json").read_text())
    parts = [("mlp", "MLP ×32"), ("gdn", "GDN ×24 (+state)"), ("fa", "Full attention ×8 (+16K Q8 ring)"), ("lm_head", "LM head")]
    fig, ax = plt.subplots(figsize=(9.6, 3.4))
    peak = 151.0  # GB/s, MLX qmv measured on this machine
    for i, (k, lab) in enumerate(parts):
        ms = d[k]["ms"]
        floor = d[k]["bytes"] / peak / 1e6
        ax.barh(i, ms, color="#a9c6ec", height=0.6, edgecolor="#fcfcfb")
        ax.barh(i, floor, color=C["ours_spec"], height=0.6, edgecolor="#fcfcfb")
        ax.text(ms + 0.1, i, f"{ms:.2f} ms  ({d[k]['GBps']:.0f} GB/s; floor {floor:.2f} ms)", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(parts)), [p[1] for p in parts])
    ax.invert_yaxis()
    ax.set_xlabel("ms per decoded token (dark: bytes / 151 GB/s floor; light: measured)")
    ax.set_xlim(0, max(d[k]["ms"] for k, _ in parts) * 1.65)
    ax.set_title(f"Decode time per component at a full 16K Q8 ring: full step {d['full']['ms']:.1f} ms", loc="left", fontsize=10.5, color=INK)
    fig.text(0.01, -0.04, "Apple M5, Qwen3.5-4B 4-bit (MLX 0.32.5). Each component run alone for 32 chained tokens per sync "
             "(decode_component_profile.py).", fontsize=7.2, color=INK2)
    fig.tight_layout()
    save(fig, "fig27_m5_decode_breakdown.png")


def fig_respond():
    p = RES / "spec_respond_q8.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    tasks = [t for t in TASK if f"{t}/t0.7" in d]
    series = [
        ("plain, sampled (temp 0.7, top-p 0.8, top-k 20)", "#a9c6ec", "t0.7", "plain"),
        ("speculative, sampled (lossless)", C["ours_spec"], "t0.7", "spec"),
        ("plain, greedy", "#d5d3cd", "greedy", "plain"),
        ("speculative, greedy", "#52514e", "greedy", "spec"),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    n, w = len(series), 0.19
    for i, (lab, col, s_, m) in enumerate(series):
        vals = [statistics.median(d[f"{t}/{s_}"][m]) for t in tasks]
        xs = [j + (i - (n - 1) / 2) * (w + 0.012) for j in range(len(tasks))]
        ax.bar(xs, vals, width=w, color=col, label=lab, edgecolor="#fcfcfb", linewidth=1)
        for x, v, t in zip(xs, vals, tasks):
            sp = d[f"{t}/{s_}"]["speedup"] if m == "spec" else None
            ax.text(x, v + 8, f"{v:.0f}" + (f"\n{sp:.2f}×" if sp else ""), ha="center", va="bottom", fontsize=7.2, color=INK2)
    ax.set_xticks(range(len(tasks)), [TASK[t] for t in tasks], fontsize=8.5)
    ax.set_ylabel("decode tokens / s (median of 3)")
    ax.set_ylim(0, max(statistics.median(d[f"{t}/greedy"]["spec"]) for t in tasks) * 1.18)
    ax.set_title("StreamingLLM.respond() at steady state (16K Q8 ring wrapped, 20.4K tokens streamed)", loc="left", fontsize=10.5, color=INK)
    ax.legend(fontsize=8, loc="upper right")
    fig.text(0.01, -0.03, "Apple M5, Qwen3.5-4B 4-bit (MLX). Every run restores the same saved stream; modes interleaved; "
             "core/harness/speculative.py (prompt lookup + copy pointer, NAX ring verify, GDN replay rollback). "
             "bench_spec_respond.py", fontsize=7.2, color=INK2)
    fig.tight_layout()
    save(fig, "fig28_m5_spec_respond.png")


def fig_draft():
    p = RES / "spec_draft_q8.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    cells = [k for k in d if "/" in k]
    cfgs = [("plain", "plain decode", "#d5d3cd"), ("lookup", "prompt lookup (default)", C["ours_spec"]),
            ("dm_adapt", "+0.8B draft, adaptive k", "#eda100"), ("dm_t0.5", "+0.8B draft, conf. 0.5", "#c98a00"),
            ("dm_t0.7", "+0.8B draft, conf. 0.7", "#8a5f00")]
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    n, w = len(cfgs), 0.15
    for i, (c, lab, col) in enumerate(cfgs):
        vals = [d[k]["speedup"][c] for k in cells]
        xs = [j + (i - (n - 1) / 2) * (w + 0.01) for j in range(len(cells))]
        ax.bar(xs, vals, width=w, color=col, label=lab, edgecolor="#fcfcfb", linewidth=1)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
    ax.axhline(1.0, color=INK2, lw=0.8)
    names = {"summary": "Summarize (own words)", "open_ended": "Write a poem"}
    ax.set_xticks(range(len(cells)), [f"{names.get(k.split('/')[0], k)}\n{'sampled' if 't0.7' in k else 'greedy'}" for k in cells], fontsize=8.5)
    ax.set_ylabel("decode speedup vs plain (median)")
    ax.set_ylim(0, 1.45)
    ax.set_title("Free text at a full 16K ring: a 0.8B draft model does not pay (bound ~1.05x)", loc="left", fontsize=10.5, color=INK)
    ax.legend(fontsize=7.5, loc="upper right", ncol=3)
    fig.text(0.01, -0.03, "Apple M5, Qwen3.5-4B 4-bit + Qwen3.5-0.8B 4-bit draft (MLX), Q8 ring, respond(max_tokens=256), "
             f"{d['R']} reps after 1 warm-up, configs interleaved; background mediaanalysisd load present. bench_spec_draft.py",
             fontsize=7.2, color=INK2)
    fig.tight_layout()
    save(fig, "fig30_m5_draft_model.png")


def fig_limits():
    """16K, batch 1: every measured configuration against the M5's physical ceilings."""
    dec = json.loads((RES / "e2e_decode.json").read_text())["modes"]
    lb = json.loads((RES / "lowbit_3.json").read_text())
    lc = json.loads((RES / "e2e_llamacpp.json").read_text()) if (RES / "e2e_llamacpp.json").exists() else None
    ing = json.loads((RES / "ingest_component_q8_L256.json").read_text())
    floor = 1000 / 17.4  # bytes per token / 151 GB/s measured MLX GEMV peak
    rows = [("llama.cpp, Q4_K_M, q8_0 KV", 35.0, C["llama"]), ("stock mlx-lm (bf16 KV)", dec["stock"]["median"], "#d5d3cd"),
            ("ours, Q8 ring", dec["q8"]["median"], C["ours"]), ("ours, Q4 ring", dec["q4"]["median"], C["ours"]),
            ("ours + 3-bit weights (ppl +66%: rejected)", statistics.median(lb["speed"]["3bit"]["decode"]), "#9a9893")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.2, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
    for i, (lab, v, col) in enumerate(rows):
        ax.barh(i, v, color=col, height=0.62, edgecolor="#fcfcfb")
        ax.text(v + 0.6, i, f"{v:.1f}", va="center", fontsize=8.5, color=INK)
    ax.axvline(floor, color=INK, lw=1.4, ls="--")
    ax.text(floor + 0.8, 1.5, f"bandwidth ceiling,\n4-bit weights:\n{floor:.0f} tok/s\n(bytes/token\nat 151 GB/s)",
            ha="left", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, floor * 1.3)
    ax.set_xlabel("decode tokens / s at a 16K context (batch 1)")
    ax.set_title("Decode: within 1.3x of the memory-bandwidth ceiling", loc="left", fontsize=10.5, color=INK)

    parts = [("MLP GEMMs", ing["mlp"]["tflops"], 16.31), ("GDN projections", ing["gdn_proj"]["tflops"], 16.31),
             ("FA projections", ing["fa_proj"]["tflops"], 16.31)]
    for i, (lab, v, pk) in enumerate(parts):
        bx.barh(i, pk, color="#ecebe7", height=0.62)
        bx.barh(i, v, color=C["ours_spec"], height=0.62, edgecolor="#fcfcfb")
        bx.text(pk + 0.2, i, f"{v:.1f} of {pk:.1f} TFLOPS ({100 * v / pk:.0f}%)", va="center", fontsize=8.5, color=INK)
    bx.set_yticks(range(len(parts)), [p[0] for p in parts], fontsize=8.5)
    bx.invert_yaxis()
    bx.set_xlim(0, 28)
    bx.set_xlabel("achieved TFLOPS at a 256-token chunk (bar background: fp16 NAX peak)")
    bx.set_title("Ingest GEMMs: at the fp16 tensor-core peak", loc="left", fontsize=10.5, color=INK)
    fig.text(0.01, -0.04, "Apple M5, Qwen3.5-4B. Decode: e2e_decode.py (3 interleaved reps x 256 tokens), lowbit_probe.py; llama.cpp llama-bench -d 16384 "
             "(5b1ba66). Ceiling: 17.4 ms/token of weight + KV + state bytes at the 151 GB/s MLX GEMV peak measured here. "
             "Ingest: ingest_component_profile.py; peak: nax_peaks (fp16 32x32x32).", fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, "fig31_m5_limits.png")


if __name__ == "__main__":
    fig_spec()
    fig_breakdown()
    fig_respond()
    fig_draft()
    fig_limits()
