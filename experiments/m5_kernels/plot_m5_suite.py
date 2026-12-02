"""Figures for the M5 neural-accelerator kernel suite (reads results/m5_suite_*.json).

Run: uv run --with matplotlib python experiments/m5_kernels/plot_m5_suite.py
Writes experiments/m5_kernels/figures/*.png and copies them to wiki/report/figures/.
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

# reference categorical palette, fixed order (validated light-mode steps)
C = {"harness": "#eb6834", "mlx_ideal": "#1baf7a", "nax": "#2a78d6", "llamacpp": "#eda100", "extra": "#6250d6"}
LLAMA_TYPE = {"bf16": "f16", "q8": "q8_0", "q4": "q4_0"}


def llama(kv, L=None, cap=None):
    p = RES / "llamacpp_fa_m5.json"
    if not p.exists():
        return {}
    rows = json.loads(p.read_text())["rows"]
    out = {}
    for r in rows:
        if r["type"] != LLAMA_TYPE[kv]:
            continue
        if cap is None and r["kv"] == 16384:
            out[r["L"]] = r["us"] / 1e3
        if L is not None and r["L"] == L:
            out[r["kv"]] = r["us"] / 1e3
    return out
NAME = {
    "harness": "Current harness (materialize ring + MLX SDPA)",
    "mlx_ideal": "MLX NAX SDPA on pre-rotated bf16 copy (needs +64 MiB/layer)",
    "nax": "Ours: fused NAX ring kernel (in place)",
    "llamacpp": "llama.cpp Metal flash-attn (contiguous KV, no ring)",
}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
})


def load(sec):
    p = RES / f"m5_suite_{sec}.json"
    return json.loads(p.read_text()) if p.exists() else None


def subtitle(fig, info):
    m = info["machine"]
    fig.text(0.01, 0.005, f"Apple M5 ({m['hw_model']}, 10-core GPU, 32 GB), macOS {m['macos']}, MLX {m['mlx']}; "
             "synthetic Qwen3.5-4B full-attention shapes (Hq=16, Hkv=4, D=256), wrapped ring, keep=256. "
             "Median of interleaved trials; bars = IQR.", fontsize=7.5, color=INK2)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    out = FIG / name
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    if PAPER.exists():
        shutil.copy(out, PAPER / name)
    print("wrote", out)


def fig_attention():
    d = load("attn")
    if not d:
        return
    kvs = [k for k in ("bf16", "q8", "q4") if any(r["kv"] == k for r in d["rows"])]
    fig, axes = plt.subplots(2, len(kvs), figsize=(5.4 * len(kvs), 7.6), squeeze=False)
    for col, kv in enumerate(kvs):
        rows = [r for r in d["rows"] if r["kv"] == kv]
        Ls = [r["L"] for r in rows]
        ax = axes[0, col]
        lc = llama(kv)
        if lc:
            ax.plot([L for L in Ls if L in lc], [lc[L] for L in Ls if L in lc], color=C["llamacpp"], lw=2, marker="s",
                    ms=5, label=NAME["llamacpp"])
        for m in ("harness", "mlx_ideal", "nax"):
            med = [r[m]["median"] for r in rows]
            lo = [r[m]["median"] - r[m]["q1"] for r in rows]
            hi = [r[m]["q3"] - r[m]["median"] for r in rows]
            ax.errorbar(Ls, med, yerr=[lo, hi], color=C[m], lw=2, marker="o", ms=5, capsize=0, label=NAME[m])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(Ls, [str(L) for L in Ls])
        ax.set_title(f"{kv.upper()} ring (16K): latency per FA layer", loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("chunk length L (tokens ingested at once)")
        ax.set_ylabel("ms (log)")
        for r in rows:
            if r["L"] in (16, 64, 256):
                s = r["harness"]["median"] / r["nax"]["median"]
                ax.annotate(f"{s:.1f}×", (r["L"], r["nax"]["median"]), textcoords="offset points", xytext=(0, -14),
                            ha="center", fontsize=8.5, color=INK)
        ax.axvline(256, color=INK2, lw=0.8, ls=":")
        ax.text(256, ax.get_ylim()[1], " harness max chunk", fontsize=7.5, color=INK2, va="top")
        # memory
        ax = axes[1, col]
        w = 0.27
        xs = range(len(Ls))
        for i, m in enumerate(("harness", "mlx_ideal", "nax")):
            vals = [r[m]["peak_extra_mib"] for r in rows]
            bars = ax.bar([x + (i - 1) * w for x in xs], vals, width=w - 0.02, color=C[m], label=NAME[m])
            if m == "nax":
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.0f}", ha="center", fontsize=7.5, color=INK)
            if m == "harness":
                for b, v in zip(bars, vals):
                    ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{v:.0f}", ha="center", fontsize=7.5, color=INK2)
        ax.set_xticks(list(xs), [str(L) for L in Ls])
        ax.set_xlabel("chunk length L")
        ax.set_ylabel("transient MiB per FA-layer call")
        ax.set_title(f"{kv.upper()} ring: transient memory per call", loc="left", fontsize=10.5, color=INK)
        ax.grid(axis="x", visible=False)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    subtitle(fig, d)
    save(fig, "fig14_m5_nax_ring_prefill_attention.png")


def fig_ring():
    d = load("ring")
    if not d:
        return
    kvs = [k for k in ("bf16", "q8", "q4") if any(r["kv"] == k for r in d["rows"])]
    fig, axes = plt.subplots(1, len(kvs), figsize=(5.4 * len(kvs), 3.8))
    for ax, kv in zip(axes, kvs):
        rows = [r for r in d["rows"] if r["kv"] == kv]
        caps = [r["cap"] for r in rows]
        lc = llama(kv, L=64, cap=True)
        if lc:
            ax.plot([c for c in caps if c in lc], [lc[c] for c in caps if c in lc], color=C["llamacpp"], lw=2,
                    marker="s", ms=5, label=NAME["llamacpp"])
        for m in ("harness", "mlx_ideal", "nax"):
            ax.plot(caps, [r[m]["median"] for r in rows], color=C[m], lw=2, marker="o", ms=5, label=NAME[m])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(caps, [f"{c // 1024}K" for c in caps])
        ax.set_xlabel("ring capacity (StreamingLLM budget)")
        ax.set_ylabel("ms per FA layer (log)")
        ax.set_title(f"{kv.upper()} ring, L=64 chunk", loc="left", fontsize=10.5)
        for r in rows:
            ax.annotate(f"{r['harness']['median'] / r['nax']['median']:.1f}×", (r["cap"], r["nax"]["median"]),
                        textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    subtitle(fig, d)
    save(fig, "fig15_m5_nax_ring_capacity.png")


def fig_evo():
    d = load("evo")
    if not d:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, L in zip(axes, (16, 256)):
        rows = [r for r in d["rows"] if r["L"] == L]
        names = [r["variant"] for r in rows]
        vals = [r["median"] for r in rows]
        best = min(vals)
        colors = [C["nax"] if v == best else "#a9c6ec" for v in vals]
        bars = ax.barh(range(len(rows)), vals, color=colors, height=0.66)
        ax.set_yticks(range(len(rows)), names)
        ax.invert_yaxis()
        for b, v, r in zip(bars, vals, rows):
            ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.2f} ms  (err {r['max_err_vs_f32']:.0e})", va="center",
                    fontsize=8, color=INK)
        ax.set_xlabel("ms per FA layer (Q8 16K ring)")
        ax.set_title(f"Kernel evolution, L={L}", loc="left", fontsize=10.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.45)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    subtitle(fig, d)
    save(fig, "fig16_m5_nax_kernel_evolution.png")


def fig_model():
    d = load("model")
    if not d:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, kv in zip(axes[:2], ("bf16", "q8")):
        rows = [r for r in d["rows"] if r["kv"] == kv and r["L"] > 1]
        Ls = [r["L"] for r in rows]
        ax.plot(Ls, [r["model_harness_tok_s"] for r in rows], color=C["harness"], lw=2, marker="o", ms=5,
                label="Current harness")
        ax.plot(Ls, [r["model_nax_tok_s"] for r in rows], color=C["nax"], lw=2, marker="o", ms=5,
                label="With fused NAX ring prefill")
        for r in rows:
            ax.annotate(f"{r['model_harness_ms'] / r['model_nax_ms']:.2f}×", (r["L"], r["model_nax_tok_s"]),
                        textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ls, [str(L) for L in Ls])
        ax.set_xlabel("chunk length L")
        ax.set_ylabel("projected prefill tok/s (32 layers + head)")
        ax.set_title(f"Qwen3.5-4B-4bit ingest, {kv.upper()} 16K ring", loc="left", fontsize=10.5)
        ax.set_ylim(0, max(r["model_nax_tok_s"] for r in rows) * 1.18)
    axes[0].legend(fontsize=8.5, loc="lower right")
    # stacked breakdown at L=256 (q8)
    ax = axes[2]
    r = next((x for x in d["rows"] if x["kv"] == "q8" and x["L"] == 256), None)
    if r:
        segs = []
        for k in ("harness", "nax"):
            fa = 8 * r[f"fa_layer_{k}"]["median"]
            gdn = 24 * r["gdn_layer"]["median"]
            segs.append((k, gdn, fa, r["head"]["median"]))
        y = [0, 1]
        for i, (k, gdn, fa, head) in enumerate(segs):
            ax.barh(i, gdn, color="#a9c6ec", height=0.55, label="24 GDN layers" if i == 0 else None)
            ax.barh(i, fa, left=gdn + 0.6, color=C[k], height=0.55, label=None)
            ax.barh(i, head, left=gdn + fa + 1.2, color="#c3c2b7", height=0.55, label="LM head" if i == 0 else None)
            ax.text(gdn + fa + head + 3, i, f"{gdn + fa + head:.0f} ms", va="center", fontsize=8.5)
            ax.text(gdn + fa / 2, i, f"8 FA: {fa:.0f}", va="center", ha="center", fontsize=8, color="white")
        ax.set_yticks(y, ["Current harness", "Fused NAX"])
        ax.invert_yaxis()
        ax.set_xlabel("ms per 256-token chunk (Q8 ring)")
        ax.set_title("Where the time goes, L=256", loc="left", fontsize=10.5)
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(axis="y", visible=False)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    subtitle(fig, d)
    save(fig, "fig17_m5_nax_model_prefill.png")


def fig_peaks():
    """NAX dtype peaks + achieved kernel throughput (values recorded in the wiki page)."""
    p = RES / "nax_peaks.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    fig, ax = plt.subplots(figsize=(8, 3.4))
    names = [x["name"] for x in d]
    vals = [x["tflops"] for x in d]
    cols = [C["nax"] if x["kind"] == "peak" else (C["harness"] if x["kind"] == "mlx" else C["extra"]) for x in d]
    bars = ax.barh(range(len(d)), vals, color=cols, height=0.62)
    ax.set_yticks(range(len(d)), names)
    ax.invert_yaxis()
    for b, v in zip(bars, vals):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.1f}", va="center", fontsize=8.5)
    ax.set_xlabel("TFLOPS / TOPS (Apple M5 GPU neural accelerators)")
    ax.set_title("NAX peaks by operand type vs. achieved", loc="left", fontsize=10.5)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(vals) * 1.15)
    fig.tight_layout()
    save(fig, "fig18_m5_nax_peaks.png")


def fig_e2e():
    """Real Qwen3.5-4B ingest throughput at a full 16K context (results/e2e_real_4b.json + e2e_llamacpp.json)."""
    p = RES / "e2e_real_4b.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())
    lc_rows = json.loads((RES / "e2e_llamacpp.json").read_text()) if (RES / "e2e_llamacpp.json").exists() else []
    stock = next((m for m in d["modes"] if m["kv"].startswith("stock")), None)
    kvs = [m for m in d["modes"] if not m["kv"].startswith("stock")]
    Ls = sorted({s["L"] for m in kvs for s in m["segments"]})
    fig, axes = plt.subplots(1, len(kvs), figsize=(5.0 * len(kvs), 4.2), sharey=True)
    series = [("stock", "Stock mlx-lm (growing KV, no ring)", "#c3c2b7"),
              ("off", "Ring harness, old prefill", C["harness"]),
              ("llama", "llama.cpp (same depth, FA on)", C["llamacpp"]),
              ("on", "Ring harness + fused NAX prefill (ours)", C["nax"])]
    for ax, m in zip(axes, kvs):
        kv = m["kv"]
        w = 0.2
        for si, (key, label, col) in enumerate(series):
            meds, lo, hi = [], [], []
            for L in Ls:
                if key in ("on", "off"):
                    v = [s["tok_s"] for s in m["segments"] if s["L"] == L and s["nax"] == (key == "on")]
                elif key == "stock":
                    v = [s["tok_s"] for s in stock["segments"] if s["L"] == L] if (stock and kv == "bf16") else []
                else:
                    lt = LLAMA_TYPE[kv]
                    v = [x for r in lc_rows if r["type_k"] == lt and r["n_prompt"] and r["n_ubatch"] == L for x in (r["samples_ts"] or [r["avg_ts"]])]
                if not v:
                    meds.append(0); lo.append(0); hi.append(0); continue
                med = statistics.median(v)
                meds.append(med); lo.append(med - min(v)); hi.append(max(v) - med)
            xs = [i + (si - 1.5) * w for i in range(len(Ls))]
            bars = ax.bar(xs, meds, width=w - 0.02, color=col, label=label, yerr=[lo, hi], error_kw={"lw": 0.8, "ecolor": INK2})
            if key == "on":
                for b, v in zip(bars, meds):
                    ax.text(b.get_x() + b.get_width() / 2, v + 25, f"{v:.0f}", ha="center", fontsize=7.5, color=INK)
        ax.set_xticks(range(len(Ls)), [str(L) for L in Ls])
        ax.set_xlabel("chunk length L (micro-batch)")
        ax.set_title(f"{kv.upper()} KV (llama.cpp: {LLAMA_TYPE[kv]})", loc="left", fontsize=10.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("ingest tok/s at 16K context (real Qwen3.5-4B 4-bit)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.text(0.01, 0.005, "Apple M5, mlx-community/Qwen3.5-4B-MLX-4bit (affine 4-bit g64) via core.harness.StreamingLLM (16K ring, wrapped); "
             "llama.cpp 5b1ba66 llama-bench, unsloth Qwen3.5-4B Q4_K_M, -d 16384 -p 1024 -b=-ub=L -fa 1. Stock mlx-lm: bf16 KVCache, "
             "segments centred on 16K depth. Bars: median, whiskers: min/max over reps.", fontsize=7, color=INK2, wrap=True)
    save(fig, "fig19_m5_e2e_real_ingest.png")


def fig_quality():
    rows = []
    for L in (16, 256):
        p = RES / f"e2e_quality_L{L}.json"
        if p.exists():
            for m in json.loads(p.read_text())["modes"]:
                rows.append((L, m))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    labels = [f"{m['kv'].upper()}\nL={L}" for L, m in rows]
    xs = range(len(rows))
    w = 0.36
    ax = axes[0]
    ax.bar([x - w / 2 for x in xs], [m["kl_ref_vs_off"]["mean"] for _, m in rows], width=w - 0.02, color=C["harness"], label="old prefill path")
    ax.bar([x + w / 2 for x in xs], [m["kl_ref_vs_on"]["mean"] for _, m in rows], width=w - 0.02, color=C["nax"], label="fused NAX prefill (ours)")
    ax.set_xticks(list(xs), labels, fontsize=8)
    ax.set_ylabel("mean KL(fp32-attention ref || path), nats")
    ax.set_title("Divergence from an fp32-attention reference (lower is better)", loc="left", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    for k, col, lab, dx in (("off", C["harness"], "old prefill path", -w / 2), ("on", C["nax"], "fused NAX prefill (ours)", w / 2)):
        vals = [100 * (m["ppl"][k] / m["ppl"]["ref_fp32"] - 1) for _, m in rows]
        bars = ax.bar([x + dx for x in xs], vals, width=w - 0.02, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= 0 else -0.06), f"{v:+.2f}", ha="center", fontsize=7, color=INK)
    ax.axhline(0, color=INK2, lw=0.8)
    lim = max(abs(100 * (m["ppl"][k] / m["ppl"]["ref_fp32"] - 1)) for _, m in rows for k in ("on", "off")) * 1.4
    ax.set_ylim(-lim, lim)
    ax.set_xticks(list(xs), labels, fontsize=8)
    ax.set_ylabel("perplexity change vs fp32-attention ref (%)")
    ax.set_title("Perplexity relative to the fp32 reference", loc="left", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.01, 0.005, "Real Qwen3.5-4B-MLX-4bit, StreamingLLM 16K ring, repo code + wiki text, lockstep streams. Control: two runs of the old path give KL = 0 exactly.", fontsize=7.5, color=INK2)
    save(fig, "fig20_m5_e2e_quality.png")


def fig_decode():
    p = RES / "e2e_decode.json"
    if not p.exists():
        return
    d = json.loads(p.read_text())["modes"]
    lc = json.loads((RES / "e2e_llamacpp.json").read_text()) if (RES / "e2e_llamacpp.json").exists() else []
    items = []
    if "stock" in d:
        items.append(("Stock mlx-lm\n(bf16 KVCache)", d["stock"]["trials"], "#c3c2b7"))
    for kv in ("bf16", "q8", "q4"):
        lt = LLAMA_TYPE[kv]
        v = [x for r in lc if r["type_k"] == lt and r["n_gen"] for x in (r["samples_ts"] or [r["avg_ts"]])]
        if v:
            items.append((f"llama.cpp\n{lt} KV", v, C["llamacpp"]))
    for kv in ("bf16", "q8", "q4"):
        if kv in d:
            items.append((f"Ours: ring\n{kv.upper()} KV", d[kv]["trials"], C["nax"]))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    meds = [statistics.median(v) for _, v, _ in items]
    bars = ax.bar(range(len(items)), meds, color=[c for _, _, c in items], width=0.66,
                  yerr=[[m - min(v) for m, (_, v, _) in zip(meds, items)], [max(v) - m for m, (_, v, _) in zip(meds, items)]],
                  error_kw={"lw": 0.8, "ecolor": INK2})
    for b, m in zip(bars, meds):
        ax.text(b.get_x() + b.get_width() / 2, m + 0.6, f"{m:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(items)), [n for n, _, _ in items], fontsize=8)
    ax.set_ylabel("greedy decode tok/s at 16K context")
    ax.set_title("Decode, real Qwen3.5-4B 4-bit on Apple M5 (bandwidth-bound; roofline ~52 tok/s)", loc="left", fontsize=10)
    ax.grid(axis="x", visible=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.text(0.01, 0.005, "Ours/stock: 3 interleaved reps x 256 tokens after warm-up (MLX 4-bit g64). llama.cpp: llama-bench -d 16384 -n 128 -r 3, Q4_K_M, FA on.", fontsize=7.5, color=INK2)
    save(fig, "fig21_m5_e2e_decode.png")


if __name__ == "__main__":
    fig_decode()
    fig_e2e()
    fig_quality()
    fig_attention()
    fig_ring()
    fig_evo()
    fig_model()
    fig_peaks()
