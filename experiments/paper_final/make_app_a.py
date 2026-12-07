"""Appendix A figure: which part of the cache design keeps the agent small and fast?

Inputs (saved results; nothing is re-run):
  experiments/benchmarks/results/streaming_suite/paper/main/report/stats.json   "sweep" and "efficiency"
  experiments/benchmarks/results/streaming_suite/paper2/ext/report/stats.json   "efficiency" (OOLONG, MT-Eval, MAB, tau2)
Output:
  main_report/figures/fig_app_sweep.pdf in the report repo
    (a) KV-cache memory vs tokens streamed, six cache variants (controlled sweep)
    (b) decode speed vs tokens streamed, same six variants
    (c) the benchmark runs: peak process memory vs late-stream decode speed, one dot per (agent, benchmark)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from style import C, WIDTH, apply  # noqa: E402

apply()
import matplotlib.pyplot as plt  # noqa: E402

ROOT = HERE.parents[1]
RES = ROOT / "experiments/benchmarks/results/streaming_suite"
REPORT = Path("/Users/az/Projects/TinyML-Project-Final-Report/main_report")

main_stats = json.loads((RES / "paper/main/report/stats.json").read_text())
ext = json.loads((RES / "paper2/ext/report/stats.json").read_text())
sw = main_stats["sweep"]

# key: (label, colour, linestyle, linewidth)
SERIES = {
    "stock_bf16": ("Full context, 16-bit", C["ref"], "-", 1.4),
    "stock_q8": ("Full context, 8-bit", C["ref"], "--", 1.1),
    "ring_bf16": ("Window, 16-bit", C["ours_light"], "-", 1.1),
    "ring_q8": ("Window, 8-bit (ours)", C["ours"], "-", 2.0),
    "ring_q4": ("Window, 4-bit", C["ours_light"], "--", 1.1),
    "ring_q8_stock": ("Window, 8-bit, stock attention", C["ours"], ":", 1.3),
}
# direct labels: (x, y, ha, va) per panel; None = no label (line coincides with another)
LAB_A = {"stock_bf16": (72, 4000, "right", "bottom"), "stock_q8": (130, 1000, "right", "top"),
         "ring_bf16": (50, 530, "left", "top"), "ring_q8": (50, 295, "left", "top"),
         "ring_q4": (50, 180, "left", "top"), "ring_q8_stock": None}
LAB_B = {"stock_bf16": (66, 26, "left", "bottom"), "stock_q8": (132, 5.2, "right", "top"),
         "ring_bf16": (40, 37.6, "left", "top"), "ring_q8": (40, 42.5, "left", "bottom"),
         "ring_q4": None, "ring_q8_stock": (8, 9.6, "left", "top")}
TXT_A = {"ring_q8": "Window, 8-bit (ours)"}
TXT_B = {"ring_q8": "Window, 8- or 4-bit (ours)"}

fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 1], wspace=0.42))
XMAX = 134
for key, (lab, col, ls, lw) in SERIES.items():
    pts = sw[key]
    x = [p["fed_tokens"] / 1000 for p in pts]
    axs[0].plot(x, [p["kv_cache_mb"] for p in pts], ls, color=col, lw=lw)
    axs[1].plot(x, [p["decode_tok_s"] for p in pts], ls, color=col, lw=lw)
    for ax, labs, txt in ((axs[0], LAB_A, TXT_A), (axs[1], LAB_B, TXT_B)):
        if labs[key] is None:
            continue
        x0, y0, ha, va = labs[key]
        ax.text(x0, y0, txt.get(key, lab), color=col if col != C["ours_light"] else "#7f6dd6", fontsize=6.3,
                ha=ha, va=va, fontweight="bold" if key == "ring_q8" else "normal")

axs[0].set_yscale("log")
axs[0].set_ylim(80, 6000)
axs[0].set_yticks([100, 300, 1000, 3000], ["100", "300", "1,000", "3,000"])
axs[0].minorticks_off()
axs[0].set_ylabel("KV-cache memory (MB, log scale)")
axs[0].set_title("(a) The window bounds memory")
axs[1].set_ylim(0, 48)
axs[1].set_ylabel("generation speed (tokens/s)")
axs[1].set_title("(b) Our kernels keep it fast")
for ax in axs[:2]:
    ax.set_xlim(0, XMAX)
    ax.set_xticks([0, 32, 64, 96, 128])
    ax.set_xlabel("tokens streamed (K)")

# (c) the real benchmark runs: one dot per (agent, benchmark); Vending-Bench is excluded as in the main table
eff = {k: v for k, v in main_stats["efficiency"].items()}
for b, d in ext["efficiency"].items():
    for c, v in d.items():
        eff[f"{b}:{c}"] = v
ax = axs[2]
for k, v in eff.items():
    bench, cond = k.split(":")
    if bench == "vending":
        continue
    full = cond in ("react_unbounded", "full_unbounded")
    gib = v["peak_footprint_mb"] / 1024
    tok = v.get("decode_tok_s_late") or v["decode_tok_s"]
    ax.plot(gib, tok, "x" if v.get("oom_stopped") else "o", color=C["ref"] if full else C["ours"],
            ms=4.2 if v.get("oom_stopped") else 3.4, alpha=0.85, mew=1.2)
ax.axvline(12, color=C["bad"], lw=0.7, ls=":")
ax.text(11.8, 46, "memory guard", color=C["bad"], fontsize=6.3, ha="right")
ax.text(4.4, 41, "windowed agents,\nall benchmarks", color=C["ours"], fontsize=6.3, va="center")
ax.text(5.6, 27, "full-context agents", color=C["ref"], fontsize=6.3)
ax.annotate("stopped by guard", (12.4, 15.8), xytext=(7.0, 7), fontsize=6.3, color=C["ref"],
            arrowprops=dict(arrowstyle="-", color=C["ref"], lw=0.5))
ax.set(xlim=(0, 13.5), ylim=(0, 48), xlabel="peak process memory (GiB)", ylabel="late-stream speed (tokens/s)")
ax.set_title("(c) The benchmark runs agree")

out = REPORT / "figures" / "fig_app_sweep.pdf"
fig.savefig(out)
print(out)
