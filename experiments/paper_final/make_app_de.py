"""Figures for Appendix D (ring-cache kernels, M5) and Appendix E (screen sensing, M4 Pro).

Usage:
  uv run --with matplotlib python experiments/paper_final/make_app_de.py

Values are copied from the tables these figures replace in the report
(main_report/sections/app_kernels.tex, app_env.tex); no new measurements.

Writes:
  main_report/figures/fig_app_kernels.pdf   decode / ingest speed vs tokens streamed
  main_report/figures/fig_app_sensing.pdf   cost per sensing step; OCR recall vs latency
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, "/Users/az/Projects/mac-streaming-agent/experiments/paper_final")
from style import C, apply  # noqa: E402

apply()
import matplotlib.pyplot as plt  # noqa: E402

FIG = Path("/Users/az/Projects/TinyML-Project-Final-Report/main_report/figures")
FIG.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- Appendix D
# M5, Qwen3.5-4B 4-bit, one stream followed to 128K (former tab:kernels-long).
# Ours keeps a 16K ring with 8-bit KV; the others keep every token.
K = [16, 32, 64, 128]  # thousand tokens streamed
DECODE = {
    "Ours (16K window)": ([40.9, 41.0, 40.9, 41.0], C["ours"]),
    "stock mlx-lm": ([37.7, 32.1, 23.7, 14.7], C["ref"]),
    "llama.cpp": ([35.0, 30.9, 23.9, 15.0], C["muted"]),
}
INGEST = {  # 256-token chunks; ours is approximate (~) in the source table
    "Ours (16K window)": ([1100, 1080, 1080, 1090], C["ours"]),
    "llama.cpp": ([735, 533, 356, 203], C["muted"]),
}


def kernels() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.0))
    panels = [
        (axes[0], DECODE, "(a) Generation speed", "tokens / s", 46,
         {"stock mlx-lm": -2.2, "llama.cpp": 2.2}),
        (axes[1], INGEST, "(b) Ingest speed (256-token chunks)", "tokens / s", 1250, {}),
    ]
    for ax, series, title, ylab, ymax, nudge in panels:
        for name, (ys, col) in series.items():
            ax.plot(K, ys, "o-", color=col, lw=1.6 if "Ours" in name else 1.3, zorder=3 if "Ours" in name else 2)
            ax.annotate(name, (K[-1], ys[-1] + nudge.get(name, 0)), xytext=(6, 0), textcoords="offset points",
                        va="center", ha="left", color=col, fontsize=7)
        ax.set_xscale("log", base=2)
        ax.set_xticks(K)
        ax.set_xticklabels([f"{k}K" for k in K])
        ax.set_xlim(14, 128 * 1.12)
        ax.set_ylim(0, ymax)
        ax.set_xlabel("tokens streamed so far")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(axis="y", color=C["grid"], lw=0.5)
    fig.subplots_adjust(wspace=0.55)
    fig.savefig(FIG / "fig_app_kernels.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Appendix E
# M4 Pro, Cursor Retina window, median of 5-20 warm trials (former tab:env-tiers, "Total ms").
TIERS = [
    ("Window titles and app names", 1.29, C["ours"]),
    ("Screenshot, unchanged: OCR skipped", 67.8, C["ours"]),
    ("Fast OCR, full resolution (chosen)", 132.2, C["ours"]),
    ("Accurate OCR, 1280 px", 703.7, C["muted"]),
]
# Former tab:env-pareto: word recall vs. accurate OCR at full resolution, mean of 4 apps;
# latency is the min-max range across the apps (plotted as a bar, dot at the midpoint).
OCR = [
    # label, recall %, lat lo, lat hi, label offset (pts), chosen
    ("fast, 720 px", 2.0, 73, 94, (6, -3), False),
    ("fast, 960 px", 6.9, 75, 94, (6, 4), False),
    ("fast, 1280 px", 43.9, 95, 130, (6, -1), False),
    ("fast, full res.", 72.6, 114, 143, (6, -1), True),
    ("accurate, 960 px", 92.8, 336, 616, (0, -11), False),
    ("accurate, 1280 px", 96.6, 386, 842, (0, 6), False),
]


def sensing() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.0), gridspec_kw={"width_ratios": [1, 1.1]})

    ys = list(range(len(TIERS)))[::-1]
    for y, (name, ms, col) in zip(ys, TIERS):
        a.barh(y, ms, color=col, height=0.6)
        a.text(ms * 1.15, y, f"{ms:.0f} ms" if ms >= 10 else f"{ms:.1f} ms", va="center", fontsize=7)
    a.set_yticks(ys)
    a.set_yticklabels([t[0] for t in TIERS])
    a.set_xscale("log")
    a.set_xlim(0.5, 4000)
    a.set_xticks([1, 10, 100, 1000])
    a.set_xticklabels(["1", "10", "100", "1000"])
    a.set_xlabel("time per observation (ms, log scale)")
    a.set_title("(a) Cost of each sensing step")
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)

    for name, rec, lo, hi, off, chosen in OCR:
        mid = (lo + hi) / 2
        col = C["ours"] if chosen else C["muted"]
        b.plot([lo, hi], [rec, rec], color=col, lw=1.2, solid_capstyle="butt")
        b.plot(mid, rec, "o", color=col, ms=6 if chosen else 4, zorder=3)
        ha = "left" if off[0] > 0 else ("right" if off[0] < 0 else "center")
        if off[0] == 0:
            xy = (mid, rec)
        else:
            xy = (hi if off[0] > 0 else lo, rec)
        b.annotate(name + (" (chosen)" if chosen else ""), xy, xytext=off, textcoords="offset points",
                   ha=ha, va="center", fontsize=7, color=col, fontweight="bold" if chosen else None)
    b.annotate("(93.7% excluding Safari)", (128.5, 72.6), xytext=(6, -9), textcoords="offset points",
               ha="left", va="center", fontsize=6.5, color=C["ours"])
    b.set_xscale("log")
    b.set_xlim(55, 1300)
    b.set_xticks([100, 200, 500, 1000])
    b.set_xticklabels(["100", "200", "500", "1000"])
    b.set_ylim(-5, 108)
    b.set_xlabel("OCR latency (ms, log scale; bar = range over 4 apps)")
    b.set_ylabel("words recovered (%)")
    b.set_title("(b) OCR settings: recall vs. latency")
    b.grid(axis="y", color=C["grid"], lw=0.5)

    fig.subplots_adjust(wspace=0.35)
    fig.savefig(FIG / "fig_app_sensing.pdf")
    plt.close(fig)


if __name__ == "__main__":
    kernels()
    sensing()
    print("wrote", FIG / "fig_app_kernels.pdf", FIG / "fig_app_sensing.pdf")
