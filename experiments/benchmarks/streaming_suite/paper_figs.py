"""Paper-format versions of the long-horizon ablation figures (fig23, fig25, fig26).

Plain matplotlib: white background, boxed axes, a standard framed legend. Same data and the same extraction as
paper_report.fig_quality / fig_memory_time / fig_sweep; only the styling and the condition names differ.

Every condition except the baseline is TinyJarvis with a different feature set, and is named that way:
"Pre-allocated KV" is the 16K ring cache (StreamingLLM eviction), "Search tools" is the memory folder's
search/read/write, and "w/o StreamingLLM" is the full tool set on a growing stock cache.

Called from paper_report.main(); writes <name>_paper.png and <name>_paper.pdf next to the original figures.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from pathlib import Path

from .paper_report import CONDS, _episodes_keyed

SUBHEADER = "Qwen3.5-4B (4-bit MLX) on Apple M5"

# name, colour, growing (= no pre-allocated KV: hatched bars, dashed lines)
COND = {
    "react_unbounded": ("ReAct, full context (baseline)", "#5b6472", True),
    "kv_only": ("TinyJarvis + Pre-allocated KV", "#f2a600", False),
    "no_repl": ("TinyJarvis + Pre-allocated KV + Search tools", "#00b894", False),
    "full": ("TinyJarvis + Pre-allocated KV + Search tools + REPL", "#6a4ce2", False),
    "full_unbounded": ("TinyJarvis + Search tools + REPL, w/o StreamingLLM", "#ec4647", True),
}
# name, colour, linestyle, linewidth; listed in legend order
SWEEP = {
    "stock_bf16": ("Stock mlx-lm: growing KV, bf16 (baseline)", "#5b6472", "-", 1.5),
    "stock_q8": ("Stock mlx-lm: growing KV, 8-bit", "#5b6472", "--", 1.5),
    "ring_q8_stock": ("Pre-allocated 16K KV, 8-bit, w/o our attention kernels", "#ec4647", "-", 1.5),
    "ring_q8": ("TinyJarvis: pre-allocated 16K KV, 8-bit (default)", "#6a4ce2", "-", 2.2),
    "ring_bf16": ("TinyJarvis: pre-allocated 16K KV, bf16", "#00b894", "-", 1.5),
    "ring_q4": ("TinyJarvis: pre-allocated 16K KV, 4-bit", "#f2a600", "-", 1.5),
}
BENCH = {"emem": "EMemBench-Crafter", "proagent": "ProAgentBench", "vending": "Vending-Bench"}
HATCH = "////"
DASH = (0, (4, 2))
WIDTH = 7.2  # inches; a full text width


def _plt():
    import matplotlib.pyplot as plt

    plt.rcdefaults()
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.linewidth": 0.8, "lines.linewidth": 1.5, "hatch.linewidth": 0.8,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": "0.88", "grid.linewidth": 0.6,
        "legend.fancybox": False, "legend.edgecolor": "0.6", "legend.framealpha": 1.0,
        "savefig.dpi": 300, "pdf.fonttype": 42,
    })
    return plt


def _figure(plt, title: str, handles: list, panel_h: float, nrows: int = 1, ncols: int = 3, **grid):
    """Title, sub-header and one shared legend on top; a grid of axes below. Sizes are in inches."""
    leg_rows = -(-len(handles) // 2)
    head = 0.52 + leg_rows * 0.165 + 0.14          # title + sub-header, legend, gap
    H = head + 0.24 + nrows * panel_h + grid.pop("bottom", 0.42) + (nrows - 1) * grid.get("hspace_in", 0.0)
    fig = plt.figure(figsize=(WIDTH, H))
    fig.text(0.5, 1 - 0.08 / H, title, ha="center", va="top", fontsize=10, fontweight="bold")
    fig.text(0.5, 1 - 0.29 / H, SUBHEADER, ha="center", va="top", fontsize=8.5)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.50 / H), ncol=2,
               columnspacing=1.6, handlelength=2.4, borderpad=0.5)
    bottom = (H - head - 0.24 - nrows * panel_h - (nrows - 1) * grid.get("hspace_in", 0.0)) / H
    gs = fig.add_gridspec(nrows, ncols, left=grid.get("left", 0.075), right=0.985, top=1 - (head + 0.24) / H,
                          bottom=bottom, wspace=grid.get("wspace", 0.30),
                          hspace=grid.get("hspace_in", 0.0) / panel_h)
    return fig, gs


def _figure_wide(plt, title: str, handles: list, panel_h: float, width: float, ncols: int = 3, left: float = 0.62,
                 bottom: float = 0.15, wspace: float = 0.32):
    """One row of axes with a single-column legend to their right; title and sub-header centred over the axes."""
    head = 0.52 + 0.24                               # title + sub-header, panel titles
    H = head + panel_h + bottom
    fig = plt.figure(figsize=(width, H))
    leg = fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(1 - 0.08 / width, 1 - head / H), ncol=1,
                     handlelength=2.4, borderpad=0.5, borderaxespad=0.0)
    fig.canvas.draw()                                # the legend's width decides how much room the axes get
    right = leg.get_window_extent().x0 / fig.dpi - 0.22
    gs = fig.add_gridspec(1, ncols, left=left / width, right=right / width, top=1 - head / H, bottom=bottom / H,
                          wspace=wspace)
    mid = (left + right) / 2 / width
    fig.text(mid, 1 - 0.08 / H, title, ha="center", va="top", fontsize=10, fontweight="bold")
    fig.text(mid, 1 - 0.29 / H, SUBHEADER, ha="center", va="top", fontsize=8.5)
    return fig, gs


def _save(fig, plt, path: Path) -> None:
    fig.savefig(path)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def fig_quality(stats: dict, path: Path) -> None:
    """fig23: one bar per condition on each benchmark, from build_tables()'s stats["quality"]."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt = _plt()
    q = stats["quality"]
    specs = [("emem", "emem_acc", "emem_ci", 100.0, "Memory QA accuracy (%)", "{:.1f}"),
             ("proagent", "pro_f1", "pro_ci", 1.0, "When-to-assist F1", "{:.3f}"),
             ("vending", "vend_nw", None, 1.0, "Net worth after 30 days ($)", "${:,.0f}")]
    present = [c for c in CONDS if any(q.get(c, {}).get(s[1]) is not None for s in specs)]
    handles = [Patch(fc=COND[c][1], ec="white", lw=0, hatch=HATCH if COND[c][2] else None, label=COND[c][0])
               for c in present]
    handles.append(Line2D([], [], color="0.25", lw=0.9, ls="--", label="Baseline level"))
    fig, gs = _figure_wide(plt, "TinyJarvis feature ablation vs. a full-context ReAct agent", handles, panel_h=2.2,
                           width=10.8)
    for k, (bench, key, ci_key, scale, ylabel, fmt) in enumerate(specs):
        ax = fig.add_subplot(gs[0, k])
        tops, n = [], None
        for i, c in enumerate(present):
            v = q.get(c, {}).get(key)
            if v is None:
                continue
            name, color, growing = COND[c]
            if bench == "vending":
                m, top, n = statistics.fmean(v), max(v), len(v)
            else:
                m, lo, hi = v * scale, q[c][ci_key][0] * scale, q[c][ci_key][1] * scale
                top, n = hi, q[c].get("emem_n" if bench == "emem" else "pro_n")
            ax.bar(i, m, 0.72, color=color, edgecolor="white", linewidth=0, hatch=HATCH if growing else None, zorder=2)
            if bench == "vending":
                ax.scatter([i] * len(v), v, s=11, color="white", edgecolor="black", linewidth=0.7, zorder=4)
            else:
                ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], color="black", capsize=2.2, lw=0.9, capthick=0.9, zorder=4)
            ax.annotate(fmt.format(m), (i, top), xytext=(0, 2.5), textcoords="offset points", ha="center",
                        va="bottom", fontsize=7)
            tops.append(top)
            if c == "react_unbounded":
                ax.axhline(m, color="0.25", lw=0.9, ls="--", zorder=1.5)
        ax.set_xlim(-0.6, len(present) - 0.4)
        ax.set_ylim(0, max(tops) * 1.14)
        ax.set_xticks([])
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(ylabel)
        unit = "seeds" if bench == "vending" else ("questions" if bench == "emem" else "checkpoints")
        ax.set_title(f"{BENCH[bench]} ({n} {unit})" if n else BENCH[bench])
    _save(fig, plt, path)


def inrun_series(runs: dict, bench: str) -> tuple[str, dict[str, dict[str, tuple[list, list]]]]:
    """Footprint (GiB) and binned decode speed (tok/s) against fed tokens (K), on the episode where the baseline
    streamed the most tokens. Same selection and binning as paper_report.fig_memory_time."""
    ref = runs[bench].get("react_unbounded") or next(iter(runs[bench].values()))
    ref_eps = _episodes_keyed(bench, ref["data"])
    key = max(ref_eps, key=lambda k: max([s["fed_tokens"] for s in ref_eps[k].get("memory_profile", [])] or [0]))
    out: dict[str, dict[str, tuple[list, list]]] = {}
    for c in CONDS:
        r = runs[bench].get(c)
        ep = _episodes_keyed(bench, r["data"]).get(key) if r else None
        if not ep:
            continue
        out[c] = {}
        prof = ep.get("memory_profile", [])
        if prof:
            out[c]["footprint"] = ([p["fed_tokens"] / 1000 for p in prof], [p["phys_footprint_mb"] / 1024 for p in prof])
        rows = [x for x in ep.get("feed_timing", []) if x[2] == 1]
        if rows:
            width = 2048 if max(x[4] for x in rows) < 150_000 else 8192
            bins: dict[int, list[float]] = defaultdict(list)
            for x in rows:
                bins[int(x[4] // width)].append(x[3])
            ks = sorted(bins)
            xs = [(k + 0.5) * width for k in ks]
            # A bin median sits at its bin centre, so the decode line would start half a bin after the footprint
            # line and stop short of it. Draw the first and last bins at the run's first and last token instead,
            # unless the run fed more than two bins of tokens without decoding there (then the gap is real).
            if prof:
                start, end = prof[0]["fed_tokens"], prof[-1]["fed_tokens"]
                if end - (ks[-1] + 1) * width < 2 * width:
                    xs[-1] = max(end, ks[-1] * width)
                if ks[0] * width - start < 2 * width and (len(ks) > 1 or xs[0] > end):
                    xs[0] = min(start, xs[0])
            out[c]["decode"] = ([x / 1000 for x in xs], [1000.0 / statistics.median(bins[k]) for k in ks])
    return key, out


def fig_inrun(runs: dict, path: Path, bench_order=("emem", "proagent", "vending")) -> None:
    """fig25: process footprint (top row) and decode speed (bottom row) while each benchmark runs."""
    from matplotlib.lines import Line2D

    plt = _plt()
    benches = [b for b in bench_order if runs.get(b)]
    if not benches:
        return
    present = [c for c in CONDS if any(c in runs[b] for b in benches)]
    handles = [Line2D([], [], color=COND[c][1], ls=DASH if COND[c][2] else "-", lw=1.6, label=COND[c][0]) for c in present]
    handles.append(Line2D([], [], color="0.25", ls="none", marker="o", ms=4, label="End of run"))
    fig, gs = _figure(plt, "Memory and decode speed during the benchmark runs", handles, panel_h=1.55, nrows=2,
                      ncols=len(benches), hspace_in=0.13, wspace=0.24, left=0.07)
    rows = (("footprint", "Process footprint (GiB)", "{:.1f} GiB"), ("decode", "Decode speed (tok/s)", "{:.0f} tok/s"))
    for j, bench in enumerate(benches):
        key, series = inrun_series(runs, bench)
        episode = re.sub(r"^seed(\d+)$", r"seed \1", key)
        top_ax = None
        for i, (metric, ylabel, fmt) in enumerate(rows):
            ax = top_ax = fig.add_subplot(gs[i, j], sharex=top_ax)   # one token axis per column
            flat: list[float] = []
            for c in present:
                xs, ys = series.get(c, {}).get(metric, ([], []))
                if not xs:
                    continue
                name, color, growing = COND[c]
                ax.plot(xs, ys, color=color, ls=DASH if growing else "-", lw=1.5, zorder=3 if c == "full" else 2)
                ax.plot(xs[-1:], ys[-1:], "o", ms=4, color=color, mec="white", mew=0.7, zorder=5)
                if not growing:
                    flat += ys
            ax.set_ylim(bottom=0)
            if metric == "decode":
                ax.set_ylim(top=max(ax.get_ylim()[1], 50))
            if flat:   # label the flat level on the empty side of it: below for footprint, above for decode
                med, below = statistics.median(flat), metric == "footprint"
                ax.annotate("Pre-allocated KV: ~" + fmt.format(med), (0.975, med / ax.get_ylim()[1]),
                            xycoords="axes fraction", xytext=(0, -5 if below else 5), textcoords="offset points",
                            ha="right", va="top" if below else "bottom", fontsize=6.5, color="0.2")
            if j == 0:
                ax.set_ylabel(ylabel)
            if i == 0:
                ax.set_title(f"{BENCH.get(bench, bench)} ({episode})")
                ax.tick_params(labelbottom=False)
            else:
                ax.set_xlabel("Tokens fed, incl. tool results (K)")
    _save(fig, plt, path)


def fig_sweep(sweep: dict, path: Path) -> None:
    """fig26: footprint, decode speed and prefill speed against context fed, one line per KV-cache configuration."""
    from matplotlib.lines import Line2D

    plt = _plt()
    cfgs = [c for c in SWEEP if c in sweep]
    handles = [Line2D([], [], color=SWEEP[c][1], ls=DASH if SWEEP[c][2] == "--" else "-", lw=SWEEP[c][3], label=SWEEP[c][0])
               for c in cfgs]
    fig, gs = _figure(plt, "Controlled context sweep over KV-cache configurations", handles, panel_h=1.95, wspace=0.30)
    panels = (("Process footprint", "GiB", lambda p: p["phys_footprint_mb"] / 1024),
              ("Decode speed", "tok/s", lambda p: p["decode_tok_s"]),
              ("Prefill speed", "tok/s", lambda p: p["prefill_tok_s_segment"]))
    for k, (title, unit, get) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        for cfg in cfgs:
            name, color, ls, lw = SWEEP[cfg]
            pts = [(p["fed_tokens"] / 1000, get(p)) for p in sweep[cfg]["points"] if get(p)]
            ax.plot([a for a, _ in pts], [b for _, b in pts], color=color, ls=DASH if ls == "--" else "-", lw=lw,
                    zorder=3 if cfg == "ring_q8" else 2)
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.set_xlabel("Context fed (K tokens)")
    _save(fig, plt, path)


def write_all(runs: dict, stats: dict, sweep: dict, figdir: Path) -> None:
    fig_quality(stats, figdir / "fig23_longhorizon_quality_paper.png")
    fig_inrun(runs, figdir / "fig25_inrun_memory_decode_paper.png")
    if sweep:
        fig_sweep(sweep, figdir / "fig26_context_sweep_paper.png")
