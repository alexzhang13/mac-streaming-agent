"""One visual theme for every figure in the final report."""

from __future__ import annotations

C = {
    "ref": "#4d4d4d",
    "ours": "#5b3fd1",
    "ours_light": "#a99be8",
    "bad": "#c0392b",
    "alt1": "#009e73",
    "alt2": "#e69f00",
    "grid": "#e5e5e5",
    "muted": "#888888",
}

NAME = {
    "react_unbounded": "Full context (ReAct)",
    "kv_only": "Window",
    "no_repl": "Window + search",
    "full": "Window + search + code (ours)",
    "full_unbounded": "Full context + search + code",
}

WIDTH = 7.0
FONT = 7.5


def apply() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": FONT, "axes.titlesize": FONT + 0.5, "axes.labelsize": FONT,
        "legend.fontsize": FONT - 0.5, "xtick.labelsize": FONT - 0.5, "ytick.labelsize": FONT - 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.titlelocation": "left", "axes.titleweight": "bold",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "lines.linewidth": 1.5, "lines.markersize": 3.8,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
