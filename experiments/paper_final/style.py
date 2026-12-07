"""One visual theme for every figure in the final report.

Use:  from style import apply, C, NAME;  apply()  before creating figures.

Colour has a fixed meaning across the whole paper:
  grey   = full context / no agent (the reference)
  purple = our agent (16K window, adaptive policy)
  red    = configurations that harm the user (unthrottled, macOS background modes)
  teal / orange = secondary comparisons (search only, static pacing)
"""

from __future__ import annotations

C = {
    "ref": "#4d4d4d",  # full context, no agent
    "ours": "#5b3fd1",  # our agent / adaptive policy
    "ours_light": "#a99be8",
    "bad": "#c0392b",  # harms the user
    "alt1": "#009e73",  # secondary
    "alt2": "#e69f00",
    "grid": "#e5e5e5",
    "muted": "#888888",
}

# One name per agent configuration, used in every figure, table and the text.
NAME = {
    "react_unbounded": "Full context (ReAct)",
    "kv_only": "Window",
    "no_repl": "Window + search",
    "full": "Window + search + code (ours)",
    "full_unbounded": "Full context + search + code",
}

WIDTH = 7.0  # inches, full text width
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
