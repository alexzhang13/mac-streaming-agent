"""One figure for the measured actions. Numbers are from the runs named below."""

from __future__ import annotations

from pathlib import Path

# Latencies, milliseconds. Sources are the result directories.
BARS = [
    ("Stop a 32 MB copy", 0.11, "20261129-002546/followups.md"),
    ("clear_cache", 0.12, "20261129-003120-mlx"),
    ("munmap shows up", 0.30, "20261129-002546"),
    ("KV evict, steady", 2.89, "20261129-003120-mlx"),
    ("Drop array into cache", 13.1, "20261129-003120-mlx"),
    ("KV evict, first call", 36.8, "20261129-003120-mlx"),
    ("4B reload, warm", 1000, "streaming-harness, prior"),
    ("4B reload, cold", 24900, "streaming-harness, prior"),
]


def write(path: Path) -> None:
    width, height = 880, 420
    left, bar_h, gap = 168, 28, 10
    top = 48
    plot_w = width - left - 80
    # Log scale from 0.05 ms to 30 s.
    import math

    lo, hi = math.log10(0.05), math.log10(30000)

    def x_of(ms: float) -> float:
        return left + plot_w * (math.log10(ms) - lo) / (hi - lo)

    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>",
        "<rect width='100%' height='100%' fill='#161616'/>",
        "<text x='24' y='28' fill='#eee' font-size='16' font-family='ui-sans-serif'>How fast each action is</text>",
    ]
    for power, label in ((-1, "0.1 ms"), (0, "1 ms"), (1, "10 ms"), (3, "1 s"), (4, "10 s")):
        x = x_of(10**power)
        parts.append(f"<line x1='{x:.1f}' y1='{top - 6}' x2='{x:.1f}' y2='{height - 36}' stroke='#333'/>")
        parts.append(
            f"<text x='{x:.1f}' y='{height - 16}' fill='#888' font-size='11' "
            f"font-family='ui-sans-serif' text-anchor='middle'>{label}</text>"
        )
    for index, (name, ms, _src) in enumerate(BARS):
        y = top + index * (bar_h + gap)
        x = x_of(ms)
        parts.append(f"<text x='16' y='{y + 18}' fill='#ddd' font-size='13' font-family='ui-sans-serif'>{name}</text>")
        parts.append(f"<rect x='{left}' y='{y}' width='{max(x - left, 2):.1f}' height='{bar_h}' fill='#d49a66'/>")
    parts.append(
        "<text x='16' y='412' fill='#888' font-size='11' font-family='ui-sans-serif'>"
        "Reload times are the earlier 4B run. Everything else is 2026-11-29, no weights loaded."
        "</text>"
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts))


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results" / "actions.svg"
    write(out)
    print(out)
