"""SVG plots of one bottleneck run. No extra packages."""

from __future__ import annotations

from pathlib import Path

from watch import Sample


def write_plots(samples: list[Sample], path: Path) -> list[Path]:
    written = [
        _timeline(samples, path / "timeline.svg"),
        _bars(samples, path / "slowdown.svg"),
    ]
    return written


def _timeline(samples: list[Sample], path: Path) -> Path:
    if len(samples) < 2:
        path.write_text("<svg xmlns='http://www.w3.org/2000/svg'/>")
        return path
    t0 = samples[0].t
    xs = [s.t - t0 for s in samples]
    series = [
        ("CPU", [s.cpu or 0 for s in samples], "#d49a66", 1.0),
        ("Memory canary", [s.mem_ratio or 1 for s in samples], "#6fbf73", 4.0),
        ("CPU canary", [s.cpu_ratio or 1 for s in samples], "#9ec4d4", 4.0),
        (
            "Compress MB/s",
            [(s.compress_bps or 0) / 1e6 for s in samples],
            "#e0b35a",
            200.0,
        ),
    ]
    width, height = 920, 280
    left, right, top, bottom = 48, 16, 28, 36
    plot_w = width - left - right
    plot_h = height - top - bottom
    x_max = max(xs) or 1
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>",
        "<rect width='100%' height='100%' fill='#141311'/>",
        f"<text x='{left}' y='18' fill='#eceae4' font-family='ui-sans-serif,sans-serif' font-size='13'>Canary slowdown and host load</text>",
    ]
    # Phase bands.
    phase = None
    start = xs[0]
    colors = {"baseline": "#222", "recover": "#1c1c1c"}
    for x, sample in zip(xs, samples):
        if sample.phase != phase:
            if phase is not None:
                _band(parts, start, x, x_max, left, top, plot_w, plot_h, colors.get(phase, "#2a241c"))
            phase, start = sample.phase, x
    if phase is not None:
        _band(parts, start, xs[-1], x_max, left, top, plot_w, plot_h, colors.get(phase, "#2a241c"))
    for name, values, color, scale in series:
        points = []
        for x, value in zip(xs, values):
            px = left + plot_w * x / x_max
            py = top + plot_h * (1 - min(value / scale, 1))
            points.append(f"{px:.1f},{py:.1f}")
        parts.append(
            f"<polyline fill='none' stroke='{color}' stroke-width='1.6' points='{' '.join(points)}'/>"
        )
    parts.append(
        f"<text x='{left}' y='{height - 12}' fill='#9c988e' font-family='ui-sans-serif,sans-serif' font-size='11'>"
        "CPU is fraction of all cores (full height = 100%). Canaries are multiples of the quiet median (full height = 4x). "
        "Compress is MB/s (full height = 200).</text>"
    )
    legend = "  ".join(
        f"<tspan fill='{color}'>{name}</tspan>" for name, _, color, _ in series
    )
    parts.append(
        f"<text x='{width - 16}' y='18' text-anchor='end' font-family='ui-sans-serif,sans-serif' font-size='11'>{legend}</text>"
    )
    parts.append("</svg>")
    path.write_text("\n".join(parts))
    return path


def _band(parts, start, end, x_max, left, top, plot_w, plot_h, fill) -> None:
    x = left + plot_w * start / x_max
    w = max(1, plot_w * (end - start) / x_max)
    parts.append(f"<rect x='{x:.1f}' y='{top}' width='{w:.1f}' height='{plot_h}' fill='{fill}'/>")


def _bars(samples: list[Sample], path: Path) -> Path:
    grouped: dict[str, list[Sample]] = {}
    for sample in samples:
        grouped.setdefault(sample.phase, []).append(sample)
    rows = []
    for phase, group in grouped.items():
        mem = [s.mem_ratio for s in group if s.mem_ratio is not None]
        cpu = [s.cpu_ratio for s in group if s.cpu_ratio is not None]
        host = [s.cpu for s in group if s.cpu is not None]
        if not mem and not cpu:
            continue
        rows.append(
            (
                phase,
                sum(mem) / len(mem) if mem else 0,
                sum(cpu) / len(cpu) if cpu else 0,
                sum(host) / len(host) if host else 0,
            )
        )
    width, height = 920, 40 + 28 * max(len(rows), 1)
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>",
        "<rect width='100%' height='100%' fill='#141311'/>",
        "<text x='16' y='20' fill='#eceae4' font-family='ui-sans-serif,sans-serif' font-size='13'>Mean canary, by phase</text>",
    ]
    for index, (phase, mem, cpu, host) in enumerate(rows):
        y = 36 + index * 28
        parts.append(
            f"<text x='16' y='{y + 12}' fill='#c8c4ba' font-family='ui-sans-serif,sans-serif' font-size='12'>{phase}</text>"
        )
        _bar(parts, 210, y, mem, 4.0, "#6fbf73")
        _bar(parts, 460, y, cpu, 4.0, "#9ec4d4")
        _bar(parts, 710, y, host, 1.0, "#d49a66")
        parts.append(
            f"<text x='390' y='{y + 12}' fill='#9c988e' font-size='11' font-family='ui-sans-serif,sans-serif'>{mem:.2f}x</text>"
        )
        parts.append(
            f"<text x='640' y='{y + 12}' fill='#9c988e' font-size='11' font-family='ui-sans-serif,sans-serif'>{cpu:.2f}x</text>"
        )
        parts.append(
            f"<text x='890' y='{y + 12}' fill='#9c988e' font-size='11' font-family='ui-sans-serif,sans-serif'>{host * 100:.0f}%</text>"
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts))
    return path


def _bar(parts, x, y, value, scale, color) -> None:
    length = 150 * min(value / scale, 1) if scale else 0
    parts.append(f"<rect x='{x}' y='{y}' width='150' height='14' fill='#2a2926'/>")
    parts.append(f"<rect x='{x}' y='{y}' width='{length:.1f}' height='14' fill='{color}'/>")
