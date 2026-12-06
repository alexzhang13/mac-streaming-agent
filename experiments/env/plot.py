"""Generate 3 publication-quality SVG plots from MacJarvis environment benchmark results.

Run with:
    uv run python experiments/env/plot.py
"""

from __future__ import annotations

import json
from html import escape
from pathlib import Path
from typing import Any


FONT_SANS = "SF Pro Display, -apple-system, ui-sans-serif, sans-serif"
FONT_MONO = "SF Mono, ui-monospace, monospace"


def plot_latency_breakdown(data: dict[str, Any], out_path: Path) -> None:
    tb = data["tier_benchmarks"]
    rows = [
        ("Metadata snapshot (daemon)", tb["metadata_snapshot"]["median_ms"], 0.0, 0.0, tb["metadata_snapshot"]["rss_mb"], "0.8–1.3 ms • Window + idle"),
        ("dHash skip (unchanged)", tb["dhash_skip"]["median_capture_ms"], tb["dhash_skip"]["median_dhash_ms"], 0.0, tb["dhash_skip"]["rss_mb"], "OCR bypassed (0 ms OCR)"),
        ("Vision OCR fast @ 960px", tb["ocr_fast_960"]["median_capture_ms"], 3.0, tb["ocr_fast_960"]["median_ocr_ms"], tb["ocr_fast_960"]["rss_mb"], f"{tb['ocr_fast_960']['median_chars']} ch (downscale hurts .fast)"),
        ("Vision OCR fast @ 1280px", tb["ocr_fast_1280"]["median_capture_ms"], 3.0, tb["ocr_fast_1280"]["median_ocr_ms"], tb["ocr_fast_1280"]["rss_mb"], f"{tb['ocr_fast_1280']['median_chars']} ch"),
        ("Vision OCR fast @ Retina", tb["ocr_fast_full"]["median_capture_ms"], 14.0, tb["ocr_fast_full"]["median_ocr_ms"], tb["ocr_fast_full"]["rss_mb"], f"{tb['ocr_fast_full']['median_chars']} ch (balanced default)"),
        ("Vision OCR accurate @ 960px", tb["ocr_accurate_960"]["median_capture_ms"], 3.0, tb["ocr_accurate_960"]["median_ocr_ms"], tb["ocr_accurate_960"]["rss_mb"], f"{tb['ocr_accurate_960']['median_chars']} ch • conf {tb['ocr_accurate_960']['mean_confidence']:.2f}"),
        ("Vision OCR accurate @ 1280px", tb["ocr_accurate_1280"]["median_capture_ms"], 3.0, tb["ocr_accurate_1280"]["median_ocr_ms"], tb["ocr_accurate_1280"]["rss_mb"], f"{tb['ocr_accurate_1280']['median_chars']} ch • conf {tb['ocr_accurate_1280']['mean_confidence']:.2f}"),
        ("Vision OCR accurate @ Retina", tb["ocr_accurate_full"]["median_capture_ms"], 14.0, tb["ocr_accurate_full"]["median_ocr_ms"], tb["ocr_accurate_full"]["rss_mb"], f"{tb['ocr_accurate_full']['median_chars']} ch • conf {tb['ocr_accurate_full']['mean_confidence']:.2f}"),
    ]

    W, H = 1120, 490
    left, right, top, bottom = 248, 250, 92, 62
    plot_w = W - left - right
    max_ms = max(cap + dh + ocr for _, cap, dh, ocr, _, _ in rows)
    x_max = max(900.0, (int(max_ms / 100) + 1) * 100.0)

    def x_of(ms: float) -> float:
        return left + plot_w * (ms / x_max)

    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>",
        f"<rect width='{W}' height='{H}' fill='#ffffff'/>",
        f"<text x='32' y='36' fill='#0f172a' font-size='19' font-weight='700' font-family='{FONT_SANS}'>Extraction Latency &amp; Memory Footprint by Sensing Tier</text>",
        f"<text x='32' y='57' fill='#64748b' font-size='12' font-family='{FONT_SANS}'>{escape(data['host']['chip'])} ({data['host']['mem_gb']} GB, macOS {data['host']['macos_version']})  •  Median of 5–20 warm daemon trials on Cursor window (1719×867 pt)</text>",
    ]

    # Legend in top-right (well above bars)
    legend = [
        ("Capture / Metadata", "#3b82f6"),
        ("64-bit dHash", "#f59e0b"),
        ("Apple Vision OCR", "#8b5cf6"),
    ]
    lx = W - 430
    for label, color in legend:
        parts.append(f"<rect x='{lx}' y='66' width='12' height='12' rx='3' fill='{color}'/>")
        parts.append(f"<text x='{lx+18}' y='76' fill='#334155' font-size='11.5' font-weight='600' font-family='{FONT_SANS}'>{label}</text>")
        lx += len(label) * 7.2 + 34

    # Grid lines
    step = 100 if x_max <= 900 else 200
    for tick in range(0, int(x_max) + 1, step):
        tx = x_of(tick)
        parts.append(f"<line x1='{tx:.1f}' y1='{top-6}' x2='{tx:.1f}' y2='{H-bottom+6}' stroke='#e2e8f0' stroke-width='1'/>")
        parts.append(f"<text x='{tx:.1f}' y='{H-bottom+24}' fill='#64748b' font-size='11' text-anchor='middle' font-family='{FONT_MONO}'>{tick} ms</text>")

    bar_h = 26
    gap = 15
    for idx, (label, cap, dh, ocr, rss, note) in enumerate(rows):
        y = top + idx * (bar_h + gap)
        total = cap + dh + ocr
        parts.append(f"<text x='{left-14}' y='{y+17}' fill='#1e293b' font-size='12.5' font-weight='600' text-anchor='end' font-family='{FONT_SANS}'>{escape(label)}</text>")

        # Stacked bars
        x_cur = left
        if cap > 0:
            w_cap = max(2.5, x_of(cap) - left)
            parts.append(f"<rect x='{x_cur:.1f}' y='{y}' width='{w_cap:.1f}' height='{bar_h}' rx='3' fill='#3b82f6'/>")
            x_cur += w_cap
        if dh > 0:
            w_dh = max(2.0, x_of(dh) - left)
            parts.append(f"<rect x='{x_cur:.1f}' y='{y}' width='{w_dh:.1f}' height='{bar_h}' fill='#f59e0b'/>")
            x_cur += w_dh
        if ocr > 0:
            w_ocr = max(2.5, x_of(ocr) - left)
            parts.append(f"<rect x='{x_cur:.1f}' y='{y}' width='{w_ocr:.1f}' height='{bar_h}' rx='3' fill='#8b5cf6'/>")
            x_cur += w_ocr

        # Right-side annotation column (aligned cleanly after bar end, guaranteed no overlap)
        ann_x = max(x_cur + 10, left + 16)
        parts.append(
            f"<text x='{ann_x:.1f}' y='{y+12}' fill='#0f172a' font-size='11.5' font-weight='700' font-family='{FONT_MONO}'>"
            f"{total:.1f} ms  <tspan fill='#047857' font-weight='600'>({rss:.0f} MB)</tspan></text>"
        )
        parts.append(
            f"<text x='{ann_x:.1f}' y='{y+25}' fill='#64748b' font-size='10.2' font-family='{FONT_SANS}'>{escape(note)}</text>"
        )

    # Bottom footer callout on RSS reclaim
    rec = tb["daemon_reset_reclaim"]
    parts.append(
        f"<text x='32' y='{H-16}' fill='#475569' font-size='11.5' font-family='{FONT_SANS}'>"
        f"Adaptive memory reclaim: switching to minimal profile restarts MacObserver in {rec['reset_and_ready_ms']:.1f} ms, "
        f"dropping RSS from {rec['rss_before_mb']:.1f} MB → {rec['rss_after_mb']:.1f} MB (−{rec['reclaimed_mb']:.1f} MB reclaimed).</text>"
    )
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def plot_ocr_pareto(data: dict[str, Any], out_path: Path) -> None:
    rows = data["ocr_pareto"]
    apps = list(dict.fromkeys(r["app_name"] for r in rows))
    app_colors = {
        apps[0]: "#2563eb",
        apps[1]: "#7c3aed" if len(apps) > 1 else "#2563eb",
        apps[2]: "#059669" if len(apps) > 2 else "#2563eb",
        apps[3]: "#ea580c" if len(apps) > 3 else "#2563eb",
    }

    W, H = 1160, 520
    # Left panel: Scatter (Latency ms vs Word Recall %), Right panel: Grouped Recall by width for fast vs accurate
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>",
        f"<rect width='{W}' height='{H}' fill='#ffffff'/>",
        f"<text x='32' y='36' fill='#0f172a' font-size='19' font-weight='700' font-family='{FONT_SANS}'>Local Apple Vision OCR: Speed vs Word Recall Tradeoff Across 4 Real Apps</text>",
        f"<text x='32' y='57' fill='#64748b' font-size='12' font-family='{FONT_SANS}'>Measured live on {', '.join(apps)} (reference = accurate @ full Retina). Finding: downscaling hurts .fast; native Retina .fast hits 90–96% recall in ~120 ms.</text>",
    ]

    # Shared Legend (top row, y=72)
    lx = 32
    for app in apps:
        parts.append(f"<circle cx='{lx+6}' cy='75' r='5.5' fill='{app_colors[app]}'/>")
        parts.append(f"<text x='{lx+17}' y='79' fill='#1e293b' font-size='12' font-weight='600' font-family='{FONT_SANS}'>{escape(app)}</text>")
        lx += len(app) * 8 + 42
    lx += 24
    parts.append(f"<circle cx='{lx+6}' cy='75' r='5.5' fill='#ffffff' stroke='#334155' stroke-width='2.2'/>")
    parts.append(f"<text x='{lx+17}' y='79' fill='#334155' font-size='11.5' font-family='{FONT_SANS}'>Hollow = fast</text>")
    lx += 120
    parts.append(f"<circle cx='{lx+6}' cy='75' r='5.5' fill='#334155'/>")
    parts.append(f"<text x='{lx+17}' y='79' fill='#334155' font-size='11.5' font-family='{FONT_SANS}'>Filled = accurate</text>")

    # --- LEFT PANEL: Pareto scatter ---
    px0, py0, pw, ph = 84, 114, 520, 325
    parts.append(f"<rect x='{px0}' y='{py0}' width='{pw}' height='{ph}' fill='#f8fafc' stroke='#cbd5e1' stroke-width='1'/>")
    parts.append(f"<text x='{px0 + pw/2:.1f}' y='{py0 - 12}' fill='#0f172a' font-size='13' font-weight='700' text-anchor='middle' font-family='{FONT_SANS}'>A. Latency vs Word Recall (Pareto Frontier)</text>")

    max_lat = max(r["total_ms"] for r in rows)
    x_hi = max(800.0, (int(max_lat / 100) + 1) * 100.0)

    def sx(ms: float) -> float:
        return px0 + pw * (ms / x_hi)

    def sy(rec: float) -> float:
        return py0 + ph * (1.0 - rec)

    # Sweet spot highlight box (fast @ full Retina region: 90-180ms, 85-100% recall)
    bx1, bx2 = sx(90), sx(190)
    by1, by2 = sy(1.0), sy(0.85)
    parts.append(f"<rect x='{bx1:.1f}' y='{by1:.1f}' width='{bx2-bx1:.1f}' height='{by2-by1:.1f}' rx='6' fill='#dcfce7' stroke='#16a34a' stroke-width='1.2' stroke-dasharray='4,3' opacity='0.85'/>")
    parts.append(f"<text x='{bx2+8:.1f}' y='{by1+18:.1f}' fill='#15803d' font-size='10.8' font-weight='700' font-family='{FONT_SANS}'>Sweet spot:</text>")
    parts.append(f"<text x='{bx2+8:.1f}' y='{by1+32:.1f}' fill='#15803d' font-size='10.3' font-family='{FONT_SANS}'>fast @ full Retina</text>")
    parts.append(f"<text x='{bx2+8:.1f}' y='{by1+45:.1f}' fill='#15803d' font-size='10.3' font-family='{FONT_SANS}'>(~125 ms, 91–96% recall)</text>")

    for tick in range(0, int(x_hi) + 1, 200):
        tx = sx(tick)
        parts.append(f"<line x1='{tx:.1f}' y1='{py0}' x2='{tx:.1f}' y2='{py0+ph}' stroke='#e2e8f0'/>")
        parts.append(f"<text x='{tx:.1f}' y='{py0+ph+18}' fill='#64748b' font-size='10.5' text-anchor='middle' font-family='{FONT_MONO}'>{tick}</text>")
    for pct in (0, 25, 50, 75, 100):
        ty = sy(pct / 100.0)
        parts.append(f"<line x1='{px0}' y1='{ty:.1f}' x2='{px0+pw}' y2='{ty:.1f}' stroke='#e2e8f0'/>")
        parts.append(f"<text x='{px0-10}' y='{ty+4:.1f}' fill='#64748b' font-size='10.5' text-anchor='end' font-family='{FONT_MONO}'>{pct}%</text>")

    parts.append(f"<text x='{px0+pw/2:.1f}' y='{py0+ph+40}' fill='#334155' font-size='11.5' font-weight='600' text-anchor='middle' font-family='{FONT_SANS}'>Total Capture + OCR Latency (ms)</text>")
    parts.append(f"<text x='28' y='{py0+ph/2:.1f}' fill='#334155' font-size='11.5' font-weight='600' text-anchor='middle' font-family='{FONT_SANS}' transform='rotate(-90 28 {py0+ph/2:.1f})'>Word Recall vs Accurate Full (%)</text>")

    for r in rows:
        cx, cy = sx(r["total_ms"]), sy(r["word_recall"])
        col = app_colors[r["app_name"]]
        if r["level"] == "fast":
            parts.append(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='6' fill='#ffffff' stroke='{col}' stroke-width='2.3'/>")
        else:
            parts.append(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='5.8' fill='{col}' opacity='0.88'/>")

    # --- RIGHT PANEL: Mean Word Recall across widths (fast vs accurate) ---
    rx0, ry0, rw, rh = 682, 114, 446, 325
    parts.append(f"<rect x='{rx0}' y='{ry0}' width='{rw}' height='{rh}' fill='#f8fafc' stroke='#cbd5e1' stroke-width='1'/>")
    parts.append(f"<text x='{rx0 + rw/2:.1f}' y='{ry0 - 12}' fill='#0f172a' font-size='13' font-weight='700' text-anchor='middle' font-family='{FONT_SANS}'>B. Mean Word Recall by Resolution (All 4 Apps)</text>")

    widths = ["720px", "960px", "1280px", "full"]
    for pct in (0, 25, 50, 75, 100):
        ty = ry0 + rh * (1.0 - pct / 100.0)
        parts.append(f"<line x1='{rx0}' y1='{ty:.1f}' x2='{rx0+rw}' y2='{ty:.1f}' stroke='#e2e8f0'/>")
        parts.append(f"<text x='{rx0-10}' y='{ty+4:.1f}' fill='#64748b' font-size='10.5' text-anchor='end' font-family='{FONT_MONO}'>{pct}%</text>")

    group_w = rw / len(widths)
    bar_w = 34
    for gi, wl in enumerate(widths):
        gx = rx0 + gi * group_w + group_w / 2
        fast_vals = [r["word_recall"] for r in rows if r["level"] == "fast" and r["width_label"] == wl]
        acc_vals = [r["word_recall"] for r in rows if r["level"] == "accurate" and r["width_label"] == wl]
        fast_mean = sum(fast_vals) / max(1, len(fast_vals))
        acc_mean = sum(acc_vals) / max(1, len(acc_vals))

        # Fast bar (left)
        fh = rh * fast_mean
        fx = gx - bar_w - 4
        fy = ry0 + rh - fh
        parts.append(f"<rect x='{fx:.1f}' y='{fy:.1f}' width='{bar_w}' height='{max(2, fh):.1f}' rx='4' fill='#38bdf8' stroke='#0284c7' stroke-width='1.2'/>")
        parts.append(f"<text x='{fx + bar_w/2:.1f}' y='{fy - 6:.1f}' fill='#0369a1' font-size='10.5' font-weight='700' text-anchor='middle' font-family='{FONT_MONO}'>{fast_mean*100:.0f}%</text>")

        # Accurate bar (right)
        ah = rh * acc_mean
        ax = gx + 4
        ay = ry0 + rh - ah
        parts.append(f"<rect x='{ax:.1f}' y='{ay:.1f}' width='{bar_w}' height='{max(2, ah):.1f}' rx='4' fill='#6366f1' stroke='#4338ca' stroke-width='1.2'/>")
        parts.append(f"<text x='{ax + bar_w/2:.1f}' y='{ay - 6:.1f}' fill='#3730a3' font-size='10.5' font-weight='700' text-anchor='middle' font-family='{FONT_MONO}'>{acc_mean*100:.0f}%</text>")

        parts.append(f"<text x='{gx:.1f}' y='{ry0 + rh + 20}' fill='#1e293b' font-size='11.5' font-weight='600' text-anchor='middle' font-family='{FONT_MONO}'>{wl}</text>")

    # Panel B bar legend inside bottom area (clean, below x-axis)
    parts.append(f"<rect x='{rx0 + 92}' y='{ry0 + rh + 32}' width='12' height='12' rx='3' fill='#38bdf8' stroke='#0284c7'/>")
    parts.append(f"<text x='{rx0 + 110}' y='{ry0 + rh + 42}' fill='#334155' font-size='11.5' font-weight='600' font-family='{FONT_SANS}'>Vision .fast</text>")
    parts.append(f"<rect x='{rx0 + 220}' y='{ry0 + rh + 32}' width='12' height='12' rx='3' fill='#6366f1' stroke='#4338ca'/>")
    parts.append(f"<text x='{rx0 + 238}' y='{ry0 + rh + 42}' fill='#334155' font-size='11.5' font-weight='600' font-family='{FONT_SANS}'>Vision .accurate</text>")

    parts.append(
        f"<text x='32' y='{H-14}' fill='#475569' font-size='11.2' font-family='{FONT_SANS}'>"
        f"Note: On Safari (high-contrast small body text), .fast @ full had lower recall than .accurate @ 960–1280px, making rich=accurate@1280px and balanced=fast@Retina ideal presets.</text>"
    )
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def plot_live_trace(data: dict[str, Any], out_path: Path) -> None:
    rows = data["demo"]["trace_rows"]
    summary = data["demo"]["trace_summary"]
    n = len(rows)

    W, H = 1140, 650
    left, right = 82, 42
    plot_w = W - left - right

    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>",
        f"<rect width='{W}' height='{H}' fill='#ffffff'/>",
        f"<text x='32' y='34' fill='#0f172a' font-size='19' font-weight='700' font-family='{FONT_SANS}'>Live 28-Tick Trace: Perceptual dHash Gating, Token Savings &amp; Memory Reclaim</text>",
        f"<text x='32' y='55' fill='#64748b' font-size='12' font-family='{FONT_SANS}'>"
        f"OCR runs cut {summary['ocr_reduction_pct']:.1f}% ({summary['ocr_runs']}/{summary['ticks']} ticks)  •  "
        f"Tokens fed to StreamingLLM cut {summary['token_reduction_pct']:.1f}% ({summary['naive_total_tokens']:,} → {summary['emitted_total_tokens']:,})  •  "
        f"RSS drops {summary['peak_rss_mb']:.0f} → {summary['minimal_mode_rss_mb']:.1f} MB in minimal mode</text>",
    ]

    def tx(tick: int) -> float:
        return left + plot_w * (tick - 0.5) / n

    # Phase shading bands across all 3 panels
    phases = [
        (1, 8, "#eff6ff", "App 1 (Notion)"),
        (9, 14, "#f5f3ff", "App 2 (Cursor)"),
        (15, 20, "#ecfdf5", "App 3 (Safari)"),
        (21, 24, "#fffbeb", "Focus return"),
        (25, 28, "#fef2f2", "Minimal budget"),
    ]

    panels = [
        (92, 138, "A. Per-Tick Latency (ms)"),
        (274, 145, "B. Cumulative Tokens Sent to StreamingLLM"),
        (462, 132, "C. MacObserver Daemon Physical Footprint (MB)"),
    ]

    # Phase header labels once above Panel A
    for a, b, bg, label in phases:
        x1 = left + plot_w * (a - 1) / n
        x2 = left + plot_w * b / n
        parts.append(f"<text x='{(x1+x2)/2:.1f}' y='84' fill='#475569' font-size='10.5' font-weight='700' text-anchor='middle' font-family='{FONT_SANS}'>{label}</text>")
        for py, ph, _ in panels:
            parts.append(f"<rect x='{x1:.1f}' y='{py}' width='{x2-x1:.1f}' height='{ph}' fill='{bg}' opacity='0.55'/>")

    for py, ph, title in panels:
        parts.append(f"<rect x='{left}' y='{py}' width='{plot_w}' height='{ph}' fill='none' stroke='#cbd5e1' stroke-width='1'/>")
        parts.append(f"<text x='{left+10}' y='{py+17}' fill='#0f172a' font-size='12' font-weight='700' font-family='{FONT_SANS}'>{title}</text>")

    # --- Panel A: Per-tick latency bars ---
    pyA, phA, _ = panels[0]
    yA_max = max(200.0, (int(max(r["total_ms"] for r in rows) / 50) + 1) * 50.0)
    for tv in (0, int(yA_max // 2), int(yA_max)):
        yy = pyA + phA - (phA - 24) * (tv / yA_max)
        parts.append(f"<line x1='{left}' y1='{yy:.1f}' x2='{left+plot_w}' y2='{yy:.1f}' stroke='#e2e8f0'/>")
        parts.append(f"<text x='{left-8}' y='{yy+4:.1f}' fill='#64748b' font-size='10' text-anchor='end' font-family='{FONT_MONO}'>{tv}</text>")

    bw = max(8.0, (plot_w / n) * 0.58)
    for r in rows:
        cx = tx(r["tick"])
        bh = (phA - 24) * (r["total_ms"] / yA_max)
        yy = pyA + phA - bh
        if r["ocr_ms"] > 0:
            col = "#7c3aed"
        elif r["dhash_skipped"]:
            col = "#38bdf8"
        else:
            col = "#10b981"
        parts.append(f"<rect x='{cx - bw/2:.1f}' y='{yy:.1f}' width='{bw:.1f}' height='{max(2, bh):.1f}' rx='2.5' fill='{col}'/>")

    # Legend inside top-right of Panel A
    legA = [("Vision OCR run", "#7c3aed"), ("dHash skip (0ms OCR)", "#38bdf8"), ("Minimal metadata", "#10b981")]
    lx = left + plot_w - 415
    for lab, col in legA:
        parts.append(f"<rect x='{lx}' y='{pyA+7}' width='10' height='10' rx='2' fill='{col}'/>")
        parts.append(f"<text x='{lx+14}' y='{pyA+16}' fill='#334155' font-size='10.5' font-weight='600' font-family='{FONT_SANS}'>{lab}</text>")
        lx += len(lab) * 6.5 + 28

    # --- Panel B: Cumulative tokens (Naive vs MacJarvis) ---
    pyB, phB, _ = panels[1]
    cum_naive, cum_emit = [], []
    sn, se = 0, 0
    for r in rows:
        sn += r["naive_tokens"]
        se += r["emitted_tokens"]
        cum_naive.append((r["tick"], sn))
        cum_emit.append((r["tick"], se))
    yB_max = max(2000, ((int(sn * 1.25) + 1999) // 2000) * 2000)

    def yB(val: float) -> float:
        return pyB + phB - (phB - 24) * (val / yB_max)

    for frac in (0.0, 0.5, 1.0):
        tv = int(yB_max * frac)
        yy = yB(tv)
        parts.append(f"<line x1='{left}' y1='{yy:.1f}' x2='{left+plot_w}' y2='{yy:.1f}' stroke='#e2e8f0'/>")
        parts.append(f"<text x='{left-8}' y='{yy+4:.1f}' fill='#64748b' font-size='10' text-anchor='end' font-family='{FONT_MONO}'>{tv:,}</text>")

    naive_pts = " ".join(f"{tx(t):.1f},{yB(v):.1f}" for t, v in cum_naive)
    emit_pts = " ".join(f"{tx(t):.1f},{yB(v):.1f}" for t, v in cum_emit)
    # Shaded savings polygon between naive and emitted
    poly_pts = naive_pts + " " + " ".join(f"{tx(t):.1f},{yB(v):.1f}" for t, v in reversed(cum_emit))
    parts.append(f"<polygon points='{poly_pts}' fill='#fecaca' opacity='0.28'/>")
    parts.append(f"<polyline points='{naive_pts}' fill='none' stroke='#dc2626' stroke-width='2.4' stroke-dasharray='6,4'/>")
    parts.append(f"<polyline points='{emit_pts}' fill='none' stroke='#059669' stroke-width='2.8'/>")

    # End labels neatly positioned cleanly above each line with zero overlap
    parts.append(f"<text x='{tx(n)-6:.1f}' y='{yB(sn)-10:.1f}' fill='#b91c1c' font-size='11' font-weight='700' text-anchor='end' font-family='{FONT_MONO}'>Naive polling: {sn:,} tok</text>")
    parts.append(f"<text x='{tx(n)-6:.1f}' y='{yB(se)-10:.1f}' fill='#047857' font-size='11' font-weight='700' text-anchor='end' font-family='{FONT_MONO}'>MacJarvis: {se:,} tok (−{summary['token_reduction_pct']:.1f}%)</text>")

    # --- Panel C: Observer RSS (MB) ---
    pyC, phC, _ = panels[2]
    yC_max = max(160.0, (int(max(r["observer_rss_mb"] for r in rows) / 40) + 1) * 40.0)

    def yC(mb: float) -> float:
        return pyC + phC - (phC - 24) * (mb / yC_max)

    for tv in (0, int(yC_max // 2), int(yC_max)):
        yy = yC(tv)
        parts.append(f"<line x1='{left}' y1='{yy:.1f}' x2='{left+plot_w}' y2='{yy:.1f}' stroke='#e2e8f0'/>")
        parts.append(f"<text x='{left-8}' y='{yy+4:.1f}' fill='#64748b' font-size='10' text-anchor='end' font-family='{FONT_MONO}'>{tv} MB</text>")

    rss_pts = " ".join(f"{tx(r['tick']):.1f},{yC(r['observer_rss_mb']):.1f}" for r in rows)
    parts.append(f"<polyline points='{rss_pts}' fill='none' stroke='#2563eb' stroke-width='2.6'/>")
    for r in rows:
        parts.append(f"<circle cx='{tx(r['tick']):.1f}' cy='{yC(r['observer_rss_mb']):.1f}' r='3.2' fill='#1d4ed8'/>")

    # Annotate minimal mode reclaim drop cleanly
    x_drop = tx(25)
    parts.append(f"<line x1='{x_drop:.1f}' y1='{pyC+20}' x2='{x_drop:.1f}' y2='{pyC+phC}' stroke='#dc2626' stroke-width='1.3' stroke-dasharray='4,3'/>")
    parts.append(f"<text x='{x_drop - 8:.1f}' y='{pyC+44}' fill='#b91c1c' font-size='10.8' font-weight='700' text-anchor='end' font-family='{FONT_SANS}'>set_budget('minimal') → reset daemon</text>")
    parts.append(f"<text x='{tx(28)-4:.1f}' y='{yC(rows[-1]['observer_rss_mb']) - 10:.1f}' fill='#1d4ed8' font-size='10.8' font-weight='700' text-anchor='end' font-family='{FONT_MONO}'>{rows[-1]['observer_rss_mb']:.1f} MB</text>")

    # X-axis tick labels below Panel C
    for tick in range(1, n + 1):
        if tick == 1 or tick % 4 == 0 or tick == n:
            parts.append(f"<text x='{tx(tick):.1f}' y='{pyC+phC+18}' fill='#64748b' font-size='10.5' text-anchor='middle' font-family='{FONT_MONO}'>{tick}</text>")
    parts.append(f"<text x='{left+plot_w/2:.1f}' y='{H-12}' fill='#334155' font-size='11.5' font-weight='600' text-anchor='middle' font-family='{FONT_SANS}'>Observation Poll Tick</text>")

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    res_dir = Path(__file__).resolve().parent / "results"
    data = json.loads((res_dir / "benchmark_results.json").read_text(encoding="utf-8"))

    p1 = res_dir / "latency_breakdown.svg"
    p2 = res_dir / "ocr_pareto.svg"
    p3 = res_dir / "live_trace_efficiency.svg"

    plot_latency_breakdown(data, p1)
    plot_ocr_pareto(data, p2)
    plot_live_trace(data, p3)
    print("Generated plots:", p1.name, p2.name, p3.name)


if __name__ == "__main__":
    main()
