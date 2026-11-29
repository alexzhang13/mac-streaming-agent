"""Generate publication-quality SVG + PNG comparison chart for Phase 3 A/B benchmark (zero deps)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

RESULTS = Path("experiments/metal_kernels/results/phase3_3way_ab.json")
OUT_SVG = Path("experiments/metal_kernels/results/phase3_comparison.svg")
OUT_PNG = Path("experiments/metal_kernels/results/phase3_comparison.png")


def main():
    data = json.loads(RESULTS.read_text())
    by_label = {b["label"]: b for b in data["benchmarks"]}

    mlx_128 = by_label["Stock MLX (256 MB cap) @ 128"]
    nat_128_q8 = by_label["Native Metal (resident, q8/fp16) @ 128"]
    mlx_8k = by_label["Stock MLX (256 MB cap) @ 8192"]
    nat_8k_res_bf16 = by_label["Native Metal (resident, bf16/fp32) @ 8192"]
    nat_8k_res_q8 = by_label["Native Metal (resident, q8/fp16) @ 8192"]
    nat_8k_mmap_q8 = by_label["Native Metal (mmap, q8/fp16) @ 8192"]
    nat_8k_yield4 = by_label["Native Metal (resident, q8/fp16, yield4) @ 8192"]

    W, H = 1280, 440
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '<pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">',
        '<rect width="8" height="8" fill="#d1fae5"/>',
        '<line x1="0" y1="0" x2="0" y2="8" stroke="#059669" stroke-width="2.5"/>',
        '</pattern>',
        '<style>',
        'text { font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", Helvetica, Arial, sans-serif; fill: #111827; }',
        '.title { font-size: 16px; font-weight: 700; }',
        '.panel-title { font-size: 13px; font-weight: 700; fill: #1f2937; }',
        '.axis { font-size: 10.5px; fill: #4b5563; }',
        '.val { font-size: 10.5px; font-weight: 700; }',
        '.sub { font-size: 9.5px; fill: #374151; }',
        '.leg { font-size: 10px; fill: #374151; }',
        '</style>',
        '</defs>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="28" text-anchor="middle" class="title">'
        'Apple M4 Pro (24 GB) · Qwen3.5-4B-MLX-4bit: Stock MLX vs. Zero-Alloc Native Swift+Metal (32/32 Token Parity)</text>',
    ]

    # Helper for panel box
    def panel_frame(px, py, pw, ph, title, ylabel, yticks, ymax):
        parts.append(f'<text x="{px + pw/2}" y="{py - 12}" text-anchor="middle" class="panel-title">{title}</text>')
        parts.append(f'<line x1="{px}" y1="{py}" x2="{px}" y2="{py+ph}" stroke="#9ca3af" stroke-width="1"/>')
        parts.append(f'<line x1="{px}" y1="{py+ph}" x2="{px+pw}" y2="{py+ph}" stroke="#9ca3af" stroke-width="1"/>')
        for yt in yticks:
            yy = py + ph - (yt / ymax) * ph
            parts.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
            parts.append(f'<text x="{px - 7}" y="{yy + 3.5:.1f}" text-anchor="end" class="axis">{yt:g}</text>')
        parts.append(f'<text transform="translate({px - 36}, {py + ph/2}) rotate(-90)" text-anchor="middle" class="axis">{ylabel}</text>')

    # =========================================================================
    # Panel A: Memory Footprint @ 8K Context
    # =========================================================================
    px, py, pw, ph = 65, 72, 365, 285
    ymax_a = 10.8
    panel_frame(px, py, pw, ph, "A. Memory Footprint @ 8K Context", "Memory (GiB)", [0, 2, 4, 6, 8, 10], ymax_a)

    bars_a = [
        ("Stock MLX\n(uncapped*)", 9590.0 / 1024, 0.0, "#9ca3af", "9.37 GiB"),
        ("Stock MLX\n(256M cap)", mlx_8k["phys_end_mb"] / 1024, 0.0, "#ef4444", f"{mlx_8k['phys_end_mb']/1024:.2f} GiB"),
        ("Native\n(res BF16)", nat_8k_res_bf16["phys_end_mb"] / 1024, 0.0, "#3b82f6", f"{nat_8k_res_bf16['phys_end_mb']/1024:.2f} GiB"),
        ("Native\n(res Q8)", nat_8k_res_q8["phys_end_mb"] / 1024, 0.0, "#10b981", f"{nat_8k_res_q8['phys_end_mb']/1024:.2f} GiB"),
        ("Native\n(mmap Q8)", nat_8k_mmap_q8["phys_end_mb"] / 1024, nat_8k_mmap_q8["weights_mb"] / 1024, "#059669", "252 MiB"),
    ]
    bw = 46
    gap = (pw - len(bars_a) * bw) / (len(bars_a) + 1)
    for i, (lbl, dirty, clean, col, txt) in enumerate(bars_a):
        bx = px + gap + i * (bw + gap)
        bh = (dirty / ymax_a) * ph
        by = py + ph - bh
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        if clean > 0:
            ch = (clean / ymax_a) * ph
            cy = by - ch
            parts.append(f'<rect x="{bx:.1f}" y="{cy:.1f}" width="{bw}" height="{ch:.1f}" fill="url(#hatch)" stroke="#059669" stroke-width="1.2" rx="3"/>')
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{cy - 16:.1f}" text-anchor="middle" class="val" fill="#065f46">{txt} dirty</text>')
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{cy - 4:.1f}" text-anchor="middle" class="sub">(+2.20G clean)</text>')
        else:
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" class="val">{txt}</text>')
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{py + ph + 15 + li*13:.1f}" text-anchor="middle" class="axis">{line}</text>')

    # Legend Panel A
    parts.append(f'<rect x="{px+150}" y="{py+6}" width="11" height="11" fill="#059669" rx="2"/>')
    parts.append(f'<text x="{px+166}" y="{py+15}" class="leg">Dirty/Anon (ri_phys_footprint)</text>')
    parts.append(f'<rect x="{px+150}" y="{py+22}" width="11" height="11" fill="url(#hatch)" stroke="#059669" rx="2"/>')
    parts.append(f'<text x="{px+166}" y="{py+31}" class="leg">Clean mmap (OS-purgeable, 0 swap)</text>')

    # =========================================================================
    # Panel B: Decode Throughput (tok/s)
    # =========================================================================
    px2, py2, pw2, ph2 = 495, 72, 355, 285
    ymax_b = 110.0
    panel_frame(px2, py2, pw2, ph2, "B. Median Decode Throughput", "Tokens / sec", [0, 20, 40, 60, 80, 100], ymax_b)

    # Roofline line
    ry = py2 + ph2 - (99.7 / ymax_b) * ph2
    parts.append(f'<line x1="{px2}" y1="{ry:.1f}" x2="{px2+pw2}" y2="{ry:.1f}" stroke="#6b7280" stroke-width="1.3" stroke-dasharray="5,4"/>')
    parts.append(f'<text x="{px2+pw2-4}" y="{ry - 5:.1f}" text-anchor="end" class="sub">8K Roofline: 99.7 tok/s (273 GB/s)</text>')

    groups_b = [
        ("Short (128)", [
            (mlx_128["median_tok_per_sec"], "#ef4444", False),
            (1000.0 / nat_128_q8["median_ms_per_tok"], "#10b981", False),
        ]),
        ("8K Wrapped", [
            (mlx_8k["median_tok_per_sec"], "#ef4444", False),
            (1000.0 / nat_8k_res_q8["median_ms_per_tok"], "#10b981", False),
            (1000.0 / nat_8k_mmap_q8["median_ms_per_tok"], "#059669", True),
        ]),
        ("8K Yield-4", [
            (1000.0 / nat_8k_yield4["median_ms_per_tok"], "#0284c7", False),
        ]),
    ]
    centers_b = [px2 + 65, px2 + 190, px2 + 305]
    bw2 = 30
    for gi, (glbl, items) in enumerate(groups_b):
        cx = centers_b[gi]
        total_w = len(items) * bw2 + (len(items) - 1) * 6
        start_x = cx - total_w / 2
        for bi, (val, col, hatched) in enumerate(items):
            bx = start_x + bi * (bw2 + 6)
            bh = (val / ymax_b) * ph2
            by = py2 + ph2 - bh
            fill = "url(#hatch)" if hatched else col
            stroke = ' stroke="#065f46" stroke-width="1.5"' if hatched else ""
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw2}" height="{bh:.1f}" fill="{fill}"{stroke} rx="3"/>')
            parts.append(f'<text x="{bx + bw2/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" class="val">{val:.1f}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{py2 + ph2 + 16:.1f}" text-anchor="middle" class="axis">{glbl}</text>')

    # Legend Panel B
    leg_b = [("#ef4444", "Stock MLX (256M cap)", False),
             ("#10b981", "Native (res Q8/FP16)", False),
             ("#059669", "Native (mmap Q8/FP16)", True),
             ("#0284c7", "Native (+yield-4, <1.9ms)", False)]
    for i, (col, txt, h) in enumerate(leg_b):
        lx = px2 + 8 + (i % 2) * 165
        ly = py2 + ph2 + 34 + (i // 2) * 16
        fill = "url(#hatch)" if h else col
        st = ' stroke="#065f46"' if h else ""
        parts.append(f'<rect x="{lx}" y="{ly}" width="10" height="10" fill="{fill}"{st} rx="2"/>')
        parts.append(f'<text x="{lx + 15}" y="{ly + 9}" class="leg">{txt}</text>')

    # =========================================================================
    # Panel C: Operational Overheads (Load, Eviction Stall, Decode Churn)
    # =========================================================================
    px3, py3, pw3, ph3 = 915, 72, 335, 285
    ymax_c = 125.0
    panel_frame(px3, py3, pw3, ph3, "C. Load, Evict Stall & Alloc Churn", "% of Stock MLX (Lower = Better)", [0, 25, 50, 75, 100], ymax_c)

    metrics_c = [
        ("Cold Load", mlx_8k["load_ms"], nat_8k_mmap_q8["load_and_compile_ms"], "ms"),
        ("8K Eviction", mlx_8k["evict_256_ms"], 0.0, "ms"),
        ("60-Tok Churn", mlx_8k["phys_delta_decode_mb"], 0.0, "MiB"),
    ]
    centers_c = [px3 + 62, px3 + 168, px3 + 274]
    bw3 = 34
    for i, (mlbl, v_mlx, v_nat, unit) in enumerate(metrics_c):
        cx = centers_c[i]
        # MLX bar = 100%
        x1 = cx - bw3 - 3
        h1 = (100.0 / ymax_c) * ph3
        y1 = py3 + ph3 - h1
        parts.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bw3}" height="{h1:.1f}" fill="#ef4444" rx="3"/>')
        parts.append(f'<text x="{x1 + bw3/2:.1f}" y="{y1 - 15:.1f}" text-anchor="middle" class="val" fill="#991b1b">{v_mlx:.1f}</text>')
        parts.append(f'<text x="{x1 + bw3/2:.1f}" y="{y1 - 4:.1f}" text-anchor="middle" class="sub" fill="#991b1b">{unit}</text>')

        # Native bar
        pct = (v_nat / v_mlx * 100.0) if v_mlx > 0 else 0.0
        x2 = cx + 3
        h2 = max((pct / ymax_c) * ph3, 2.5)
        y2 = py3 + ph3 - h2
        parts.append(f'<rect x="{x2:.1f}" y="{y2:.1f}" width="{bw3}" height="{h2:.1f}" fill="#059669" rx="3"/>')
        v_txt = f"{v_nat:.1f}" if v_nat > 0 else "0.0"
        parts.append(f'<text x="{x2 + bw3/2:.1f}" y="{y2 - 15:.1f}" text-anchor="middle" class="val" fill="#065f46">{v_txt}</text>')
        parts.append(f'<text x="{x2 + bw3/2:.1f}" y="{y2 - 4:.1f}" text-anchor="middle" class="sub" fill="#065f46">{unit}</text>')

        parts.append(f'<text x="{cx:.1f}" y="{py3 + ph3 + 16:.1f}" text-anchor="middle" class="axis">{mlbl}</text>')

    # Legend Panel C
    parts.append(f'<rect x="{px3+35}" y="{py3+ph3+38}" width="10" height="10" fill="#ef4444" rx="2"/>')
    parts.append(f'<text x="{px3+50}" y="{py3+ph3+47}" class="leg">Stock MLX (256M cap)</text>')
    parts.append(f'<rect x="{px3+175}" y="{py3+ph3+38}" width="10" height="10" fill="#059669" rx="2"/>')
    parts.append(f'<text x="{px3+190}" y="{py3+ph3+47}" class="leg">Native (mmap Q8/FP16)</text>')

    # Footnote
    parts.append(f'<text x="65" y="{H - 12}" class="sub">*Stock MLX uncapped (9.59 GiB) from prior M4 Pro study (wiki/experiments/m4-pro-adaptive-llm-study.md); all other bars measured sequentially in isolated subprocesses on 2026-11-29.</text>')
    parts.append('</svg>')

    OUT_SVG.write_text("\n".join(parts))
    print(f"Wrote SVG -> {OUT_SVG}")
    subprocess.run(["swift", "docs/diagrams/svg2png.swift", str(OUT_SVG), str(OUT_PNG), str(W), str(H)], check=True)
    print(f"Wrote PNG -> {OUT_PNG}")


if __name__ == "__main__":
    main()
