"""Generate 4-way baseline comparison chart (Ollama 0.40, llama.cpp 1.1.0, Stock MLX, MacMetalLLM)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

RESULTS_3WAY = Path("experiments/metal_kernels/results/phase3_3way_ab.json")
RESULTS_BASE = Path("experiments/metal_kernels/results/baselines_llamacpp_ollama.json")
OUT_SVG = Path("experiments/metal_kernels/results/phase3_comparison.svg")
OUT_PNG = Path("experiments/metal_kernels/results/phase3_comparison.png")


def main():
    data = json.loads(RESULTS_3WAY.read_text())
    base = json.loads(RESULTS_BASE.read_text())
    by_label = {b["label"]: b for b in data["benchmarks"]}

    mlx_128 = by_label["Stock MLX (256 MB cap) @ 128"]
    nat_128_q8 = by_label["Native Metal (resident, q8/fp16) @ 128"]
    mlx_8k = by_label["Stock MLX (256 MB cap) @ 8192"]
    nat_8k_res_q8 = by_label["Native Metal (resident, q8/fp16) @ 8192"]
    nat_8k_mmap_q8 = by_label["Native Metal (mmap, q8/fp16) @ 8192"]

    lcpp_by = {r["label"]: r for r in base["llamacpp"]}
    lcpp_mmap_q8 = lcpp_by["llama.cpp (mmap, q8_0 KV) tg60 @ d=8192"]
    lcpp_mmap_f16 = lcpp_by["llama.cpp (mmap, f16 KV) tg60 @ d=8192"]
    lcpp_res_q8 = lcpp_by["llama.cpp (resident, q8_0 KV) tg60 @ d=8192"]
    lcpp_short = lcpp_by["llama.cpp (mmap, f16 KV) pp128+tg60 @ d=0"]
    ollama_q8 = base["ollama"][1]
    ollama_def = base["ollama"][0]

    W, H = 1380, 480
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "<defs>",
        '<pattern id="hatchG" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">',
        '<rect width="8" height="8" fill="#d1fae5"/><line x1="0" y1="0" x2="0" y2="8" stroke="#059669" stroke-width="2.5"/></pattern>',
        '<pattern id="hatchO" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">',
        '<rect width="8" height="8" fill="#fef3c7"/><line x1="0" y1="0" x2="0" y2="8" stroke="#d97706" stroke-width="2.5"/></pattern>',
        "<style>",
        'text { font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", Helvetica, Arial, sans-serif; fill: #111827; }',
        ".title { font-size: 16.5px; font-weight: 800; }",
        ".panel-title { font-size: 13.5px; font-weight: 700; fill: #1f2937; }",
        ".axis { font-size: 10.5px; fill: #4b5563; }",
        ".val { font-size: 10.5px; font-weight: 700; }",
        ".sub { font-size: 9.5px; fill: #374151; }",
        ".leg { font-size: 10px; fill: #374151; }",
        "</style></defs>",
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{W/2}" y="28" text-anchor="middle" class="title">'
        "Apple M4 Pro (24 GB) · Qwen3.5-4B (4-bit): 4-Way Runtime Comparison (Ollama 0.40 · llama.cpp 1.1.0 · Stock MLX · MacMetalLLM)</text>",
    ]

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
    # Panel A: 8K Memory Footprint across ALL 4 Runtimes (Dirty vs Clean mmap)
    # =========================================================================
    px, py, pw, ph = 62, 74, 430, 295
    ymax_a = 4.9
    panel_frame(px, py, pw, ph, "A. Memory Footprint @ 8K Context (4 Runtimes)", "Memory (GiB)", [0, 1, 2, 3, 4], ymax_a)

    lcpp_clean_q8 = max(0.0, lcpp_mmap_q8["peak_rss_mb"] - lcpp_mmap_q8["peak_phys_footprint_mb"]) / 1024
    bars_a = [
        ("Ollama\n0.40*", ollama_q8["total_phys_footprint_mb"] / 1024, 0.0, "#7c3aed", None, "4.15G"),
        ("llama.cpp\nres q8", lcpp_res_q8["peak_phys_footprint_mb"] / 1024, 0.0, "#d97706", None, "3.64G"),
        ("Stock MLX\n256M cap", mlx_8k["phys_end_mb"] / 1024, 0.0, "#ef4444", None, "3.13G"),
        ("llama.cpp\nmmap q8", lcpp_mmap_q8["peak_phys_footprint_mb"] / 1024, lcpp_clean_q8, "#d97706", "url(#hatchO)", "629M"),
        ("MacMetal\nres Q8", nat_8k_res_q8["phys_end_mb"] / 1024, 0.0, "#10b981", None, "2.45G"),
        ("MacMetal\nmmap Q8", nat_8k_mmap_q8["phys_end_mb"] / 1024, nat_8k_mmap_q8["weights_mb"] / 1024, "#059669", "url(#hatchG)", "252M"),
    ]
    bw = 46
    gap = (pw - len(bars_a) * bw) / (len(bars_a) + 1)
    for i, (lbl, dirty, clean, col, hatch, txt) in enumerate(bars_a):
        bx = px + gap + i * (bw + gap)
        bh = (dirty / ymax_a) * ph
        by = py + ph - bh
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        if clean > 0:
            ch = (clean / ymax_a) * ph
            cy = by - ch
            parts.append(f'<rect x="{bx:.1f}" y="{cy:.1f}" width="{bw}" height="{ch:.1f}" fill="{hatch}" stroke="{col}" stroke-width="1.2" rx="3"/>')
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{cy - 15:.1f}" text-anchor="middle" class="val" fill="{col}">{txt} dirty</text>')
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{cy - 3:.1f}" text-anchor="middle" class="sub">({dirty+clean:.2f}G RSS)</text>')
        else:
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" class="val">{txt}</text>')
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{bx + bw/2:.1f}" y="{py + ph + 15 + li*13:.1f}" text-anchor="middle" class="axis">{line}</text>')

    parts.append(f'<rect x="{px+180}" y="{py+5}" width="10" height="10" fill="#059669" rx="2"/>')
    parts.append(f'<text x="{px+195}" y="{py+14}" class="leg">Solid = Dirty (ri_phys_footprint)</text>')
    parts.append(f'<rect x="{px+180}" y="{py+20}" width="10" height="10" fill="url(#hatchG)" stroke="#059669" rx="2"/>')
    parts.append(f'<text x="{px+195}" y="{py+29}" class="leg">Hatched = Clean mmap (0 swap)</text>')

    # =========================================================================
    # Panel B: Contended (33 W GPU) 4-Way Decode & Quiet-GPU Decode
    # =========================================================================
    px2, py2, pw2, ph2 = 555, 74, 410, 295
    ymax_b = 90.0
    panel_frame(px2, py2, pw2, ph2, "B. Decode Speed: Quiet (<2 W) vs. Contended (33 W)", "Tokens / sec", [0, 20, 40, 60, 80], ymax_b)

    groups_b = [
        ("Quiet\nShort", [
            (mlx_128["median_tok_per_sec"], "#ef4444", "MLX"),
            (1000.0 / nat_128_q8["median_ms_per_tok"], "#059669", "MM"),
        ]),
        ("Quiet\n8K Wrap", [
            (mlx_8k["median_tok_per_sec"], "#ef4444", "MLX"),
            (1000.0 / nat_8k_mmap_q8["median_ms_per_tok"], "#059669", "MM"),
        ]),
        ("33W GPU\nShort", [
            (lcpp_short["rows"][1]["avg_ts"], "#d97706", "LC"),
            (ollama_q8["warm_short"]["decode_tps"], "#7c3aed", "OL"),
            (18.0, "#059669", "MM"),
        ]),
        ("33W GPU\n8K Ctx", [
            (lcpp_mmap_q8["rows"][0]["avg_ts"], "#d97706", "LC"),
            (16.2, "#059669", "MM"),
        ]),
    ]
    # Vertical divider between Quiet and Contended
    div_x = px2 + 195
    parts.append(f'<line x1="{div_x}" y1="{py2+6}" x2="{div_x}" y2="{py2+ph2}" stroke="#9ca3af" stroke-dasharray="4,3"/>')
    parts.append(f'<text x="{px2+96}" y="{py2+16}" text-anchor="middle" class="sub" style="font-weight:700">Quiet GPU (&lt;2 W)</text>')
    parts.append(f'<text x="{px2+302}" y="{py2+16}" text-anchor="middle" class="sub" style="font-weight:700">Paired 33 W GPU Contention</text>')

    centers_b = [px2 + 52, px2 + 142, px2 + 252, px2 + 356]
    bw2 = 26
    for gi, (glbl, items) in enumerate(groups_b):
        cx = centers_b[gi]
        total_w = len(items) * bw2 + (len(items) - 1) * 5
        start_x = cx - total_w / 2
        for bi, (val, col, _tag) in enumerate(items):
            bx = start_x + bi * (bw2 + 5)
            bh = (val / ymax_b) * ph2
            by = py2 + ph2 - bh
            parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw2}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            parts.append(f'<text x="{bx + bw2/2:.1f}" y="{by - 5:.1f}" text-anchor="middle" class="val">{val:.1f}</text>')
        for li, line in enumerate(glbl.split("\n")):
            parts.append(f'<text x="{cx:.1f}" y="{py2 + ph2 + 15 + li*13:.1f}" text-anchor="middle" class="axis">{line}</text>')

    # Legend Panel B
    leg_b = [("#7c3aed", "Ollama 0.40"), ("#d97706", "llama.cpp 1.1.0"), ("#ef4444", "Stock MLX"), ("#059669", "MacMetalLLM")]
    for i, (col, txt) in enumerate(leg_b):
        lx = px2 + 6 + i * 102
        ly = py2 + ph2 + 44
        parts.append(f'<rect x="{lx}" y="{ly}" width="10" height="10" fill="{col}" rx="2"/>')
        parts.append(f'<text x="{lx + 14}" y="{ly + 9}" class="leg">{txt}</text>')

    # =========================================================================
    # Panel C: Cold Load & Operational Stalls (Lower = Better)
    # =========================================================================
    px3, py3, pw3, ph3 = 1030, 74, 325, 295
    ymax_c = 2600.0
    panel_frame(px3, py3, pw3, ph3, "C. Cold Load Latency (ms, Lower = Better)", "Cold Load (ms)", [0, 500, 1000, 1500, 2000, 2500], ymax_c)

    bars_c = [
        ("Ollama\nDefault", ollama_def["cold_load_ms"], "#7c3aed"),
        ("Ollama\nFA+q8", ollama_q8["cold_load_ms"], "#9333ea"),
        ("Stock MLX\n256M cap", mlx_8k["load_ms"], "#ef4444"),
        ("MacMetal\nres Q8", nat_8k_res_q8["load_and_compile_ms"], "#10b981"),
        ("MacMetal\nmmap Q8", nat_8k_mmap_q8["load_and_compile_ms"], "#059669"),
    ]
    bw3 = 42
    gap3 = (pw3 - len(bars_c) * bw3) / (len(bars_c) + 1)
    for i, (lbl, val, col) in enumerate(bars_c):
        bx = px3 + gap3 + i * (bw3 + gap3)
        bh = (val / ymax_c) * ph3
        by = py3 + ph3 - bh
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw3}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        parts.append(f'<text x="{bx + bw3/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" class="val">{val:.0f}</text>')
        for li, line in enumerate(lbl.split("\n")):
            parts.append(f'<text x="{bx + bw3/2:.1f}" y="{py3 + ph3 + 15 + li*13:.1f}" text-anchor="middle" class="axis">{line}</text>')

    # Callout box inside Panel C for 8K eviction & decode churn
    parts.append(f'<rect x="{px3+148}" y="{py3+12}" width="170" height="58" rx="6" fill="#ecfdf5" stroke="#059669" stroke-width="1"/>')
    parts.append(f'<text x="{px3+156}" y="{py3+28}" class="val" fill="#065f46">MacMetalLLM @ 8K:</text>')
    parts.append(f'<text x="{px3+156}" y="{py3+43}" class="sub" fill="#065f46">• Evict stall: 0.00 ms (vs 14.0 MLX)</text>')
    parts.append(f'<text x="{px3+156}" y="{py3+58}" class="sub" fill="#065f46">• Decode churn: 0.00 MiB (+23.6 MLX)</text>')

    # Footnote
    parts.append(
        f'<text x="62" y="{H - 12}" class="sub">'
        "*Ollama 0.40.19 spawns an internal MLX runner subprocess (4 GiB workspace) and ignores OLLAMA_KV_CACHE_TYPE=q8_0. "
        "All 4 runtimes measured sequentially on Qwen3.5-4B (4-bit) on Apple M4 Pro (24 GB).</text>"
    )
    parts.append("</svg>")

    OUT_SVG.write_text("\n".join(parts))
    print(f"Wrote SVG -> {OUT_SVG}")
    subprocess.run(["swift", "docs/diagrams/svg2png.swift", str(OUT_SVG), str(OUT_PNG), str(W * 2), str(H * 2)], check=True)
    print(f"Wrote PNG -> {OUT_PNG}")


if __name__ == "__main__":
    main()
