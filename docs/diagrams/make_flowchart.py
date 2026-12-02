"""Generate the TinyJarvis Environment Pipeline Flowchart SVG (clean layout, zero text overlap).

Run with:
    uv run python docs/diagrams/make_flowchart.py
"""

from __future__ import annotations

from html import escape
from pathlib import Path


def _wrap_text(lines: list[str], x: float, y_start: float, line_h: float, *, fill: str, size: float, weight: str = "400", anchor: str = "start") -> str:
    parts = []
    for i, line in enumerate(lines):
        y = y_start + i * line_h
        parts.append(
            f"<text x='{x:.1f}' y='{y:.1f}' fill='{fill}' font-size='{size}' "
            f"font-weight='{weight}' font-family='SF Pro Display, -apple-system, ui-sans-serif, sans-serif' "
            f"text-anchor='{anchor}'>{escape(line)}</text>"
        )
    return "\n".join(parts)


def _card(
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    bullets: list[str],
    *,
    border: str,
    header_bg: str,
    badge: str | None = None,
    badge_bg: str = "#eef2ff",
    badge_fg: str = "#3730a3",
) -> str:
    cx = x + 14
    out = [
        f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='10' fill='#ffffff' stroke='{border}' stroke-width='1.5' filter='url(#shadow)'/>",
        f"<path d='M {x+10} {y} H {x+w-10} Q {x+w} {y} {x+w} {y+10} V {y+34} H {x} V {y+10} Q {x} {y} {x+10} {y} Z' fill='{header_bg}'/>",
        f"<line x1='{x}' y1='{y+34}' x2='{x+w}' y2='{y+34}' stroke='{border}' stroke-width='1' opacity='0.5'/>",
        f"<text x='{cx}' y='{y+22}' fill='#0f172a' font-size='13.5' font-weight='700' font-family='SF Pro Display, -apple-system, ui-sans-serif, sans-serif'>{escape(title)}</text>",
    ]
    if badge:
        bw = max(54, len(badge) * 6.5 + 14)
        bx = x + w - bw - 10
        out.append(f"<rect x='{bx:.1f}' y='{y+8}' width='{bw:.1f}' height='18' rx='9' fill='{badge_bg}'/>")
        out.append(
            f"<text x='{bx + bw/2:.1f}' y='{y+20.5}' fill='{badge_fg}' font-size='10' font-weight='600' "
            f"font-family='SF Mono, ui-monospace, monospace' text-anchor='middle'>{escape(badge)}</text>"
        )
    out.append(
        f"<text x='{cx}' y='{y+52}' fill='#475569' font-size='11' font-weight='600' "
        f"font-family='SF Pro Display, -apple-system, ui-sans-serif, sans-serif'>{escape(subtitle)}</text>"
    )
    out.append(_wrap_text(bullets, cx, y + 71, 16.5, fill="#334155", size=11.2))
    return "\n".join(out)


def _pill(cx: float, cy: float, text: str, *, bg: str = "#f8fafc", border: str = "#cbd5e1", fg: str = "#334155") -> str:
    pw = len(text) * 6.4 + 18
    ph = 20
    return (
        f"<rect x='{cx - pw/2:.1f}' y='{cy - ph/2:.1f}' width='{pw:.1f}' height='{ph}' rx='10' "
        f"fill='{bg}' stroke='{border}' stroke-width='1'/>\n"
        f"<text x='{cx:.1f}' y='{cy + 3.5:.1f}' fill='{fg}' font-size='10.5' font-weight='600' "
        f"font-family='SF Pro Display, -apple-system, ui-sans-serif, sans-serif' text-anchor='middle'>{escape(text)}</text>"
    )


def build_svg() -> str:
    W, H = 1360, 820
    parts: list[str] = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}'>",
        """<defs>
  <filter id='shadow' x='-4%' y='-4%' width='108%' height='114%'>
    <feDropShadow dx='0' dy='2' stdDeviation='3' flood-color='#0f172a' flood-opacity='0.07'/>
  </filter>
  <marker id='arrow' viewBox='0 0 10 10' refX='8.5' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'>
    <path d='M 0 1.5 L 9 5 L 0 8.5 z' fill='#475569'/>
  </marker>
  <marker id='arrow-ctrl' viewBox='0 0 10 10' refX='8.5' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'>
    <path d='M 0 1.5 L 9 5 L 0 8.5 z' fill='#d97706'/>
  </marker>
  <marker id='arrow-db' viewBox='0 0 10 10' refX='8.5' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'>
    <path d='M 0 1.5 L 9 5 L 0 8.5 z' fill='#059669'/>
  </marker>
  <marker id='arrow-llm' viewBox='0 0 10 10' refX='8.5' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'>
    <path d='M 0 1.5 L 9 5 L 0 8.5 z' fill='#4f46e5'/>
  </marker>
</defs>""",
        f"<rect width='{W}' height='{H}' fill='#f8fafc'/>",
        # Title header
        "<text x='72' y='38' fill='#0f172a' font-size='21' font-weight='700' font-family='SF Pro Display, -apple-system, ui-sans-serif, sans-serif'>TinyJarvis Environment Pipeline — Local Screen Sensing to StreamingLLM &amp; RAG/RLM</text>",
        "<text x='72' y='59' fill='#64748b' font-size='12.5' font-family='SF Pro Display, -apple-system, ui-sans-serif, sans-serif'>100% local on Apple Silicon  •  Graceful TCC degradation  •  Perceptual dHash gating  •  Bounded memory &amp; token rate</text>",
    ]

    # Swimlane backgrounds (x=72..1332, leaving x=0..64 unobstructed for adaptive feedback rail)
    lanes = [
        (72, 76, 1260, 198, "#eff6ff", "#bfdbfe", 88, "STAGE 1  —  NATIVE MACOS SENSING  (Swift MacObserver --daemon, ~4 MB idle / ~125–230 MB Vision OCR)", "#1d4ed8"),
        (72, 326, 1260, 198, "#f5f3ff", "#ddd6fe", 412, "STAGE 2  —  SCRAPING, PRIVACY & COMPRESSION  (Python core/env/ pipeline)", "#6d28d9"),
        (72, 580, 1260, 210, "#ecfdf5", "#a7f3d0", 88, "STAGE 3  —  DURABLE HISTORY H, STREAMING AGENT & ADAPTIVE FEEDBACK", "#047857"),
    ]
    for lx, ly, lw, lh, fill, stroke, label_x, label, lcolor in lanes:
        parts.append(f"<rect x='{lx}' y='{ly}' width='{lw}' height='{lh}' rx='14' fill='{fill}' stroke='{stroke}' stroke-width='1.2'/>")
        parts.append(
            f"<text x='{label_x}' y='{ly+23}' fill='{lcolor}' font-size='11.5' font-weight='700' letter-spacing='0.4' "
            f"font-family='SF Pro Display, -apple-system, ui-sans-serif, sans-serif'>{escape(label)}</text>"
        )

    # Row 1 cards (y=112..256, height=144)
    y1, h1 = 112, 144
    parts.append(_card(
        92, y1, 255, h1,
        "1. Window & Idle Poll",
        "Zero-popup metadata",
        [
            "• NSWorkspace frontmost app",
            "• CGWindowList z-order & titles",
            "• CGEventSource idle seconds",
            "• Self RSS (task_vm_info)",
        ],
        border="#93c5fd", header_bg="#dbeafe", badge="~0.8 ms", badge_bg="#eff6ff", badge_fg="#1d4ed8",
    ))
    parts.append(_card(
        397, y1, 255, h1,
        "2. Privacy Gate",
        "Blocks capture before pixels",
        [
            "• Bundle denylist (1Password,",
            "  Keychain, Passwords, etc.)",
            "• Private / Incognito titles",
            "• User metadata-only apps",
        ],
        border="#fca5a5", header_bg="#fee2e2", badge="0 pixels", badge_bg="#fef2f2", badge_fg="#b91c1c",
    ))
    parts.append(_card(
        702, y1, 275, h1,
        "3. Perceptual dHash Gate",
        "ScreenCaptureKit + 9x8 gray hash",
        [
            "• Capture target window only",
            "• Downscale to budget max_width",
            "• 64-bit dHash (~2–3 ms)",
            "• Skip OCR if Hamming <= θ",
        ],
        border="#93c5fd", header_bg="#dbeafe", badge="0 ms OCR", badge_bg="#eff6ff", badge_fg="#1d4ed8",
    ))
    parts.append(_card(
        1027, y1, 285, h1,
        "4. Local OCR & AX Tree",
        "Apple Vision Neural Engine",
        [
            "• AX tree BFS if AX trusted",
            "• VNRecognizeTextRequest local",
            "• Mode: fast (~65ms) or accurate",
            "• Reading-order row grouping",
        ],
        border="#93c5fd", header_bg="#dbeafe", badge="Local ANE", badge_bg="#eff6ff", badge_fg="#1d4ed8",
    ))

    # Row 1 horizontal arrows
    for ax1, ax2 in ((347, 395), (652, 700), (977, 1025)):
        ym = y1 + h1 / 2
        parts.append(f"<line x1='{ax1}' y1='{ym}' x2='{ax2}' y2='{ym}' stroke='#475569' stroke-width='2' marker-end='url(#arrow)'/>")

    # Corridor 1->2 (y=274..326): clean orthogonal bus from Card 4 (x=1170) to Card 5 (x=225)
    parts.append(
        "<path d='M 1170 256 V 300 H 225 V 360' fill='none' stroke='#475569' stroke-width='2' marker-end='url(#arrow)'/>"
    )
    # Also small bypass stub from dHash Gate (x=840) joining the bus when pixels are unchanged
    parts.append(
        "<path d='M 840 256 V 300' fill='none' stroke='#475569' stroke-width='1.8' stroke-dasharray='5,4'/>"
    )
    parts.append(_pill(695, 300, "Raw window metadata + AX/OCR text + 64-bit dHash  (dHash skip bypasses OCR)", bg="#ffffff", border="#94a3b8", fg="#334155"))

    # Row 2 cards (y=362..506, height=144)
    y2, h2 = 362, 144
    parts.append(_card(
        92, y2, 270, h2,
        "5. App Scraper Registry",
        "Plugin dispatch by bundle_id",
        [
            "• Tier 1: Browser, IDE (+git),",
            "  Terminal (ps/lsof), Notes/PDF,",
            "  Slack/Mail, Finder",
            "• Tier 2: Generic Fallback (any app)",
        ],
        border="#c4b5fd", header_bg="#ede9fe", badge="Extensible", badge_bg="#f5f3ff", badge_fg="#6d28d9",
    ))
    parts.append(_card(
        412, y2, 255, h2,
        "6. Secret & PII Redactor",
        "Local regex + Luhn scrub",
        [
            "• Scrubs API keys (sk-, ghp_,",
            "  AKIA, xoxb-), JWTs, PEMs",
            "• Scrubs SSNs & Luhn cards",
            "• Replaces -> [REDACTED:TYPE]",
        ],
        border="#fca5a5", header_bg="#fee2e2", badge="Pre-DB", badge_bg="#fef2f2", badge_fg="#b91c1c",
    ))
    parts.append(_card(
        717, y2, 275, h2,
        "7. Dedup & Delta Engine",
        "2-stage compression",
        [
            "• Window dHash skip check",
            "• Line-set Jaccard similarity",
            "• Emits only newly added lines",
            "• Cuts token rate ~80–95%",
        ],
        border="#c4b5fd", header_bg="#ede9fe", badge="Delta-only", badge_bg="#f5f3ff", badge_fg="#6d28d9",
    ))
    parts.append(_card(
        1042, y2, 270, h2,
        "8. Stream Formatter",
        "Token-budgeted text blocks",
        [
            "• Compact [OBS iso] header",
            "• Key-value structured meta",
            "• Delta/content body clipped",
            "• Pointer to full obs_id in DB",
        ],
        border="#c4b5fd", header_bg="#ede9fe", badge="~4 ch/tok", badge_bg="#f5f3ff", badge_fg="#6d28d9",
    ))

    # Row 2 horizontal arrows
    for ax1, ax2 in ((362, 410), (667, 715), (992, 1040)):
        ym = y2 + h2 / 2
        parts.append(f"<line x1='{ax1}' y1='{ym}' x2='{ax2}' y2='{ym}' stroke='#475569' stroke-width='2' marker-end='url(#arrow)'/>")

    # Row 3 cards (y=616..772, height=156)
    y3, h3 = 616, 156
    parts.append(_card(
        92, y3, 355, h3,
        "Adaptive Compute Controller",
        "Sets CaptureBudget from Mac load",
        [
            "• Profiles: rich / balanced / low_power / minimal",
            "• Knobs: poll_interval, ocr_level, ocr_max_width,",
            "  dhash_threshold, max_text_chars",
            "• Daemon reset reclaims ~185 MB Vision RAM -> 4 MB",
        ],
        border="#fcd34d", header_bg="#fef3c7", badge="Control", badge_bg="#fffbeb", badge_fg="#b45309",
    ))
    parts.append(_card(
        497, y3, 415, h3,
        "Local True History DB (H)  —  SQLite + FTS5",
        "Formatted RAG index & RLM Python REPL store",
        [
            "• observations + FTS5 BM25 full-text index (<1 ms)",
            "• sessions table coalesces contiguous work dwell time",
            "• observation_embeddings ready for local MLX vectors",
            "• rlm_tools(): search_history, get_timeline, get_recent",
        ],
        border="#6ee7b7", header_bg="#d1fae5", badge="SQLite WAL", badge_bg="#ecfdf5", badge_fg="#047857",
    ))
    parts.append(_card(
        962, y3, 350, h3,
        "StreamingLLM Agent Harness",
        "Fixed KV cache + menu bar UX",
        [
            "• Consumes compact text deltas in recent window",
            "• Evicts stale tokens; queries H via RLM sub-agent",
            "• Local-only: recommends searches, never browses",
            "• Menu bar icon + proactive help notifications",
        ],
        border="#a5b4fc", header_bg="#e0e7ff", badge="Infinite ctx", badge_bg="#eef2ff", badge_fg="#3730a3",
    ))

    # Corridor 2->3 clean straight vertical connections (y=506..616)
    # Dedup/Delta (x=810) -> SQLite DB (x=810, straight vertical!)
    parts.append("<line x1='810' y1='506' x2='810' y2='614' stroke='#059669' stroke-width='2.2' marker-end='url(#arrow-db)'/>")
    parts.append(_pill(810, 552, "Store obs + update session", bg="#ecfdf5", border="#6ee7b7", fg="#047857"))

    # Stream Formatter (x=1155) -> StreamingLLM Harness (x=1155, straight vertical!)
    parts.append("<line x1='1155' y1='506' x2='1155' y2='614' stroke='#4f46e5' stroke-width='2.2' marker-end='url(#arrow-llm)'/>")
    parts.append(_pill(1155, 552, "Formatted text delta", bg="#eef2ff", border="#a5b4fc", fg="#3730a3"))

    # Bidirectional RLM retrieval arrow between DB (x=912) and Harness (x=962)
    parts.append(
        "<line x1='914' y1='694' x2='960' y2='694' stroke='#059669' stroke-width='2' marker-start='url(#arrow-db)' marker-end='url(#arrow-db)'/>"
    )
    parts.append(
        "<text x='937' y='684' fill='#047857' font-size='9.5' font-weight='700' font-family='SF Pro Display, -apple-system, ui-sans-serif, sans-serif' text-anchor='middle'>RLM</text>"
    )
    parts.append(
        "<text x='937' y='710' fill='#047857' font-size='9.5' font-weight='700' font-family='SF Pro Display, -apple-system, ui-sans-serif, sans-serif' text-anchor='middle'>RAG</text>"
    )

    # Adaptive Compute feedback rail in dedicated left gutter (x=34) -> feeds Stage 1 & Stage 2!
    parts.append(
        "<path d='M 92 694 H 34 V 184 H 90' fill='none' stroke='#d97706' stroke-width='2.2' stroke-dasharray='6,4' marker-end='url(#arrow-ctrl)'/>"
    )
    parts.append(
        "<path d='M 34 434 H 90' fill='none' stroke='#d97706' stroke-width='2.2' stroke-dasharray='6,4' marker-end='url(#arrow-ctrl)'/>"
    )
    # Rotated label centered cleanly in left gutter (x=20, y=434) — zero overlap with anything!
    parts.append(
        "<text x='21' y='434' fill='#b45309' font-size='11' font-weight='700' "
        "font-family='SF Pro Display, -apple-system, ui-sans-serif, sans-serif' "
        "text-anchor='middle' transform='rotate(-90 21 434)'>CaptureBudget Knobs (poll rate, OCR level, width, reset)</text>"
    )

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    svg_path = out_dir / "env_pipeline_flowchart.svg"
    svg_path.write_text(build_svg(), encoding="utf-8")
    print(f"Wrote {svg_path}")


if __name__ == "__main__":
    main()
