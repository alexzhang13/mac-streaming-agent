"""Format observations into compact text blocks for StreamingLLM and RAG indexing."""

from __future__ import annotations

import json
from typing import Iterable

from core.env.schema import Observation


def format_for_stream(
    obs: Observation,
    *,
    max_body_chars: int = 1200,
    screenshot_display: str | None = None,
) -> str:
    """Render an observation into a compact, token-efficient block for StreamingLLM."""
    header = f"[OBS {obs.iso_time}] {obs.app_name}"
    if obs.window_title:
        header += f" — {obs.window_title}"

    meta_parts: list[str] = []
    for k in ("capture_role", "url", "domain", "workspace", "active_file", "git_branch", "cwd", "command", "channel", "document_path"):
        val = obs.structured.get(k)
        if val:
            meta_parts.append(f"{k}={val}")
    if obs.idle_seconds >= 15.0:
        meta_parts.append(f"idle={int(obs.idle_seconds)}s")
    if obs.redacted_secrets:
        meta_parts.append(f"redacted={obs.redacted_secrets}")
    img_label = screenshot_display if screenshot_display is not None else obs.image_path
    if img_label:
        meta_parts.append(f"screenshot={img_label}")

    lines = [header]
    if meta_parts:
        lines.append("meta: " + " | ".join(meta_parts))

    body = obs.delta_text if obs.delta_text else obs.text
    if body:
        clipped = body[:max_body_chars]
        if len(body) > max_body_chars:
            clipped += f"\n... [+{len(body) - max_body_chars} chars in DB obs_id={obs.obs_id}]"
        tag = "delta:" if (obs.delta_text and obs.delta_text != obs.text) else "content:"
        lines.append(tag)
        lines.append(clipped)

    return "\n".join(lines)


def format_timeline(sessions: Iterable[dict]) -> str:
    """Render coalesced work sessions as a compact chronological summary."""
    rows = list(sessions)
    if not rows:
        return "(no recorded sessions)"
    out = []
    for s in rows:
        dur = float(s.get("duration_s", 0.0))
        if dur >= 60:
            dur_str = f"{dur / 60:.1f}m"
        else:
            dur_str = f"{dur:.0f}s"
        line = f"- {s['start_iso']} ({dur_str}) [{s['app_name']}] {s['window_title'] or s['context_key']}"
        if s.get("obs_count", 1) > 1:
            line += f" ({s['obs_count']} obs)"
        out.append(line)
    return "\n".join(out)


def to_jsonl_line(obs: Observation) -> str:
    return json.dumps(obs.to_dict(), ensure_ascii=False)
