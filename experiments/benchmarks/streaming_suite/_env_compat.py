"""Replay-only stand-in for `core.env`, used when the real package is missing from the checkout.

`core/env/` (screen sensing) is not in git: the `.gitignore` rule `ENV/` matches it on the case-insensitive
macOS filesystem (see wiki/design/evaluation.md). The streaming-suite benchmarks never touch live screen
sensing: `ReplayScreen` stands in for `MacEnvironment`. They only need the `Observation` record, the
`[OBS ...]` stream formatter, and the `CaptureBudget` presets the policy maps strategies onto.

`install()` registers this module as `core.env` / `core.env.formatter` only if `import core.env` fails, so
a restored real package always wins. The formatter writes the header the agent parses
(`[OBS YYYY-MM-DDTHH:MM:SS] App — window`, see `TinyJarvisAgent._seen`) followed by the body text. It is
not byte-identical to the original formatter, so absolute scores are comparable across conditions run with
this shim, not with runs made on the original machine.
"""

from __future__ import annotations

import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path.home() / ".tinyjarvis" / "history.db"


@dataclass(frozen=True)
class CaptureBudget:
    poll_interval_s: float = 2.0
    save_images: bool = False
    image_max_width: int = 768
    profile: str = "balanced"

    @classmethod
    def preset(cls, name: str) -> "CaptureBudget":
        intervals = {"minimal": 30.0, "low": 10.0, "balanced": 2.0, "high": 1.0, "full": 0.5}
        return cls(poll_interval_s=intervals.get(name, 2.0), profile=name)


@dataclass
class Observation:
    ts: float
    app_name: str
    bundle_id: str
    window_id: int | None
    window_title: str
    scraper: str
    extraction_method: str
    context_key: str
    text: str
    structured: dict[str, Any] = field(default_factory=dict)
    idle_seconds: float = 0.0
    is_deduped: bool = False
    dedup_reason: str | None = None
    image_path: str | None = None


class MacEnvironment:  # pragma: no cover - live sensing is not available in this checkout
    def __init__(self, *a: Any, **k: Any) -> None:
        raise RuntimeError("core.env is missing from this checkout; only benchmark replay (ReplayScreen) works.")


def format_for_stream(obs: Observation, max_body_chars: int = 1000, screenshot_display: str | None = None) -> str:
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(obs.ts))
    head = f"[OBS {stamp}] {obs.app_name} — {obs.window_title}"
    if obs.idle_seconds >= 5:
        head += f" (idle {obs.idle_seconds:.0f}s)"
    body = (obs.text or "").strip()
    if len(body) > max_body_chars:
        body = body[:max_body_chars] + " …"
    lines = [head]
    if body:
        lines.append(body)
    if screenshot_display:
        lines.append(f"(screenshot: {screenshot_display})")
    return "\n".join(lines)


def install() -> bool:
    """Register the stand-in as `core.env` if the real package cannot be imported. Returns True if installed."""
    try:
        import core.env  # noqa: F401

        return False
    except ImportError:
        pass
    mod = sys.modules[__name__]
    pkg = types.ModuleType("core.env")
    for name in ("DEFAULT_DB_PATH", "CaptureBudget", "Observation", "MacEnvironment", "format_for_stream"):
        setattr(pkg, name, getattr(mod, name))
    pkg.__path__ = []  # mark as a package so `core.env.formatter` resolves
    fmt = types.ModuleType("core.env.formatter")
    fmt.format_for_stream = format_for_stream
    pkg.formatter = fmt
    sys.modules["core.env"] = pkg
    sys.modules["core.env.formatter"] = fmt
    import core

    core.env = pkg
    return True
