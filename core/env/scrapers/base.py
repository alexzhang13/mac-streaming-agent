"""Base scraper interface and safe local extraction helpers."""

from __future__ import annotations

import re
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from core.env.schema import CaptureBudget, WindowInfo


@dataclass
class ScrapeContext:
    """Inputs provided to every scraper for a single focused window."""

    window: WindowInfo
    budget: CaptureBudget
    ax_data: dict[str, Any] | None = None
    ocr_data: dict[str, Any] | None = None

    @property
    def ax_text(self) -> str:
        if not self.ax_data or not self.ax_data.get("available"):
            return ""
        blocks = self.ax_data.get("text_blocks") or []
        return "\n".join(str(b) for b in blocks if b)

    @property
    def ocr_text(self) -> str:
        if not self.ocr_data or self.ocr_data.get("error"):
            return ""
        return str(self.ocr_data.get("text") or "")

    @property
    def best_raw_text(self) -> tuple[str, str]:
        """Return (text, source_tag) preferring structured AX text when rich, else Vision OCR."""
        ax = self.ax_text.strip()
        ocr = self.ocr_text.strip()
        if len(ax) >= 80:
            return ax, "ax"
        if ocr:
            level = (self.ocr_data or {}).get("recognition_level", "fast")
            return ocr, f"vision_ocr:{level}"
        if ax:
            return ax, "ax"
        return "", "metadata_only"


@dataclass
class ScrapeResult:
    """Structured output returned by a scraper."""

    scraper_name: str
    context_key: str
    extraction_method: str
    text: str
    structured: dict[str, Any] = field(default_factory=dict)


class BaseScraper(ABC):
    """Plugin interface for extracting clean, structured text from a macOS application.

    To add support for a new application:
      1. Subclass `BaseScraper`
      2. Set `name`, `bundle_ids` (and/or `app_names`), and `priority` (higher wins)
      3. Implement `scrape(ctx: ScrapeContext) -> ScrapeResult`
      4. Register with `@register_scraper` (and import the module in `scrapers/__init__.py`)
    """

    name: str = "base"
    bundle_ids: tuple[str, ...] = ()
    app_names: tuple[str, ...] = ()
    priority: int = 10  # Generic fallback uses priority 0

    def matches(self, window: WindowInfo) -> bool:
        if window.bundle_id and window.bundle_id in self.bundle_ids:
            return True
        if window.app_name and window.app_name.lower() in {a.lower() for a in self.app_names}:
            return True
        return False

    @abstractmethod
    def scrape(self, ctx: ScrapeContext) -> ScrapeResult:
        """Produce normalized structured metadata + cleaned text for this window."""


def run_cmd(cmd: list[str], timeout_s: float = 0.4) -> str | None:
    """Run a fast, non-blocking local command; return stdout or None on error/timeout."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (subprocess.TimeoutExpired, OSError):
        return None
    return None


def run_applescript(script: str, timeout_s: float = 0.5) -> str | None:
    """Run an AppleScript snippet only when explicitly enabled in CaptureBudget."""
    return run_cmd(["osascript", "-e", script], timeout_s=timeout_s)


def clean_ocr_lines(
    text: str,
    *,
    drop_patterns: tuple[re.Pattern[str], ...] = (),
    min_chars: int = 2,
    max_chars: int = 2500,
) -> str:
    """Remove repeated UI chrome/noise lines and bound output length."""
    if not text:
        return ""
    out: list[str] = []
    seen: set[str] = set()
    total = 0
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if len(line) < min_chars:
            continue
        if any(p.search(line) for p in drop_patterns):
            continue
        key = line.lower()
        if key in seen:
            continue
        seen.add(key)
        if total + len(line) + 1 > max_chars:
            break
        out.append(line)
        total += len(line) + 1
    return "\n".join(out)
