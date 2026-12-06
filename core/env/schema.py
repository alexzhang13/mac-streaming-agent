"""Core data models for the MacJarvis environment and activity sensing layer."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal


OCRLevel = Literal["fast", "accurate", "off"]


# Spinner and progress glyphs that terminals and editors animate in their title bar. Stripped
# from the FRONT of a title only, so a real title keeping one of these characters is untouched.
# Measured 2026-12-03: a Claude Code session in iTerm2 cycled through the braille frames
# U+2800-U+28FF, which made one window register as eleven different contexts and fragmented the
# agent's view of what the user was doing.
_SPINNER_PREFIX = re.compile(
    r"^[\s\u2800-\u28FF\u25CB-\u25D3\u2731-\u273E\u2739\u25A0-\u25BF\u2022\u00B7\u2026]+"
)


def normalize_window_title(title: str) -> str:
    """A window title with its animating prefix removed, so one window is one context."""
    return _SPINNER_PREFIX.sub("", title or "").strip()


@dataclass(frozen=True)
class WindowBounds:
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class WindowInfo:
    window_id: int
    pid: int
    app_name: str
    bundle_id: str
    title: str
    bounds: WindowBounds
    is_frontmost: bool
    z_index: int
    on_screen: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WindowInfo":
        b = data.get("bounds") or {}
        return cls(
            window_id=int(data["window_id"]),
            pid=int(data["pid"]),
            app_name=str(data.get("app_name") or "Unknown"),
            bundle_id=str(data.get("bundle_id") or ""),
            title=normalize_window_title(str(data.get("title") or "")),
            bounds=WindowBounds(
                x=float(b.get("x", 0)),
                y=float(b.get("y", 0)),
                width=float(b.get("width", 0)),
                height=float(b.get("height", 0)),
            ),
            is_frontmost=bool(data.get("is_frontmost", False)),
            z_index=int(data.get("z_index", 0)),
            on_screen=bool(data.get("on_screen", True)),
        )


@dataclass(frozen=True)
class Permissions:
    screen_recording: bool
    accessibility: bool
    frontmost_app: str | None = None
    frontmost_bundle_id: str | None = None


@dataclass(frozen=True)
class CaptureBudget:
    """Knobs exposed to the Adaptive Compute Controller."""

    profile: str = "balanced"
    poll_interval_s: float = 1.0
    ocr_level: OCRLevel = "fast"
    ocr_max_width: int = 0  # 0 = native Retina; empirically required for Vision .fast recall (90-96% vs 14-56% at 1280px)
    dhash_threshold: int = 4
    enable_ax: bool = True
    enable_ocr: bool = True
    allow_applescript: bool = False
    max_text_chars: int = 2500
    text_dedup_threshold: float = 0.90
    save_images: bool = False  # Explicit opt-in: store compact screenshots for vision-capable models
    image_max_width: int = 768  # Downscale width for stored JPEG (~30-60 KB, ~240 VLM tokens) without shrinking Retina OCR
    image_jpeg_quality: float = 0.75

    @classmethod
    def preset(cls, name: str) -> "CaptureBudget":
        presets = {
            # --full-blast: the user asked for a turn on every screen change, so dedup is set to
            # fire only on a screen that is all but identical. `balanced`'s 0.90 text similarity
            # and dhash distance 4 treat a screen where one line moved as unchanged, which in
            # full blast reads as the agent going quiet for no reason (user, 2026-12-02).
            "blast": cls(
                profile="blast",
                poll_interval_s=0.5,
                ocr_level="fast",
                ocr_max_width=0,
                dhash_threshold=1,
                enable_ax=True,
                enable_ocr=True,
                max_text_chars=2500,
                text_dedup_threshold=0.99,
            ),
            "rich": cls(
                profile="rich",
                poll_interval_s=1.0,
                ocr_level="accurate",
                ocr_max_width=1280,
                dhash_threshold=3,
                enable_ax=True,
                enable_ocr=True,
                max_text_chars=4000,
                text_dedup_threshold=0.92,
            ),
            "balanced": cls(
                profile="balanced",
                poll_interval_s=1.0,
                ocr_level="fast",
                ocr_max_width=0,
                dhash_threshold=4,
                enable_ax=True,
                enable_ocr=True,
                max_text_chars=2500,
                text_dedup_threshold=0.90,
            ),
            "low_power": cls(
                profile="low_power",
                poll_interval_s=6.0,
                ocr_level="fast",
                ocr_max_width=0,
                dhash_threshold=6,
                enable_ax=True,
                enable_ocr=True,
                max_text_chars=1200,
                text_dedup_threshold=0.85,
            ),
            "minimal": cls(
                profile="minimal",
                poll_interval_s=10.0,
                ocr_level="off",
                ocr_max_width=0,
                dhash_threshold=8,
                enable_ax=True,
                enable_ocr=False,
                max_text_chars=600,
                text_dedup_threshold=0.80,
            ),
        }
        if name not in presets:
            raise ValueError(f"Unknown CaptureBudget preset {name!r}; choose from {sorted(presets)}")
        return presets[name]


@dataclass
class TimingStats:
    snapshot_ms: float = 0.0
    ax_ms: float = 0.0
    capture_ms: float = 0.0
    dhash_ms: float = 0.0
    ocr_ms: float = 0.0
    scrape_ms: float = 0.0
    total_ms: float = 0.0
    observer_rss_bytes: int = 0


@dataclass
class Observation:
    """One normalized, privacy-filtered text observation produced by the environment."""

    ts: float
    app_name: str
    bundle_id: str
    window_id: int
    window_title: str
    scraper: str
    extraction_method: str  # e.g. "ax+scraper", "vision_ocr:fast", "dhash_skip", "metadata_only", "redacted_app"
    context_key: str  # Stable key for session grouping, e.g. "Safari::Sandboxing on macOS"
    text: str = ""
    delta_text: str = ""
    structured: dict[str, Any] = field(default_factory=dict)
    dhash: str | None = None
    dhash_distance: int | None = None
    ocr_confidence: float | None = None
    image_path: str | None = None
    image_width: int = 0
    image_height: int = 0
    idle_seconds: float = 0.0
    # Input tempo from event COUNTS only, never which keys. What was actually typed is read off
    # the rendered screen by OCR, which cannot see a password field because macOS draws bullets
    # there instead of characters.
    # keys_per_min is NOT reliable: measured 2026-12-03, macOS freezes the .keyDown counter in a
    # long-lived process without Input Monitoring, while mouse and scroll counters keep moving.
    # Typing is inferred from `delta_text` and `idle_seconds` instead. Kept for the record only.
    keys_per_min: float = 0.0
    clicks_per_min: float = 0.0
    scrolls_per_min: float = 0.0
    is_deduped: bool = False
    dedup_reason: str | None = None
    redacted_secrets: int = 0
    timings: TimingStats = field(default_factory=TimingStats)
    obs_id: int | None = None
    session_id: int | None = None

    @property
    def input_tempo(self) -> str:
        """One phrase for what the hands are doing, from signals that actually move.

        Deliberately avoids `keys_per_min`: see the field's note. Typing is read as new
        characters appearing on screen while the user is active, which is both reliable and
        unable to see a password.
        """
        if self.idle_seconds >= 60:
            return f"away {int(self.idle_seconds // 60)}m"
        typed = len(self.delta_text)
        if self.idle_seconds < 3 and typed >= 20:
            return f"typing ({typed} new chars on screen)"
        if self.scrolls_per_min >= 30:
            return "reading, scrolling"
        if self.clicks_per_min >= 10:
            return "clicking around"
        if self.idle_seconds >= 15:
            return f"idle {int(self.idle_seconds)}s"
        if self.idle_seconds < 3:
            return "active at the keyboard"
        return "watching the screen"

    @property
    def iso_time(self) -> str:
        return datetime.fromtimestamp(self.ts, tz=timezone.utc).astimezone().isoformat(timespec="seconds")

    @property
    def char_count(self) -> int:
        return len(self.text)

    @property
    def est_tokens(self) -> int:
        # Rough English/code heuristic (~4 chars/token) for budget accounting without loading a tokenizer.
        payload = self.delta_text if self.delta_text else self.text
        return max(1, (len(payload) + len(self.window_title) + 40) // 4)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["iso_time"] = self.iso_time
        d["char_count"] = self.char_count
        d["est_tokens"] = self.est_tokens
        return d
