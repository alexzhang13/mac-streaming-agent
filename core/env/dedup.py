"""Two-stage perceptual + textual deduplication and delta extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass


_WS_RE = re.compile(r"\s+")

# Leading decoration that apps animate in the window title while the content stands still:
# progress spinners, activity dots, unread badges. Comparing raw titles made every frame look
# like a new window, which hard-blocked both dedup paths below and let the same screen be
# re-ingested as fresh evidence indefinitely.
#
# This is deliberately structural rather than a list of glyphs. A first version enumerated the
# circle spinners (U+25D0..) and still missed the Braille ones (U+2800.., the ones Claude Code
# actually uses), U+2733, and "[ ! ]" status markers, so dedup stayed broken for the very
# window it was written for. The rule instead is: a SHORT run of non-word characters FOLLOWED
# BY WHITESPACE is decoration. Requiring the trailing whitespace is what keeps real titles like
# "./scripts/run.sh" and "~/Projects/foo" intact, since their punctuation runs into the text.
_TITLE_NOISE_RE = re.compile(
    r"^(?:"
    r"[^\w\s]{1,4}\s+"      # spinner or bullet then a space: Braille, circles, "*", "-"
    r"|\([^)]{0,6}\)\s*"     # parenthesised counter: "(3) "
    r"|\[[^\]]{0,6}\]\s*"   # bracketed marker or counter: "[ ! ] ", "[12] "
    r"|[0-9]+[.)]\s+"        # leading ordinal: "1. "
    r")+",
    re.UNICODE,
)


def stable_title(title: str | None) -> str:
    """A window title with animated leading decoration removed, for identity comparisons."""
    if not title:
        return ""
    return _WS_RE.sub(" ", _TITLE_NOISE_RE.sub("", title).strip()).lower()


def normalize_line(line: str) -> str:
    return _WS_RE.sub(" ", line.strip()).lower()


def split_meaningful_lines(text: str) -> list[str]:
    lines = []
    seen = set()
    for raw in text.splitlines():
        cleaned = _WS_RE.sub(" ", raw.strip())
        if len(cleaned) < 2:
            continue
        norm = cleaned.lower()
        if norm not in seen:
            seen.add(norm)
            lines.append(cleaned)
    return lines


def line_jaccard_similarity(text_a: str, text_b: str) -> float:
    """Token/line-set Jaccard similarity robust to small OCR jitter."""
    if not text_a and not text_b:
        return 1.0
    if not text_a or not text_b:
        return 0.0
    lines_a = {normalize_line(l) for l in text_a.splitlines() if len(l.strip()) >= 2}
    lines_b = {normalize_line(l) for l in text_b.splitlines() if len(l.strip()) >= 2}
    if not lines_a and not lines_b:
        return 1.0
    if not lines_a or not lines_b:
        return 0.0
    inter = len(lines_a & lines_b)
    union = len(lines_a | lines_b)
    return inter / union if union else 1.0


def extract_delta_lines(prev_text: str, curr_text: str, max_lines: int = 40) -> str:
    """Return only newly appearing lines relative to prev_text."""
    if not prev_text:
        return curr_text
    prev_norm = {normalize_line(l) for l in prev_text.splitlines() if len(l.strip()) >= 2}
    added: list[str] = []
    for raw in curr_text.splitlines():
        cleaned = _WS_RE.sub(" ", raw.strip())
        if len(cleaned) < 2:
            continue
        if normalize_line(cleaned) not in prev_norm:
            added.append(cleaned)
            if len(added) >= max_lines:
                break
    return "\n".join(added)


@dataclass
class WindowState:
    last_dhash: str | None = None
    last_text: str = ""
    last_title: str = ""
    last_context_key: str = ""
    last_ts: float = 0.0


class ChangeDetector:
    """Tracks per-window dHash & text state to gate OCR and compress redundant observations."""

    def __init__(self, text_similarity_threshold: float = 0.90) -> None:
        self.text_similarity_threshold = text_similarity_threshold
        self._windows: dict[int, WindowState] = {}
        self.last_active_context_key: str | None = None

    def prev_dhash(self, window_id: int, *, title: str | None = None) -> str | None:
        st = self._windows.get(window_id)
        if st is None:
            return None
        # Never skip OCR via dHash when the window title changed (new tab, file, or Notion page).
        if title is not None and st.last_title != title:
            return None
        return st.last_dhash

    def evaluate(
        self,
        *,
        window_id: int,
        context_key: str,
        title: str,
        text: str,
        dhash: str | None,
        skipped_by_dhash: bool,
        ts: float,
    ) -> tuple[bool, str | None, str]:
        """Evaluate whether an observation is redundant and compute its text delta.

        Returns:
            (is_deduped, dedup_reason, delta_text)
        """
        st = self._windows.get(window_id)
        context_switched = self.last_active_context_key is not None and self.last_active_context_key != context_key
        self.last_active_context_key = context_key

        if st is None:
            self._windows[window_id] = WindowState(
                last_dhash=dhash,
                last_text=text,
                last_title=title,
                last_context_key=context_key,
                last_ts=ts,
            )
            return False, None, text

        if skipped_by_dhash:
            st.last_ts = ts
            if not context_switched and stable_title(title) == stable_title(st.last_title):
                return True, "dhash_unchanged", ""
            # App/window regained focus with unchanged pixels: emit lightweight focus switch
            st.last_title = title
            st.last_context_key = context_key
            return False, None, f"[Returned to unchanged window: {title}]"

        sim = line_jaccard_similarity(st.last_text, text)
        delta = extract_delta_lines(st.last_text, text)

        if dhash:
            st.last_dhash = dhash
        st.last_ts = ts

        if not context_switched and stable_title(title) == stable_title(st.last_title) and sim >= self.text_similarity_threshold:
            return True, f"text_similar:{sim:.2f}", ""

        st.last_text = text
        st.last_title = title
        st.last_context_key = context_key
        return False, None, delta if (not context_switched and delta) else text
