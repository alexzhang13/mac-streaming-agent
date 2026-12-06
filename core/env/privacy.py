"""Privacy denylist and local PII/secret redaction applied before storage or LLM ingestion."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


DEFAULT_DENY_BUNDLE_IDS: frozenset[str] = frozenset(
    {
        "com.apple.Passwords",
        "com.apple.keychainaccess",
        "com.apple.loginwindow",
        "com.apple.SecurityAgent",
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "com.bitwarden.desktop",
        "com.lastpass.LastPass",
        "org.keepassxc.keepassxc",
        "com.dashlane.Dashlane",
    }
)

DEFAULT_DENY_TITLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bprivate browsing\b", re.IGNORECASE),
    re.compile(r"\bincognito\b", re.IGNORECASE),
    re.compile(r"\binprivate\b", re.IGNORECASE),
    re.compile(r"\b1password\b", re.IGNORECASE),
    re.compile(r"\bkeychain\b", re.IGNORECASE),
    re.compile(r"\bpasswords?\b.*\bsettings?\b", re.IGNORECASE),
    re.compile(r"\block screen\b", re.IGNORECASE),
)

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    ("OPENAI_OR_API_KEY", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("GITHUB_TOKEN", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("SLACK_TOKEN", re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d[ -]*?){13,16}\b")),
)


@dataclass
class PrivacyPolicy:
    deny_bundle_ids: set[str] = field(default_factory=lambda: set(DEFAULT_DENY_BUNDLE_IDS))
    deny_title_patterns: tuple[re.Pattern[str], ...] = DEFAULT_DENY_TITLE_PATTERNS
    redact_secrets: bool = True
    # Apps whose content is skipped unless user explicitly opts in (metadata-only if in metadata_only_bundles)
    metadata_only_bundle_ids: set[str] = field(default_factory=set)

    def check_window(self, bundle_id: str, app_name: str, title: str) -> tuple[bool, str | None]:
        """Return (allowed_for_content_capture, deny_reason)."""
        b = (bundle_id or "").strip()
        if b in self.deny_bundle_ids:
            return False, f"denied_bundle:{b}"
        if b in self.metadata_only_bundle_ids:
            return False, f"metadata_only_bundle:{b}"
        for pat in self.deny_title_patterns:
            if pat.search(title or "") or pat.search(app_name or ""):
                return False, f"denied_title:{pat.pattern}"
        return True, None

    def redact_text(self, text: str) -> tuple[str, int]:
        """Scrub common API keys, tokens, and PII locally. Returns (redacted_text, count)."""
        if not self.redact_secrets or not text:
            return text, 0
        total = 0
        out = text
        for label, pat in SECRET_PATTERNS:
            def _repl(match: re.Match[str], _label: str = label) -> str:
                nonlocal total
                # Avoid false positives on long non-card numeric strings like timestamps/IDs
                if _label == "CREDIT_CARD":
                    digits = re.sub(r"\D", "", match.group(0))
                    if len(digits) < 13 or len(digits) > 16 or not _luhn_ok(digits):
                        return match.group(0)
                total += 1
                return f"[REDACTED:{_label}]"

            out = pat.sub(_repl, out)
        return out, total


def _luhn_ok(digits: str) -> bool:
    s = 0
    alt = False
    for ch in reversed(digits):
        n = ord(ch) - 48
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        s += n
        alt = not alt
    return s % 10 == 0
