"""IDE scraper: Cursor, VS Code, Xcode."""

from __future__ import annotations

import os
import re
from pathlib import Path

from core.env.scrapers.base import BaseScraper, ScrapeContext, ScrapeResult, clean_ocr_lines, run_cmd
from core.env.scrapers.registry import register_scraper


_IDE_NOISE = (
    re.compile(r"^\d{1,4}$"),  # bare line numbers from editor gutter
    re.compile(r"^(?:Ln \d+, Col \d+|UTF-8|Spaces: \d+|LF|CRLF)$", re.IGNORECASE),
)
_SEARCH_ROOTS = (
    Path.home() / "Projects",
    Path.home() / "Code",
    Path.home() / "Developer",
    Path.home() / "Documents",
)


@register_scraper
class IDEScraper(BaseScraper):
    name = "ide"
    priority = 50
    bundle_ids = (
        "com.todesktop.230313mzl4w4u92",  # Cursor
        "com.microsoft.VSCode",
        "com.apple.dt.Xcode",
        "com.jetbrains.pycharm",
    )
    app_names = ("Cursor", "Code", "Visual Studio Code", "Xcode", "PyCharm")

    def scrape(self, ctx: ScrapeContext) -> ScrapeResult:
        win = ctx.window
        title = win.title.strip()
        structured: dict[str, object] = {"ide": win.app_name}
        sources = ["window_title"]

        # Parse common "file.py — workspace" or "● file.py — workspace — Cursor" patterns
        parts = [p.strip() for p in re.split(r"\s+[—–-]\s+", title) if p.strip()]
        if parts:
            first = parts[0]
            if first.startswith("● ") or first.startswith("• "):
                structured["unsaved"] = True
                first = first[2:].strip()
            if len(parts) >= 2:
                structured["active_file"] = first
                structured["workspace"] = parts[1]
            else:
                structured["workspace"] = first

        # Opportunistically resolve workspace git branch & dirty count cheaply
        workspace = str(structured.get("workspace") or "")
        repo_path = self._find_workspace_dir(workspace)
        if repo_path is not None:
            structured["workspace_path"] = str(repo_path)
            branch = run_cmd(["git", "-C", str(repo_path), "rev-parse", "--abbrev-ref", "HEAD"], timeout_s=0.25)
            if branch:
                structured["git_branch"] = branch
                sources.append("git")
            status = run_cmd(["git", "-C", str(repo_path), "status", "--porcelain"], timeout_s=0.25)
            if status is not None:
                changed = [ln for ln in status.splitlines() if ln.strip()]
                structured["git_dirty_files"] = len(changed)

        raw_text, text_src = ctx.best_raw_text
        if text_src != "metadata_only":
            sources.append(text_src)

        cleaned = clean_ocr_lines(
            raw_text,
            drop_patterns=_IDE_NOISE,
            max_chars=ctx.budget.max_text_chars,
        )

        key_part = str(structured.get("workspace") or title or "IDE")
        if structured.get("active_file"):
            key_part = f"{key_part}/{structured['active_file']}"
        context_key = f"{win.app_name}::{key_part[:80]}"

        return ScrapeResult(
            scraper_name=self.name,
            context_key=context_key,
            extraction_method="+".join(sources),
            text=cleaned,
            structured=structured,
        )

    @staticmethod
    def _find_workspace_dir(workspace_name: str) -> Path | None:
        if not workspace_name or " " in workspace_name or "/" in workspace_name:
            return None
        for root in _SEARCH_ROOTS:
            candidate = root / workspace_name
            if candidate.is_dir() and (candidate / ".git").exists():
                return candidate
        # Fallback: current working directory if its basename matches
        cwd = Path(os.getcwd())
        if cwd.name == workspace_name and (cwd / ".git").exists():
            return cwd
        return None
