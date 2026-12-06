"""Browser scraper: Safari, Google Chrome, Arc, Brave, Firefox."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from core.env.scrapers.base import BaseScraper, ScrapeContext, ScrapeResult, clean_ocr_lines, run_applescript
from core.env.scrapers.registry import register_scraper


_URL_RE = re.compile(r"https?://[^\s<>\"'|]+", re.IGNORECASE)
_DOMAIN_RE = re.compile(r"\b(?:[a-z0-9-]+\.)+(?:com|org|edu|gov|io|ai|dev|net|co|app|github\.io)\b", re.IGNORECASE)
_CHROME_NOISE = (
    re.compile(r"^(?:file|edit|view|history|bookmarks|develop|window|help)$", re.IGNORECASE),
    re.compile(r"^[\W_]{1,4}$"),
)


@register_scraper
class BrowserScraper(BaseScraper):
    name = "browser"
    priority = 50
    bundle_ids = (
        "com.apple.Safari",
        "com.google.Chrome",
        "company.thebrowser.Browser",
        "com.brave.Browser",
        "org.mozilla.firefox",
    )
    app_names = ("Safari", "Google Chrome", "Arc", "Brave Browser", "Firefox")

    def scrape(self, ctx: ScrapeContext) -> ScrapeResult:
        win = ctx.window
        title = win.title.strip()
        structured: dict[str, object] = {"browser": win.app_name, "page_title": title}
        sources: list[str] = ["window_title"]

        url: str | None = None

        # 1. Optional AppleScript URL & tab metadata (only when user opted in)
        if ctx.budget.allow_applescript:
            as_meta = self._query_applescript(win.bundle_id)
            if as_meta:
                structured.update(as_meta)
                url = as_meta.get("url") or url
                if as_meta.get("page_title"):
                    title = str(as_meta["page_title"])
                sources.append("applescript")

        # 2. Check Accessibility document_url if available
        if not url and ctx.ax_data and ctx.ax_data.get("document_url"):
            url = str(ctx.ax_data["document_url"])
            sources.append("ax_url")

        # 3. Check if window title itself contains a URL (Safari sometimes puts URL in title)
        if not url:
            m = _URL_RE.search(title)
            if m:
                url = m.group(0)

        # 4. Extract visible text from AX or Vision OCR
        raw_text, text_src = ctx.best_raw_text
        if text_src != "metadata_only":
            sources.append(text_src)

        if not url and raw_text:
            # Look near top of page (address bar area in first 6 lines) for URL or domain
            top_block = "\n".join(raw_text.splitlines()[:6])
            m = _URL_RE.search(top_block)
            if m:
                url = m.group(0)
            else:
                dm = _DOMAIN_RE.search(top_block)
                if dm:
                    structured["domain"] = dm.group(0).lower()

        if url:
            structured["url"] = url
            parsed = urlparse(url)
            if parsed.netloc:
                structured["domain"] = parsed.netloc.lower()

        cleaned = clean_ocr_lines(
            raw_text,
            drop_patterns=_CHROME_NOISE,
            max_chars=ctx.budget.max_text_chars,
        )

        # Normalize page title by stripping trailing " - Google Chrome" / " — Safari"
        clean_title = re.sub(r"\s+[-—|]\s+(?:Google Chrome|Safari|Arc|Brave|Mozilla Firefox)$", "", title)
        structured["page_title"] = clean_title
        ctx_target = str(structured.get("domain") or clean_title or "Browser")[:80]
        context_key = f"{win.app_name}::{ctx_target}"

        return ScrapeResult(
            scraper_name=self.name,
            context_key=context_key,
            extraction_method="+".join(sources),
            text=cleaned,
            structured=structured,
        )

    def _query_applescript(self, bundle_id: str) -> dict[str, object] | None:
        if bundle_id == "com.apple.Safari":
            out = run_applescript(
                'tell application "Safari" to if (count of windows) > 0 then '
                '(URL of current tab of front window) & "|||" & (name of current tab of front window) & "|||" & (count of tabs of front window)'
            )
        elif bundle_id == "com.google.Chrome":
            out = run_applescript(
                'tell application "Google Chrome" to if (count of windows) > 0 then '
                '(URL of active tab of front window) & "|||" & (title of active tab of front window) & "|||" & (count of tabs of front window)'
            )
        else:
            return None

        if not out or "|||" not in out:
            return None
        parts = out.split("|||")
        res: dict[str, object] = {}
        if len(parts) >= 1 and parts[0]:
            res["url"] = parts[0]
        if len(parts) >= 2 and parts[1]:
            res["page_title"] = parts[1]
        if len(parts) >= 3 and parts[2].isdigit():
            res["tab_count"] = int(parts[2])
        return res
