"""Finder scraper: extracts current folder context and visible file listings."""

from __future__ import annotations

from tinyjarvis.env.scrapers.base import BaseScraper, ScrapeContext, ScrapeResult, clean_ocr_lines, run_applescript
from tinyjarvis.env.scrapers.registry import register_scraper


@register_scraper
class FinderScraper(BaseScraper):
    name = "finder"
    priority = 40
    bundle_ids = ("com.apple.finder",)
    app_names = ("Finder",)

    def scrape(self, ctx: ScrapeContext) -> ScrapeResult:
        win = ctx.window
        title = win.title.strip()
        structured: dict[str, object] = {"folder": title}
        sources = ["window_title"]

        if ctx.budget.allow_applescript:
            path = run_applescript(
                'tell application "Finder" to if (count of Finder windows) > 0 then POSIX path of (target of front Finder window as alias)'
            )
            if path:
                structured["cwd"] = path
                sources.append("applescript")

        raw_text, text_src = ctx.best_raw_text
        if text_src != "metadata_only":
            sources.append(text_src)

        cleaned = clean_ocr_lines(raw_text, max_chars=ctx.budget.max_text_chars)
        context_key = f"Finder::{(structured.get('cwd') or title or 'Desktop')[:80]}"

        return ScrapeResult(
            scraper_name=self.name,
            context_key=context_key,
            extraction_method="+".join(sources),
            text=cleaned,
            structured=structured,
        )
