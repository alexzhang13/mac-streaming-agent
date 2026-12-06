"""Universal fallback scraper for any macOS application without a custom scraper."""

from __future__ import annotations

from core.env.scrapers.base import BaseScraper, ScrapeContext, ScrapeResult, clean_ocr_lines
from core.env.scrapers.registry import register_scraper


@register_scraper
class GenericFallbackScraper(BaseScraper):
    """Handles any app using window metadata + optional Accessibility tree + local Apple Vision OCR."""

    name = "generic_fallback"
    priority = 0

    def matches(self, window) -> bool:  # noqa: ANN001
        return True

    def scrape(self, ctx: ScrapeContext) -> ScrapeResult:
        win = ctx.window
        raw_text, text_src = ctx.best_raw_text
        sources = ["window_title"]
        if text_src != "metadata_only":
            sources.append(text_src)

        cleaned = clean_ocr_lines(raw_text, max_chars=ctx.budget.max_text_chars)
        structured = {
            "app": win.app_name,
            "bundle_id": win.bundle_id,
            "window_title": win.title,
        }
        if ctx.ax_data and ctx.ax_data.get("document_url"):
            structured["document_url"] = ctx.ax_data["document_url"]

        context_key = f"{win.app_name}::{(win.title or 'Window')[:80]}"
        return ScrapeResult(
            scraper_name=self.name,
            context_key=context_key,
            extraction_method="+".join(sources),
            text=cleaned,
            structured=structured,
        )
