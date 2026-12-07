"""Communication scraper: Slack, Messages, Outlook, Apple Mail."""

from __future__ import annotations

import re

from tinyjarvis.env.scrapers.base import BaseScraper, ScrapeContext, ScrapeResult, clean_ocr_lines
from tinyjarvis.env.scrapers.registry import register_scraper


_SLACK_TITLE_RE = re.compile(
    r"^(?:[*!]\s+)?(?P<channel>.+?)\s+\((?P<kind>Channel|DM|Group DM|Thread)\)\s+-\s+(?P<workspace>.+?)(?:\s+-\s+(?P<unread>\d+)\s+new\s+items?)?\s+-\s+Slack$"
)


@register_scraper
class CommunicationScraper(BaseScraper):
    name = "communication"
    priority = 40
    bundle_ids = (
        "com.tinyspeck.slackmacgap",
        "com.apple.MobileSMS",
        "com.microsoft.Outlook",
        "com.apple.mail",
    )
    app_names = ("Slack", "Messages", "Microsoft Outlook", "Mail")

    def scrape(self, ctx: ScrapeContext) -> ScrapeResult:
        win = ctx.window
        title = win.title.strip()
        structured: dict[str, object] = {"app": win.app_name, "subject": title}
        sources = ["window_title"]

        if win.bundle_id == "com.tinyspeck.slackmacgap" or win.app_name == "Slack":
            m = _SLACK_TITLE_RE.match(title)
            if m:
                structured["channel"] = m.group("channel").strip()
                structured["channel_kind"] = m.group("kind")
                structured["workspace"] = m.group("workspace").strip()
                if m.group("unread"):
                    structured["unread_count"] = int(m.group("unread"))

        raw_text, text_src = ctx.best_raw_text
        if text_src != "metadata_only":
            sources.append(text_src)

        cleaned = clean_ocr_lines(raw_text, max_chars=ctx.budget.max_text_chars)
        channel_or_subj = str(structured.get("channel") or title or win.app_name)[:80]
        context_key = f"{win.app_name}::{channel_or_subj}"

        return ScrapeResult(
            scraper_name=self.name,
            context_key=context_key,
            extraction_method="+".join(sources),
            text=cleaned,
            structured=structured,
        )
