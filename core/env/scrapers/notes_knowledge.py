"""Notes, docs, and PDF reader scraper: Notion, Apple Notes, Obsidian, Preview."""

from __future__ import annotations

import re

from core.env.scrapers.base import BaseScraper, ScrapeContext, ScrapeResult, clean_ocr_lines, run_cmd
from core.env.scrapers.registry import register_scraper


@register_scraper
class NotesKnowledgeScraper(BaseScraper):
    name = "notes_knowledge"
    priority = 45
    bundle_ids = (
        "notion.id",
        "com.apple.Notes",
        "md.obsidian",
        "com.apple.Preview",
        "com.apple.TextEdit",
    )
    app_names = ("Notion", "Notes", "Obsidian", "Preview", "TextEdit")

    def scrape(self, ctx: ScrapeContext) -> ScrapeResult:
        win = ctx.window
        title = win.title.strip()
        structured: dict[str, object] = {"app": win.app_name, "document_title": title}
        sources = ["window_title"]

        # For Preview/TextEdit, find open PDF/document file path via lsof (zero TCC prompts)
        if win.bundle_id in ("com.apple.Preview", "com.apple.TextEdit") and win.pid > 0:
            doc_path = self._find_open_document(win.pid, title)
            if doc_path:
                structured["document_path"] = doc_path
                sources.append("lsof_doc")

        # For Preview titles like "TinyML_Project.pdf (Page 2 of 6)", parse page numbers
        page_match = re.search(r"\(Page\s+(\d+)\s+of\s+(\d+)\)", title, re.IGNORECASE)
        if page_match:
            structured["page_num"] = int(page_match.group(1))
            structured["page_total"] = int(page_match.group(2))

        raw_text, text_src = ctx.best_raw_text
        if text_src != "metadata_only":
            sources.append(text_src)

        cleaned = clean_ocr_lines(raw_text, max_chars=ctx.budget.max_text_chars)
        clean_title = re.sub(r"\s*\(Page\s+\d+\s+of\s+\d+\)$", "", title).strip()
        context_key = f"{win.app_name}::{(clean_title or 'Document')[:80]}"

        return ScrapeResult(
            scraper_name=self.name,
            context_key=context_key,
            extraction_method="+".join(sources),
            text=cleaned,
            structured=structured,
        )

    @staticmethod
    def _find_open_document(pid: int, window_title: str) -> str | None:
        out = run_cmd(["lsof", "-p", str(pid), "-Fn"], timeout_s=0.35)
        if not out:
            return None
        exts = (".pdf", ".md", ".txt", ".png", ".jpg", ".docx", ".rtf")
        candidates: list[str] = []
        for ln in out.splitlines():
            if not ln.startswith("n/"):
                continue
            path = ln[1:]
            if path.lower().endswith(exts) and "/Library/Caches" not in path:
                candidates.append(path)
        for c in candidates:
            base = c.rsplit("/", 1)[-1]
            if base and base in window_title:
                return c
        return candidates[0] if candidates else None
