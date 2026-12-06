# Adding a New Application Scraper

Any macOS app works out of the box via `GenericFallbackScraper` (`priority = 0`), which collects window metadata + Accessibility text (when trusted) + dHash-gated local Apple Vision OCR.

Write a custom scraper when you want **higher-signal structured fields** (URLs, git branch, open file path, channel name, stripped UI chrome) or **lower compute cost** (extracting metadata without needing OCR).

## Quick-Start Template

1. Create a new file `core/env/scrapers/<app_group>.py`:

```python
"""Custom scraper for <AppName>."""

from __future__ import annotations

import re
from core.env.scrapers.base import BaseScraper, ScrapeContext, ScrapeResult, clean_ocr_lines
from core.env.scrapers.registry import register_scraper


@register_scraper
class MyAppScraper(BaseScraper):
    name = "my_app"
    priority = 50  # Higher than GenericFallbackScraper (0)
    bundle_ids = ("com.example.MyApp",)  # Find via: osascript -e 'id of app "MyApp"'
    app_names = ("MyApp",)               # Fallback match if bundle_id is empty

    def scrape(self, ctx: ScrapeContext) -> ScrapeResult:
        win = ctx.window
        raw_text, text_src = ctx.best_raw_text  # Prefers rich AX text, falls back to Vision OCR

        # 1. Extract structured fields (title parsing, lsof/process info, or optional AppleScript)
        structured = {
            "app": win.app_name,
            "document": win.title.split(" - ")[0].strip(),
        }

        # 2. Strip repetitive UI chrome from OCR/AX text
        cleaned = clean_ocr_lines(
            raw_text,
            drop_patterns=(re.compile(r"^(?:File|Edit|View)$"),),
            max_chars=ctx.budget.max_text_chars,
        )

        # 3. Return a stable context_key for session coalescing
        return ScrapeResult(
            scraper_name=self.name,
            context_key=f"{win.app_name}::{structured['document'][:80]}",
            extraction_method="+".join(["window_title", text_src]),
            text=cleaned,
            structured=structured,
        )
```

2. Import the module inside `core/env/scrapers/__init__.py` so `@register_scraper` runs on import.
3. Add a unit test in `tests/test_env.py` verifying title parsing, structured fields, and fallback behavior when `ocr_data=None` or `ax_data=None`.

## Rules for Good Scrapers

- **Never block the poll loop.** Any external subprocess (`lsof`, `git`, `osascript`) must use `run_cmd(..., timeout_s=0.4)` and degrade gracefully if it fails.
- **Never trigger surprise TCC popups.** Gate any `osascript` / Apple Events call behind `if ctx.budget.allow_applescript:`.
- **Keep `context_key` stable.** Avoid putting timestamps, unread badge numbers, or cursor line numbers into `context_key`, because `ObservationStore` coalesces contiguous work sessions by `context_key`.
- **Do not write raw secrets.** `MacEnvironment` runs `PrivacyPolicy.redact_text()` on all scraper outputs automatically before saving to SQLite or formatting for StreamingLLM.
