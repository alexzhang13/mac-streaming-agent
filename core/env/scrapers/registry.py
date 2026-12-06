"""Plugin registry for application scrapers."""

from __future__ import annotations

from typing import Type

from core.env.scrapers.base import BaseScraper
from core.env.schema import WindowInfo


class ScraperRegistry:
    """Resolves the highest-priority matching scraper for a macOS window."""

    def __init__(self) -> None:
        self._scrapers: list[BaseScraper] = []

    def register(self, scraper: BaseScraper) -> BaseScraper:
        # Replace existing scraper with same name so re-registration is idempotent
        self._scrapers = [s for s in self._scrapers if s.name != scraper.name]
        self._scrapers.append(scraper)
        self._scrapers.sort(key=lambda s: s.priority, reverse=True)
        return scraper

    def resolve(self, window: WindowInfo) -> BaseScraper:
        for scraper in self._scrapers:
            if scraper.matches(window):
                return scraper
        raise LookupError(f"No scraper (not even generic fallback) registered for {window.app_name}")

    def list_scrapers(self) -> list[dict[str, object]]:
        return [
            {
                "name": s.name,
                "priority": s.priority,
                "bundle_ids": list(s.bundle_ids),
                "app_names": list(s.app_names),
            }
            for s in self._scrapers
        ]


DEFAULT_REGISTRY = ScraperRegistry()


def register_scraper(cls: Type[BaseScraper]) -> Type[BaseScraper]:
    """Class decorator to register a BaseScraper subclass into DEFAULT_REGISTRY."""
    DEFAULT_REGISTRY.register(cls())
    return cls
