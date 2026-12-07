"""Application scraper plugins and default registry."""

from tinyjarvis.env.scrapers.base import BaseScraper, ScrapeContext, ScrapeResult
from tinyjarvis.env.scrapers.registry import DEFAULT_REGISTRY, ScraperRegistry, register_scraper

from tinyjarvis.env.scrapers import browsers as _browsers  # noqa: F401
from tinyjarvis.env.scrapers import communication as _communication  # noqa: F401
from tinyjarvis.env.scrapers import finder as _finder  # noqa: F401
from tinyjarvis.env.scrapers import generic as _generic  # noqa: F401
from tinyjarvis.env.scrapers import ide as _ide  # noqa: F401
from tinyjarvis.env.scrapers import notes_knowledge as _notes_knowledge  # noqa: F401
from tinyjarvis.env.scrapers import terminal as _terminal  # noqa: F401

__all__ = [
    "BaseScraper",
    "DEFAULT_REGISTRY",
    "ScrapeContext",
    "ScrapeResult",
    "ScraperRegistry",
    "register_scraper",
]
