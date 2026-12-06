"""MacJarvis environment sensing, application scrapers, and local RAG history store."""

from core.env.dedup import ChangeDetector
from core.env.environment import DEFAULT_DB_PATH, MacEnvironment
from core.env.formatter import format_for_stream, format_timeline
from core.env.observer import MacObserverClient, MacObserverError
from core.env.privacy import PrivacyPolicy
from core.env.schema import CaptureBudget, Observation, Permissions, TimingStats, WindowBounds, WindowInfo
from core.env.scrapers import BaseScraper, DEFAULT_REGISTRY, ScrapeContext, ScrapeResult, ScraperRegistry, register_scraper
from core.env.store import ObservationStore

__all__ = [
    "BaseScraper",
    "CaptureBudget",
    "ChangeDetector",
    "DEFAULT_DB_PATH",
    "DEFAULT_REGISTRY",
    "MacEnvironment",
    "MacObserverClient",
    "MacObserverError",
    "Observation",
    "ObservationStore",
    "Permissions",
    "PrivacyPolicy",
    "ScrapeContext",
    "ScrapeResult",
    "ScraperRegistry",
    "TimingStats",
    "WindowBounds",
    "WindowInfo",
    "format_for_stream",
    "format_timeline",
    "register_scraper",
]
