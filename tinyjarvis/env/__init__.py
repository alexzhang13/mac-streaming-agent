"""MacJarvis environment sensing, application scrapers, and local RAG history store."""

from tinyjarvis.env.dedup import ChangeDetector
from tinyjarvis.env.environment import DEFAULT_DB_PATH, MacEnvironment
from tinyjarvis.env.formatter import format_for_stream, format_timeline
from tinyjarvis.env.observer import MacObserverClient, MacObserverError
from tinyjarvis.env.privacy import PrivacyPolicy
from tinyjarvis.env.schema import CaptureBudget, Observation, Permissions, TimingStats, WindowBounds, WindowInfo
from tinyjarvis.env.scrapers import BaseScraper, DEFAULT_REGISTRY, ScrapeContext, ScrapeResult, ScraperRegistry, register_scraper
from tinyjarvis.env.store import ObservationStore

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
