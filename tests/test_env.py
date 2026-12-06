"""Tests for the TinyJarvis environment sensing layer, scrapers, privacy, dedup, and SQLite FTS5 store."""

from __future__ import annotations

import time
from pathlib import Path

from core.env import (
    BaseScraper,
    CaptureBudget,
    ChangeDetector,
    DEFAULT_REGISTRY,
    MacEnvironment,
    MacObserverClient,
    Observation,
    ObservationStore,
    PrivacyPolicy,
    ScrapeContext,
    ScrapeResult,
    ScraperRegistry,
    WindowBounds,
    WindowInfo,
    format_for_stream,
    format_timeline,
)


def _win(
    *,
    wid: int = 101,
    pid: int = 999,
    app: str = "TestApp",
    bundle: str = "com.example.TestApp",
    title: str = "Untitled",
) -> WindowInfo:
    return WindowInfo(
        window_id=wid,
        pid=pid,
        app_name=app,
        bundle_id=bundle,
        title=title,
        bounds=WindowBounds(0, 0, 1280, 800),
        is_frontmost=True,
        z_index=0,
    )


def test_privacy_denylist_and_secret_redaction():
    policy = PrivacyPolicy()

    ok, reason = policy.check_window("com.1password.1password", "1Password", "Vault")
    assert not ok and "denied_bundle" in (reason or "")

    ok, reason = policy.check_window("com.apple.Safari", "Safari", "Private Browsing — Docs")
    assert not ok and "denied_title" in (reason or "")

    ok, reason = policy.check_window("com.apple.Safari", "Safari", "StreamingLLM paper")
    assert ok and reason is None

    sample = (
        "export OPENAI_API_KEY=sk-proj-abcdefghijklmnopqrstuvwxyz123456\n"
        "token=ghp_1234567890abcdefghij1234567890\n"
        "aws=AKIAIOSFODNN7EXAMPLE\n"
        "ssn=123-45-6789\n"
        "timestamp=1795969299017531\n"
    )
    redacted, count = policy.redact_text(sample)
    assert count == 4
    assert "[REDACTED:OPENAI_OR_API_KEY]" in redacted
    assert "[REDACTED:GITHUB_TOKEN]" in redacted
    assert "[REDACTED:AWS_ACCESS_KEY]" in redacted
    assert "[REDACTED:SSN]" in redacted
    assert "1795969299017531" in redacted  # non-Luhn timestamp preserved


def test_two_stage_dedup_and_delta_extraction():
    cd = ChangeDetector(text_similarity_threshold=0.85)
    t0 = 1000.0

    # First observation of window 1 -> not deduped
    dedup, reason, delta = cd.evaluate(
        window_id=1,
        context_key="Safari::Docs",
        title="Docs",
        text="Line one\nLine two\nLine three",
        dhash="0011223344556677",
        skipped_by_dhash=False,
        ts=t0,
    )
    assert not dedup and reason is None and "Line one" in delta
    assert cd.prev_dhash(1) == "0011223344556677"

    # Second poll with unchanged pixels -> deduped by dHash
    dedup, reason, delta = cd.evaluate(
        window_id=1,
        context_key="Safari::Docs",
        title="Docs",
        text="",
        dhash="0011223344556677",
        skipped_by_dhash=True,
        ts=t0 + 3,
    )
    assert dedup and reason == "dhash_unchanged" and delta == ""

    # User scrolled: 1 new line added, 3 original lines remain -> low enough similarity emits delta
    dedup, reason, delta = cd.evaluate(
        window_id=1,
        context_key="Safari::Docs",
        title="Docs",
        text="Line one\nLine two\nLine three\nBrand new paragraph about StreamingLLM\nAnother new line",
        dhash="ff11223344556677",
        skipped_by_dhash=False,
        ts=t0 + 6,
    )
    assert not dedup
    assert "Brand new paragraph about StreamingLLM" in delta
    assert "Line one" not in delta  # Only delta lines emitted!


def test_builtin_scrapers_and_custom_registration():
    budget = CaptureBudget.preset("balanced")

    # Browser
    w_safari = _win(
        app="Safari",
        bundle="com.apple.Safari",
        title="Sandboxing on macOS // Mark Rowe — Safari",
    )
    res = DEFAULT_REGISTRY.resolve(w_safari).scrape(
        ScrapeContext(
            window=w_safari,
            budget=budget,
            ocr_data={"text": "https://bdash.net.nz/posts/sandboxing/\nSeatbelt profiles control access.", "recognition_level": "fast"},
        )
    )
    assert res.scraper_name == "browser"
    assert res.structured["domain"] == "bdash.net.nz"
    assert "Seatbelt" in res.text

    # IDE
    w_cursor = _win(
        app="Cursor",
        bundle="com.todesktop.230313mzl4w4u92",
        title="● streaming.py — mac-streaming-agent",
    )
    res_ide = DEFAULT_REGISTRY.resolve(w_cursor).scrape(
        ScrapeContext(window=w_cursor, budget=budget, ocr_data={"text": "12\ndef evict_for_space(self, n):", "recognition_level": "fast"})
    )
    assert res_ide.scraper_name == "ide"
    assert res_ide.structured["active_file"] == "streaming.py"
    assert res_ide.structured["workspace"] == "mac-streaming-agent"
    assert res_ide.structured["unsaved"] is True
    assert "12\n" not in res_ide.text  # gutter line number stripped

    # Slack
    w_slack = _win(
        app="Slack",
        bundle="com.tinyspeck.slackmacgap",
        title="* oasys (Channel) - MIT - 1 new item - Slack",
    )
    res_slack = DEFAULT_REGISTRY.resolve(w_slack).scrape(ScrapeContext(window=w_slack, budget=budget))
    assert res_slack.scraper_name == "communication"
    assert res_slack.structured["channel"] == "oasys"
    assert res_slack.structured["workspace"] == "MIT"
    assert res_slack.structured["unread_count"] == 1

    # Preview
    w_prev = _win(
        app="Preview",
        bundle="com.apple.Preview",
        title="TinyML_Project.pdf (Page 2 of 6)",
    )
    res_prev = DEFAULT_REGISTRY.resolve(w_prev).scrape(ScrapeContext(window=w_prev, budget=budget))
    assert res_prev.scraper_name == "notes_knowledge"
    assert res_prev.structured["page_num"] == 2 and res_prev.structured["page_total"] == 6

    # Generic fallback for unknown app
    w_other = _win(app="Figma", bundle="com.figma.Desktop", title="TinyJarvis Wireframe")
    res_other = DEFAULT_REGISTRY.resolve(w_other).scrape(
        ScrapeContext(window=w_other, budget=budget, ocr_data={"text": "Menu Bar Icon Concept", "recognition_level": "fast"})
    )
    assert res_other.scraper_name == "generic_fallback"
    assert "Menu Bar Icon Concept" in res_other.text

    # Custom scraper plugin override on isolated registry
    class FigmaScraper(BaseScraper):
        name = "figma"
        priority = 60
        bundle_ids = ("com.figma.Desktop",)

        def scrape(self, ctx: ScrapeContext) -> ScrapeResult:
            return ScrapeResult(
                scraper_name=self.name,
                context_key=f"Figma::{ctx.window.title}",
                extraction_method="custom_figma",
                text="custom",
                structured={"canvas": ctx.window.title},
            )

    reg = ScraperRegistry()
    reg.register(DEFAULT_REGISTRY.resolve(w_other))  # generic fallback
    reg.register(FigmaScraper())
    assert reg.resolve(w_other).name == "figma"


def test_store_fts5_sessions_and_rlm_tools(tmp_path: Path):
    db_path = tmp_path / "test_history.db"
    store = ObservationStore(db_path)
    t0 = time.time() - 60

    o1 = Observation(
        ts=t0,
        app_name="Safari",
        bundle_id="com.apple.Safari",
        window_id=10,
        window_title="StreamingLLM Attention Sinks",
        scraper="browser",
        extraction_method="window_title+vision_ocr:fast",
        context_key="Safari::arxiv.org",
        text="StreamingLLM keeps attention sink tokens so KV cache memory stays bounded indefinitely.",
        delta_text="StreamingLLM keeps attention sink tokens so KV cache memory stays bounded indefinitely.",
        structured={"domain": "arxiv.org"},
    )
    store.record(o1)

    # Deduped tick extends session duration without bloating observations table
    o1_dup = Observation(
        ts=t0 + 12,
        app_name="Safari",
        bundle_id="com.apple.Safari",
        window_id=10,
        window_title="StreamingLLM Attention Sinks",
        scraper="browser",
        extraction_method="dhash_skip",
        context_key="Safari::arxiv.org",
        is_deduped=True,
        dedup_reason="dhash_unchanged",
    )
    store.record(o1_dup)

    o2 = Observation(
        ts=t0 + 25,
        app_name="Cursor",
        bundle_id="com.todesktop.230313mzl4w4u92",
        window_id=20,
        window_title="streaming.py — mac-streaming-agent",
        scraper="ide",
        extraction_method="window_title+vision_ocr:fast",
        context_key="Cursor::mac-streaming-agent/streaming.py",
        text="class SinkCache: def evict_for_space(self, n): rotates keys with RoPE offset.",
        delta_text="class SinkCache: def evict_for_space(self, n): rotates keys with RoPE offset.",
        structured={"workspace": "mac-streaming-agent", "active_file": "streaming.py"},
    )
    store.record(o2)

    hits = store.search_fts("attention sink bounded")
    assert len(hits) == 1
    assert hits[0]["app_name"] == "Safari"

    hits_code = store.search_fts("SinkCache RoPE", app="Cursor")
    assert len(hits_code) == 1
    assert hits_code[0]["structured"]["active_file"] == "streaming.py"

    # Explicit OR queries and multi-word BM25 fallback must return cross-doc hits
    hits_or = store.search_fts("SinkCache OR attention")
    assert len(hits_or) == 2
    hits_fallback = store.search_fts("SinkCache nonexistentword")
    assert len(hits_fallback) == 1 and hits_fallback[0]["app_name"] == "Cursor"

    tl = store.timeline()
    assert len(tl) == 2
    assert tl[0]["duration_s"] >= 11.9  # Deduped tick extended Safari dwell time!
    assert "Safari" in format_timeline(tl)

    stream_block = format_for_stream(o2)
    assert "[OBS " in stream_block and "workspace=mac-streaming-agent" in stream_block

    jsonl = tmp_path / "export.jsonl"
    assert store.export_jsonl(jsonl) == 2
    assert len(jsonl.read_text().splitlines()) == 2
    store.close()

    # Check RLM tools wrapper via MacEnvironment
    env = MacEnvironment(db_path=db_path, persist=True)
    tools = env.rlm_tools()
    assert len(tools["search_history"]("SinkCache")) == 1
    assert tools["db_stats"]()["observations"] == 2
    env.close()


def test_live_native_mac_observer_snapshot():
    with MacObserverClient() as client:
        perms = client.permissions()
        assert isinstance(perms.screen_recording, bool)
        snap = client.snapshot()
        assert snap["elapsed_ms"] < 500
        assert snap["process_rss_bytes"] < 60_000_000  # < 60 MB before Vision models load
        assert isinstance(snap["windows"], list)


def test_background_rotation_is_bounded_private_and_does_not_read_wrong_ax_window(monkeypatch):
    from dataclasses import replace
    from core.env.schema import Permissions
    from unittest.mock import Mock
    front = _win(wid=1, title="Grant deadline Friday")
    other = replace(_win(wid=2, title="Travel budget $400"), is_frontmost=False)
    denied = replace(_win(wid=3, app="1Password", title="Vault"), is_frontmost=False)
    observer = Mock()
    observer.snapshot.return_value = dict(timestamp=1000, idle_seconds=1, process_rss_bytes=0,
                                         frontmost=front, windows=[front, denied, other])
    observer.permissions.return_value = Permissions(screen_recording=True, accessibility=True)
    observer.ax_extract.return_value = {"available": True, "text_blocks": ["foreground " * 30]}
    observer.ocr_window.return_value = {"text": "Budget airfare estimate absent", "recognition_level": "fast"}
    now = [100.0]
    monkeypatch.setattr("core.env.environment.time.monotonic", lambda: now[0])
    env = MacEnvironment(observer=observer, persist=False)
    assert env.observe().window_id == 1
    observer.ax_extract.reset_mock()
    now[0] += 10
    obs = env.observe()
    assert obs.window_id == 2
    assert obs.structured["capture_role"] == "background"
    observer.ax_extract.assert_not_called()  # AX helper only supports app's focused window
    assert [c.args[0] for c in observer.ocr_window.call_args_list] == [2]
    assert "capture_role=background" in format_for_stream(obs)
    assert env.observe().window_id == 1  # no extra capture next poll
    env.set_budget(CaptureBudget.preset("minimal"))
    now[0] += 100
    assert env.observe().window_id == 1  # constrained budgets never explore
