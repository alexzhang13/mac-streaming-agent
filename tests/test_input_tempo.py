"""Input tempo, and the privacy-gated capture path that an earlier edit broke."""
import re
from pathlib import Path

from core.env.schema import Observation


def obs(**kw) -> Observation:
    base = dict(ts=0.0, app_name="A", bundle_id="b", window_id=1, window_title="t",
                scraper="s", extraction_method="m", context_key="k")
    return Observation(**{**base, **kw})


def test_tempo_reads_typing_from_the_rendered_screen_not_the_key_counter():
    """macOS freezes .keyDown in a long-lived process, so typing comes from delta_text."""
    assert "typing" in obs(idle_seconds=0.5, delta_text="x" * 40).input_tempo
    # A big delta while the user is away is stale text, not typing.
    assert obs(idle_seconds=300, delta_text="x" * 400).input_tempo == "away 5m"
    # keys_per_min is recorded but must never drive the phrase.
    assert "keys" not in obs(idle_seconds=0.5, keys_per_min=999).input_tempo


def test_tempo_distinguishes_reading_idle_and_away():
    assert obs(idle_seconds=1, scrolls_per_min=120).input_tempo == "reading, scrolling"
    assert obs(idle_seconds=20).input_tempo == "idle 20s"
    assert obs(idle_seconds=600).input_tempo == "away 10m"
    assert obs(idle_seconds=1).input_tempo == "active at the keyboard"


def test_every_observation_construction_passes_tempo_exactly_once():
    """Regression: a bad edit put `**tempo` twice in the privacy-gated branch and none in the
    main one, so capturing any metadata-only app (Slack) raised TypeError and sensing stopped."""
    src = Path("core/env/environment.py").read_text()
    sites = re.findall(r"^(\s+)idle_seconds=idle_s,\n\1\*\*tempo,$", src, re.MULTILINE)
    assert len(sites) == src.count("idle_seconds=idle_s,") == 2
    assert src.count("**tempo,") == 2


def test_privacy_gated_window_still_produces_an_observation():
    """The redacted branch must build a real Observation, tempo included."""
    o = obs(window_title="[REDACTED_WINDOW]", extraction_method="redacted_app",
            scraper="privacy_gate", idle_seconds=2.0, scrolls_per_min=90)
    assert o.input_tempo == "reading, scrolling"
    assert o.text == ""


def test_spinner_frames_collapse_to_one_context():
    """Measured 2026-12-03 in a real run: a Claude Code session animated its iTerm2 title
    through braille frames, so one window registered as eleven contexts."""
    from core.env.schema import WindowInfo, normalize_window_title

    frames = [f"{g} Test and improve information updates | mac-streaming-agent"
              for g in "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"]
    assert len({normalize_window_title(f) for f in frames}) == 1

    def win(title):
        return WindowInfo.from_dict({"window_id": 1, "pid": 2, "title": title,
                                     "app_name": "iTerm2", "bundle_id": "x"})
    assert len({win(f).title for f in frames}) == 1


def test_normalizer_leaves_ordinary_titles_alone():
    """Only a leading animating prefix goes; a bullet inside a real title stays."""
    from core.env.schema import normalize_window_title as n

    for title in ["Inbox • altzhang@mit.edu", "Home / X", "main.py — mac-streaming-agent",
                  "laude-residency (Channel) - MIT - Slack"]:
        assert n(title) == title
