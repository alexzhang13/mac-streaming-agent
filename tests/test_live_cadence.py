"""Verify live defaults, notification scheduling and yielding without loading a model."""
import time
from collections import defaultdict, deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from core.agent import __main__ as cli
from core.agent.loop import TinyJarvisAgent, _Stop
from core.control import Strategy
from core.env.schema import CaptureBudget


@pytest.mark.parametrize("flags,adaptive,chatty", [
    ([], False, True),
    (["--adaptive-policy", "--quiet"], True, False),
    (["--full-blast", "--chatty"], False, True),
])
def test_cli_live_defaults_and_explicit_opt_ins(tmp_path, flags, adaptive, chatty):
    env = SimpleNamespace(profile=SimpleNamespace(chip="test", total_ram_gib=24, has_fan=True))
    with patch.object(cli, "AgentEnvironment") as environment, patch.object(cli, "TinyJarvisAgent") as factory:
        environment.return_value.__enter__.return_value = env
        result = cli.main(["--memory", str(tmp_path / "memory"), "--hud-state", str(tmp_path / "hud.json"), *flags])
    assert result == 0
    opts = factory.call_args.kwargs
    assert opts["enforce_policy"] is adaptive
    assert opts["chatty"] is chatty
    assert opts["think_interval_s"] == 0
    assert opts["notify_interval_s"] == 5
    assert opts["with_llm"] is False  # no accidental model loading from the new defaults
    assert CaptureBudget.preset("balanced").poll_interval_s == 1


def live_agent():
    agent = TinyJarvisAgent.__new__(TinyJarvisAgent)
    agent.with_llm = True
    agent.chatty = True
    agent._boost = False
    agent.notify_interval_s = 5
    agent._last_notified = 10.0
    agent._on_screen = deque([(10.0, "Editor\nActual screen evidence")])
    agent.clock = lambda: 15.0
    agent.notify = Mock()
    agent.memory = Mock()
    agent._recent_sent = deque(maxlen=32)  # what the live-mode repeat check reads
    agent.no_backoff = False
    agent._screen_sig = None
    agent._sig_when_last_sent = None
    return agent


def test_five_second_updates_do_not_depend_on_model_completion_or_new_screen_changes(monkeypatch):
    monkeypatch.setenv("TINYJARVIS_LIVE_NARRATION", "1")
    agent = live_agent()
    agent._in_turn = True
    agent._maybe_live_notification()
    agent.notify.assert_called_once()
    assert agent.notify.call_args.args[0] == "Live screen · captured text"
    assert "Actual screen evidence" in agent.notify.call_args.args[1]
    assert "5s ago" in agent.notify.call_args.args[1]
    agent.clock = lambda: 19.9
    agent._maybe_live_notification()
    assert agent.notify.call_count == 1
    agent.clock = lambda: 20.0
    agent._maybe_live_notification()
    assert agent.notify.call_count == 2
    assert "10s ago" in agent.notify.call_args.args[1]


@pytest.mark.parametrize("quiet,asking,no_evidence", [(True, False, False), (False, True, False), (False, False, True)])
def test_live_fallback_respects_quiet_questions_and_missing_evidence(quiet, asking, no_evidence):
    agent = live_agent()
    agent.chatty = not quiet
    agent._boost = asking
    if no_evidence:
        agent._on_screen.clear()
    agent._maybe_live_notification()
    agent.notify.assert_not_called()


def test_useful_generated_commentary_can_arrive_before_five_seconds():
    agent = live_agent()
    agent.clock = lambda: 11.0
    result = agent._notify_tool("Current detail", "Concrete observation from the screen")
    assert result == "Sent."
    agent.notify.assert_called_once()


def test_background_yields_to_waiting_observations_and_duration_stops_paused_work():
    agent = live_agent()
    agent._run_deadline = None
    agent._background_started = 10.0
    agent._inbox = deque(["new screen"])
    agent._context_reset_pending = None
    agent._must_unload = False
    agent._questions = deque()
    with patch("core.agent.loop.time.monotonic", return_value=11.9):
        agent._check_stop()
    with patch("core.agent.loop.time.monotonic", return_value=12.0):
        with pytest.raises(_Stop, match="new observations"):
            agent._check_stop()
    agent._inbox.clear()
    agent._run_deadline = 12.0
    with patch("core.agent.loop.time.monotonic", return_value=12.0):
        with pytest.raises(_Stop, match="duration"):
            agent._check_stop()


def test_new_observations_are_processed_without_an_added_think_delay():
    agent = live_agent()
    agent._context_reset_pending = None
    agent._questions = deque()
    agent._model_loaded = True
    agent._strategy = Strategy.FULL_BURST
    agent._feed_inbox = Mock(return_value=True)
    agent._unseen = 1
    agent._last_think = 14.9
    agent.think_interval_s = 0.0
    agent._latest_screenshot_paths = Mock(return_value=[])
    agent._background = Mock(return_value=True)
    agent.work()
    agent._feed_inbox.assert_called_once()
    assert agent._background.call_args.args[0] == "tick_chatty"


def test_live_backlog_prioritizes_full_latest_screen_instead_of_old_deltas():
    agent = live_agent()
    agent._inbox = deque(["old delta", "new delta"])
    agent._latest_full_observation = "full newest screen"
    agent._unseen = 0
    agent._stream = Mock()
    agent._must_unload = False
    agent.trace = Mock()
    assert agent._feed_inbox() is True
    agent._stream.feed.assert_called_once_with("full newest screen")
    assert not agent._inbox
    assert agent._unseen == 1
    agent.trace.assert_called_once_with("observations_coalesced", skipped=1)


def test_background_rechecks_waiting_observations_before_sending_model_notification():
    agent = live_agent()
    agent._inbox = deque(["new screen arrived"])
    agent._stream = SimpleNamespace(
        tokens=[], pending=[], opener=[], mark=Mock(return_value="mark"),
        feed=Mock(), rollback=Mock(),
        respond=Mock(return_value=['<tool_call><function=notify><parameter=title>Old screen</parameter><parameter=body>Old detail</parameter></function></tool_call>']),
    )
    agent.tools = SimpleNamespace(found=[], run=Mock())
    agent.stats = {"main_decode_s": 0, "main_decode_tokens": 0, "tool_calls": 0}
    agent.trace = Mock()
    agent._must_unload = False
    agent._last_saved = float("inf")
    agent.kv_save_interval_s = 300
    _, stopped = agent._turn("Decide from current screen", "tick")
    assert stopped is True
    agent.tools.run.assert_not_called()
    agent._stream.rollback.assert_called_once_with("mark")


def test_live_mode_refuses_the_same_advice_again_but_lets_a_topic_come_back():
    """Live commentary used to skip the repeat check entirely, for a cadence it no longer needs.

    Measured 2026-12-02: 5 of 8 notifications in a 3-minute run with the 4B were repeats of one
    already sent, twice within the same minute. The check now runs over CHATTY_REPEAT_S rather
    than the whole day, so the agent can return to a topic later without saying it three times.
    """
    from core.agent.loop import CHATTY_REPEAT_S

    agent = live_agent()
    now = [1000.0]
    agent.clock = lambda: now[0]
    agent._last_notified = 0.0

    assert agent._notify_tool("Puffer Party Slide", "Open tinyml_poster_kankz.pptx to edit it.") == "Sent."
    now[0] += 20.0
    again = agent._notify_tool("Puffer Party Slide", "Open tinyml_poster_kankz.pptx to edit the slide.")
    assert again.startswith("Not sent: you already told the user this")
    assert agent.notify.call_count == 1

    # Something genuinely different still goes out inside the same window.
    assert agent._notify_tool("Build broke", "The Swift release build fails on HudState.swift.") == "Sent."
    assert agent.notify.call_count == 2

    # ...and the first one may be said again once the window has passed.
    now[0] += CHATTY_REPEAT_S + 1
    assert agent._notify_tool("Puffer Party Slide", "Open tinyml_poster_kankz.pptx to edit it.") == "Sent."
    assert agent.notify.call_count == 3


def test_a_turn_holds_on_through_updates_to_the_same_window_but_drops_a_stale_one():
    """The 1 s poll and a flat 2 s yield were fighting each other.

    Measured 2026-12-02: the model needs ~5.3 s to its first output, so yielding at 2 s to every
    update of the screen it was already describing ended 72% of turns early and finished 36%.
    A turn now gives way at once only when the user has moved to a different window.
    """
    from core.agent.loop import SAME_SCREEN_YIELD_S, YIELD_S

    def turning(latest, started_on):
        agent = live_agent()
        agent._run_deadline = None
        agent._background_started = 10.0
        agent._inbox = deque(["new screen"])
        agent._context_reset_pending = None
        agent._must_unload = False
        agent._questions = deque()
        agent._latest_context_key, agent._turn_context_key = latest, started_on
        return agent

    same = turning("Safari::Puffer Party", "Safari::Puffer Party")
    with patch("core.agent.loop.time.monotonic", return_value=10.0 + YIELD_S + 0.1):
        same._check_stop()  # would have been cut short before
    with patch("core.agent.loop.time.monotonic", return_value=10.0 + SAME_SCREEN_YIELD_S):
        with pytest.raises(_Stop, match="new observations"):
            same._check_stop()  # but it does not get to hold on forever

    moved = turning("iTerm::mac-streaming-agent", "Safari::Puffer Party")
    with patch("core.agent.loop.time.monotonic", return_value=10.0 + YIELD_S - 0.1):
        moved._check_stop()
    with patch("core.agent.loop.time.monotonic", return_value=10.0 + YIELD_S):
        with pytest.raises(_Stop, match="new observations"):
            moved._check_stop()  # the screen it is writing about is gone


def test_adaptive_same_window_yield_counts_model_work_and_keeps_urgent_interrupts():
    agent = live_agent()
    agent.enforce_policy = True
    agent._background_started = 10.0
    agent._background_active_s = 3.0
    agent._run_deadline = None
    agent._inbox = deque(["updated text"])
    agent._latest_context_key = agent._turn_context_key = "Safari::Docs"
    agent._context_reset_pending = None
    agent._must_unload = False
    agent._questions = deque()

    with patch("core.agent.loop.time.monotonic", return_value=100.0):
        agent._check_stop()  # ninety elapsed seconds, mostly pacing/pauses
        agent._must_unload = True
        with pytest.raises(_Stop, match="unload"):
            agent._check_stop()
        agent._must_unload = False
        agent._questions.append(("q", "help"))
        with pytest.raises(_Stop, match="question"):
            agent._check_stop()
        agent._questions.clear()
        agent._latest_context_key = "Terminal::Other"
        with pytest.raises(_Stop, match="new observations"):
            agent._check_stop()
        agent._latest_context_key = agent._turn_context_key
        from core.agent.loop import SAME_SCREEN_YIELD_S
        agent._background_active_s = SAME_SCREEN_YIELD_S
        with pytest.raises(_Stop, match="new observations"):
            agent._check_stop()


def test_adaptive_work_clock_excludes_pacing_sleep():
    agent = live_agent()
    agent._background_active_s = 0.0
    agent._step_started = 10.0
    agent._last_tick = 10.0
    agent.sensor_interval_s = 1.0
    agent._strategy = Strategy.ECO_CRUISE
    agent._check_stop = Mock()
    # Two 100 ms prefill chunks, separated by 400 ms of pacing each.
    with patch("core.agent.loop.time.monotonic", side_effect=[10.1, 10.5, 10.6, 11.0]), patch("core.agent.loop.time.sleep"):
        agent._pace(32)
        agent._pace(32)
    assert agent._background_active_s == pytest.approx(0.2)


def test_full_blast_allows_distinct_details_on_static_screen_and_rejects_repeats_after_changes():
    agent = live_agent()
    agent.no_backoff = True
    agent.clock = lambda: 1000.0
    agent._screen_sig = "static-screen"
    assert agent._notify_tool("Deadline", "The abstract submission closes Friday at noon.") == "Sent."
    assert agent._notify_tool("Missing budget", "The travel section has no airfare estimate; is reimbursement capped?") == "Sent."
    assert agent.notify.call_count == 2
    agent._screen_sig = "changed-screen"
    assert agent._notify_tool("Deadline", "The abstract submission closes Friday at noon.").startswith("Not sent: you already told")
    assert agent.notify.call_count == 2


def test_static_screen_gets_multiple_opportunities_without_new_observations():
    agent = live_agent()
    agent._context_reset_pending = None
    agent._questions = deque()
    agent._model_loaded = True
    agent._strategy = Strategy.FULL_BURST
    agent._feed_inbox = Mock(return_value=True)
    agent._unseen = 0
    agent._last_think = 10.0
    agent.think_interval_s = 0.0
    agent._background = Mock(return_value=True)
    for now in (15.0, 20.0, 25.0):
        agent.clock = lambda: now
        agent.work()
    assert agent._background.call_count == 3
    assert all(call.args[0] == "tick_chatty" for call in agent._background.call_args_list)


def test_backlog_preserves_distinct_windows_instead_of_only_last_screen():
    agent = live_agent()
    agent._inbox = deque(["[OBS t1] Safari — Grant\nold", "[OBS t2] Notes — Budget\nbudget", "[OBS t3] Safari — Grant\nnew"])
    agent._latest_full_observation = "[OBS t3] Safari — Grant\nfull grant"
    agent._unseen = 0
    agent._stream = Mock()
    agent._must_unload = False
    agent.trace = Mock()
    assert agent._feed_inbox()
    assert [call.args[0] for call in agent._stream.feed.call_args_list] == [
        "[OBS t2] Notes — Budget\nbudget", "[OBS t3] Safari — Grant\nfull grant"]


def test_full_blast_lets_a_background_turn_finish_instead_of_restarting_it():
    """Yielding to every new observation threw turns away; --full-blast keeps none of that."""
    agent = live_agent()
    agent.no_backoff = True
    agent._run_deadline = None
    agent._background_started = 10.0
    agent._inbox = deque(["new screen"])
    agent._context_reset_pending = None
    agent._must_unload = False
    agent._questions = deque()
    agent._latest_context_key, agent._turn_context_key = "iTerm::other", "Safari::Slides"
    with patch("core.agent.loop.time.monotonic", return_value=10_000.0):
        agent._check_stop()  # even a different window, long past any yield window

    # A direct question still takes precedence over background work.
    agent._questions = deque([("q1", "what am I working on?")])
    with patch("core.agent.loop.time.monotonic", return_value=10_000.0):
        with pytest.raises(_Stop, match="question"):
            agent._check_stop()


def test_full_blast_senses_on_its_own_profile_and_the_strategy_cannot_coarsen_it():
    """"Unless the screen physically hasn't changed" has to mean what the user means by it.

    `balanced` treats 90%-similar text and a dhash within 4 as unchanged, so a screen where one
    line moved produced no observation and the agent went quiet. --full-blast pins a profile that
    only dedups an all-but-identical screen, and the policy cannot swap it out underneath.
    """
    from core.agent.environment import AgentEnvironment
    from core.control import Strategy
    from core.env.schema import CaptureBudget

    blast, balanced = CaptureBudget.preset("blast"), CaptureBudget.preset("balanced")
    assert blast.dhash_threshold < balanced.dhash_threshold
    assert blast.text_dedup_threshold > balanced.text_dedup_threshold
    assert blast.poll_interval_s <= balanced.poll_interval_s
    assert blast.enable_ocr

    applied: list[CaptureBudget] = []
    env = AgentEnvironment.__new__(AgentEnvironment)
    env.screen = SimpleNamespace(set_budget=applied.append)
    env.save_images = False
    env.image_max_width = 768
    env._applied_profile = None
    env.capture_profile = "blast"

    # Even the strategies that would otherwise drop to low_power/minimal keep the blast profile.
    for strategy in (Strategy.FULL_BURST, Strategy.ECO_CRUISE, Strategy.TRIM_MEMORY):
        env.apply_strategy(strategy)
    assert [b.profile for b in applied] == ["blast"], "the policy coarsened sensing under --full-blast"

    # Without the pin, the strategy still chooses, as before.
    env2 = AgentEnvironment.__new__(AgentEnvironment)
    picked: list[CaptureBudget] = []
    env2.screen = SimpleNamespace(set_budget=picked.append)
    env2.save_images = False
    env2.image_max_width = 768
    env2._applied_profile = None
    env2.capture_profile = None
    env2.apply_strategy(Strategy.FULL_BURST)
    assert picked[0].profile == "balanced"


def test_a_composed_notification_is_not_thrown_away_at_the_tool_boundary():
    """The second yield site was discarding almost every notification just before sending it.

    `_turn` rechecks the inbox before running each tool. With a 0.5 s poll the inbox is never
    empty by the time the model has finished writing, so in --full-blast this killed the turn
    between composing a notification and sending it: measured 2026-12-02, 34 replies written and
    6 sent. Both yield sites now share one rule.
    """
    agent = live_agent()
    agent._boost = False
    agent._inbox = deque(["a newer screen"])
    agent._latest_context_key = "Safari::Slides"
    agent._turn_context_key = "Safari::Slides"

    # Full blast: the tool runs, whatever is waiting.
    agent.no_backoff = True
    assert agent._should_yield_to_inbox(None) is False
    agent._latest_context_key = "iTerm::elsewhere"
    assert agent._should_yield_to_inbox(None) is False

    # Otherwise: an update to the same window is not worth discarding composed advice for...
    agent.no_backoff = False
    agent._latest_context_key = "Safari::Slides"
    assert agent._should_yield_to_inbox(None) is False
    # ...but a screen the advice can no longer be about is.
    agent._latest_context_key = "iTerm::elsewhere"
    assert agent._should_yield_to_inbox(None) is True

    # An empty inbox never yields, and a direct answer is never interrupted by the screen.
    agent._inbox = deque()
    assert agent._should_yield_to_inbox(None) is False
    agent._inbox = deque(["x"])
    agent._boost = True
    assert agent._should_yield_to_inbox(None) is False


class _FakeStream:
    """Just enough StreamingLLM for `_turn`: scripted replies, and a record of what was fed."""

    def __init__(self, replies):
        self.replies, self.fed, self.tokens, self.pending, self.opener = list(replies), [], [], [], []

    def mark(self):
        return 0

    def rollback(self, mark):
        pass

    def feed(self, text, images=None):
        self.fed.append(text)

    def respond(self, max_tokens):
        return [self.replies.pop(0) if self.replies else "IDLE"]


def turn_agent(no_backoff, replies, notify_result="Sent."):
    agent = live_agent()
    agent.no_backoff = no_backoff
    agent._screen_sig, agent._sig_when_last_sent = "screen-b", "screen-a"
    agent._stream = _FakeStream(replies)
    agent.stats = defaultdict(float)
    agent.trace = Mock()
    agent.tools = Mock()
    agent.tools.found = set()
    agent.tools.run = Mock(return_value=notify_result)
    agent.tools.take_images = Mock(return_value=None)
    agent._must_unload = False
    agent._last_saved = time.monotonic()
    agent.kv_save_interval_s = 1e9
    agent._should_yield_to_inbox = lambda started: False
    return agent


NOTIFY_CALL = (
    "<tool_call>\n<function=notify>\n<parameter=title>\nT\n</parameter>\n"
    "<parameter=body>\nBody text.\n</parameter>\n</function>\n</tool_call>"
)


def test_full_blast_turn_ends_as_soon_as_a_notification_is_sent():
    """The closing line after a sent notification only restates it, so full blast skips it.

    Measured 2026-12-03 over a 180 s run: 38 generations produced 16 notifications, with
    tick -> model output at a 3.10 s median. The journal still gets the notification body.
    """
    agent = turn_agent(True, [NOTIFY_CALL, "a closing line restating it"])

    said, stopped = agent._turn("tick prompt", "tick", max_steps=2, max_tokens=140)

    assert not stopped
    assert said == "Body text."              # journalled without a second generation
    assert agent._stream.replies == ["a closing line restating it"]  # never generated


def test_full_blast_still_writes_a_closing_line_when_nothing_was_sent():
    """A refused notify must not end the turn: the model still has to close it."""
    agent = turn_agent(True, [NOTIFY_CALL, "IDLE"], notify_result="Not sent: the screen has not changed")

    said, stopped = agent._turn("tick prompt", "tick", max_steps=2, max_tokens=140)

    assert not stopped
    assert said == "IDLE"
    assert agent._stream.replies == []


def test_adaptive_mode_still_writes_its_closing_line_after_notifying():
    """Only full blast skips the closing step; the adaptive mode is unchanged."""
    agent = turn_agent(False, [NOTIFY_CALL, "the closing line"])

    said, stopped = agent._turn("tick prompt", "tick", max_steps=2, max_tokens=140)

    assert not stopped
    assert said == "the closing line"
    assert agent._stream.replies == []


def test_emitted_notification_is_saved_verbatim_with_evidence(tmp_path):
    import json
    agent = live_agent()
    agent._notification_history = deque(maxlen=32)
    agent.state_dir = tmp_path
    agent.trace = Mock()
    result = TinyJarvisAgent.notify(agent, "Budget gap", "Does the $400 cap include airfare?")
    record = json.loads((tmp_path / "notifications.jsonl").read_text())
    assert record["id"] == result.id
    assert record["title"] == "Budget gap"
    assert record["body"] == "Does the $400 cap include airfare?"
    assert record["evidence"] == [{"captured_at": 10.0, "text": "Editor\nActual screen evidence"}]
    assert list(agent._notification_history) == [record]


def test_live_notification_requires_exact_focus_evidence_and_blocks_narration():
    agent = live_agent()
    agent._in_turn = True
    agent._turn_focus = {"title": "Venue", "text": "Equipment must be inside by 18:30; doors open at 19:00."}
    refused = agent._notify_tool("Handover", "Ask Leo to bring the keys before the equipment cutoff.", evidence="Invented deadline at noon")
    # Evidence that is long enough but appears in no captured window is refused for that reason,
    # which is a different mistake from leaving the parameter out; both stay refusals.
    assert refused.startswith("Not sent:") and "not in any window" in refused
    assert agent._notify_tool("Handover", "Get the keys before 18:30.", evidence="too short").startswith(
        "Not sent: the `evidence` parameter was missing or too short")
    source = "Equipment must be inside by 18:30"
    assert agent._notify_tool("Activity", "You're at the festival demo.", evidence=source).startswith("Not sent:")
    assert agent._notify_tool("Handover", "In the demo, get the keys before 18:30; waiting until doors at 19:00 misses equipment access.", evidence=source) == "Sent."
    assert agent.notify.call_count == 1


def test_live_prompt_rotates_captured_windows_on_static_screen():
    agent = live_agent()
    agent._live_evidence = {
        1: dict(captured_at=10.0, title="Notes", text="Travel reimbursement cap includes airfare.", role="foreground"),
        2: dict(captured_at=10.0, title="Schedule", text="Equipment inside before 18:30.", role="background"),
    }
    agent._sent_today = Mock(return_value=[])
    first = agent._tick_prompt("tick_chatty", "unchanged")
    assert "Travel reimbursement cap" in first
    # The foreground keeps focus for one more turn; a single deduplicated frame is not a static
    # screen (user, 2026-12-03: the foreground screen is the default focus).
    assert "Travel reimbursement cap" in agent._tick_prompt("tick_chatty", "unchanged")
    third = agent._tick_prompt("tick_chatty", "unchanged")
    assert "role=background" in third and "Equipment inside before 18:30" in third
    assert agent._turn_focus["title"] == "Schedule"


def test_a_locked_screen_skips_background_turns():
    """ScreenCaptureKit cannot capture the lock screen, so every observation is title-only with
    no text and the evidence gate refuses everything. Measured 2026-12-03: a 222 s run against a
    locked Mac spent 47 ticks and 76 generations producing zero notifications."""
    from core.agent.loop import LOCK_SCREEN_BUNDLE

    agent = turn_agent(True, [])
    agent.with_llm, agent._model_loaded = True, True
    agent._context_reset_pending, agent._questions = False, deque()
    agent._strategy = Strategy.FULL_BURST
    agent._screen_locked = True
    agent._background = Mock()
    agent._feed_inbox = Mock(return_value=True)

    agent.work()

    agent._background.assert_not_called()
    assert LOCK_SCREEN_BUNDLE == "com.apple.loginwindow"


def test_an_unlocked_screen_still_takes_background_turns():
    agent = turn_agent(True, [])
    agent.with_llm, agent._model_loaded = True, True
    agent._context_reset_pending, agent._questions = False, deque()
    agent._strategy = Strategy.FULL_BURST
    agent._screen_locked = False
    agent._feed_inbox = Mock(return_value=True)
    agent._last_think, agent.think_interval_s, agent._unseen = 0.0, 0.0, 0
    agent._background = Mock(return_value=True)

    agent.work()

    assert agent._background.called


def test_live_focus_does_not_reintroduce_sent_advice_from_unrelated_sources():
    agent = live_agent()
    agent._live_evidence = {1: dict(captured_at=10.0, title="Blank editor", text="All tasks complete.", role="foreground")}
    agent._sent_by_focus = {"Old diagnostic": deque([("Poller", "Run the poller to compare 21 sends with 7 IDs.")])}
    agent._sent_today = Mock(side_effect=AssertionError("unrelated saved notifications were read"))
    prompt = agent._tick_prompt("tick_chatty", "new source")
    assert "21 sends" not in prompt and "Run the poller" not in prompt


@pytest.mark.parametrize("verdict,accepted", [
    ("540/8 =67.5, not 120.\nVERDICT: REJECT", False),
    ("The recommendation respects the single worker limit.\nVERDICT: PASS", True),
    ("PASS maybe", False),
])
def test_private_review_requires_explicit_pass_and_rolls_back_its_context(verdict, accepted):
    agent = live_agent()
    agent._turn_focus = dict(title="Import", text="540 batches remain. Only one worker is allowed.")
    agent._stream = _FakeStream([verdict])
    agent._stream.rollback = Mock()
    agent.stats = defaultdict(float)
    agent.trace = Mock()
    result = agent._review_notification({"title": "Rate", "body": "Use 120 batches/hour.", "evidence": "Only one worker is allowed."})
    assert (result is None) is accepted
    agent._stream.rollback.assert_called_once()
    agent.trace.assert_called_once()


def test_grounding_ledger_checks_quotes_computes_math_and_reuses_static_source():
    import json
    agent = live_agent()
    agent._turn_focus = {"text": "540 batches remain; 8 hours allowed. Only one worker is allowed."}
    agent._stream = _FakeStream([json.dumps({"constraints":["Only one worker is allowed.", "Two workers are allowed."],
        "resolved":[], "calculations":["540/8", "__import__('os')"]})])
    agent._stream.rollback = Mock()
    agent.stats = defaultdict(float)
    agent.trace = Mock()
    result = json.loads(agent._grounding_ledger())
    assert result["constraints"] == ["Only one worker is allowed."]
    assert result["calculations"] == ["540/8 = 67.5"]
    before = len(agent._stream.fed)
    assert json.loads(agent._grounding_ledger()) == result
    assert len(agent._stream.fed) == before
    agent._stream.rollback.assert_called_once()


def test_actual_cited_window_drives_review_history_and_saved_evidence(tmp_path):
    import json
    agent = live_agent()
    agent.clock = lambda: 1000.0
    agent._in_turn = True
    agent._turn_focus = dict(title="Settings", text="Applications allowed to record audio.", captured_at=995.0, role="foreground")
    cited = dict(title="Workshop demo", text="Equipment must be upstairs before 16:40.", captured_at=990.0, role="background", context_key="demo")
    agent._live_evidence = {2:cited}
    agent._sent_by_focus = {}
    agent._notification_history = deque(maxlen=32)
    agent.state_dir = tmp_path
    agent.trace = Mock()
    agent.notify = lambda *args, **kwargs: TinyJarvisAgent.notify(agent,*args,**kwargs)
    result = agent._notify_tool("Load-in", "Finish moving equipment before the elevator cutoff.", evidence=cited["text"])
    assert result == "Sent."
    record = json.loads((tmp_path/"notifications.jsonl").read_text())
    assert record["source_evidence"] == cited
    assert record["focus_evidence"]["title"] == "Settings"
    assert record["evidence"][0]["text"].startswith("[background] Workshop demo")
    assert list(agent._sent_by_focus) == ["demo"]
    agent._stream = _FakeStream(["Unsupported requirement.\nVERDICT: REJECT"])
    agent._stream.rollback = Mock()
    agent.stats = defaultdict(float)
    refused = agent._review_notification({"title":"Load-in","body":"Finish by cutoff.","evidence":cited["text"]})
    assert refused.startswith("Not sent:")
    assert "SOURCE:\nEquipment must be upstairs" in agent._stream.fed[0]
    assert "SOURCE:\nApplications allowed" not in agent._stream.fed[0]


def test_cached_background_source_expires_even_if_no_new_frame_arrives():
    agent = live_agent()
    agent.clock = lambda: 1000.0
    agent._turn_focus = None
    agent._live_evidence = {2:dict(title="Old demo",text="Equipment must be upstairs before 16:40.",captured_at=800.0)}
    assert agent._notification_source("Equipment must be upstairs before 16:40.") is None


def test_foreground_screen_is_focus_and_rotation_only_starts_when_it_stops_changing():
    """The window the user is on wins; other windows are the fallback, not the rule."""
    agent = live_agent()
    fg = dict(captured_at=100.0, title="Messages: tinier ml", text="Demo is due Friday.",
              role="foreground", context_key="msg-a")
    old_thread = dict(captured_at=70.0, title="Messages: +1 (877) 676-4112", text="Your code is 55120.",
                      role="foreground", context_key="msg-b")
    side = dict(captured_at=80.0, title="Safari: docs", text="Speculative decoding uses a draft model.",
                role="background", context_key="safari")
    candidates = [old_thread, side, fg]

    # A screen the user just changed to is the focus, however many other windows are in range.
    assert agent._select_focus(candidates)["context_key"] == "msg-a"

    # One unchanged turn keeps the foreground: a single deduplicated frame is not a static screen.
    assert agent._select_focus(candidates)["context_key"] == "msg-a"

    # Still unchanged after that: fall back to the others, and do not sit on one of them.
    picked = {agent._select_focus(candidates)["context_key"] for _ in range(4)}
    assert picked == {"msg-b", "safari"}, picked

    # The foreground changing again takes focus straight back.
    fg2 = dict(fg, captured_at=140.0, text="Demo moved to Monday.")
    assert agent._select_focus([old_thread, side, fg2])["context_key"] == "msg-a"


def test_focus_falls_back_to_rotation_when_no_window_is_foreground():
    agent = live_agent()
    only_background = [dict(captured_at=10.0, title="A", text="alpha", role="background", context_key="a"),
                       dict(captured_at=20.0, title="B", text="beta", role="background", context_key="b")]
    seen = {agent._select_focus(only_background)["context_key"] for _ in range(4)}
    assert seen == {"a", "b"}


def test_quote_survives_ocr_damage_but_never_a_changed_number():
    """OCR noise is forgiven; a drifted digit is not, because that is what would mislead."""
    from core.agent.loop import _quotes, _flat
    captured = _flat("for code2tutorial j core abstractions, simplified code examples, diagrams, ordered")
    assert _quotes(_flat("code2tutorial core abstractions, simplified code examples, diagrams, ordered"), captured)

    priced = _flat("TOTAL PAYABLE: $340. This replaces the earlier estimate of $250 entirely.")
    assert _quotes(_flat("TOTAL PAYABLE: $340. This replaces the earlier estimate of $250 entirely."), priced)
    # One digit changed: same shape, same wording, different fact.
    assert not _quotes(_flat("TOTAL PAYABLE: $340. This replaces the earlier estimate of $260 entirely."), priced)
    assert not _quotes(_flat("TOTAL PAYABLE: $840. This replaces the earlier estimate of $250 entirely."), priced)

    # An unrelated sentence of similar length is still refused.
    assert not _quotes(_flat("the loading dock closes at 18:30 and equipment must be inside"), priced)


def test_an_idle_turn_routed_through_notify_is_not_shown_to_the_user():
    agent = live_agent()
    agent._in_turn = True
    agent._turn_focus = {"title": "Docs", "text": "Mutable defaults in a dataclass need default_factory."}
    for title, body in [("IDLE", "No actionable gap or question arises from this search."),
                        ("Nothing to report", "Nothing to report on this screen."),
                        ("Status", "No useful new point remains here.")]:
        assert agent._notify_tool(title, body).startswith("Not sent: that is an IDLE turn"), title
    assert agent.notify.call_count == 0


def test_the_same_point_cited_to_two_windows_is_still_a_repeat():
    """Attribution must not dilute the novelty check; it is not part of what the agent said."""
    agent = live_agent()
    agent._in_turn = True
    agent.clock = lambda: 1000.0
    agent._turn_focus = {"title": "Safari: dataclasses", "captured_at": 1000.0, "role": "foreground",
                         "text": "A mutable default in a dataclass field is shared between instances."}
    evidence = "mutable default in a dataclass field is shared"
    first = agent._notify_tool("Dataclass pitfall",
                               "Use default_factory: a mutable default is shared between instances.",
                               evidence=evidence)
    assert first == "Sent."
    agent._turn_focus = {"title": "Safari: trainer.py", "captured_at": 1000.0, "role": "foreground",
                         "text": "A mutable default in a dataclass field is shared between instances."}
    again = agent._notify_tool("Connection: dataclass pitfall",
                               "Use default_factory: a mutable default is shared between instances.",
                               evidence=evidence)
    assert again.startswith("Not sent: you already told the user this"), again


def test_already_quoted_lines_move_aside_so_one_window_yields_new_points():
    """A window is not exhausted after one notification; the unused part comes first."""
    agent = live_agent()
    window = dict(title="Docs", context_key="docs", captured_at=0.0, role="foreground",
                  text="The dock closes at 18:30.\nThe AV total is $340.\nMara holds the keys.")
    agent._used_passages = {}
    assert agent._unused_first(window) == window["text"]  # nothing used yet: unchanged

    agent._used_passages["docs"] = deque(["the dock closes at 18:30."])
    shown = agent._unused_first(window)
    assert shown.index("$340") < shown.index("18:30"), shown
    assert "already used" in shown
    # Nothing is hidden: a consequence needing the spent line can still be drawn.
    assert "18:30" in shown and "Mara holds the keys" in shown

    # Every line used: fall back to the plain text rather than showing an empty window.
    agent._used_passages["docs"] = deque(["the dock closes at 18:30.", "the av total is $340.",
                                          "mara holds the keys."])
    assert agent._unused_first(window) == window["text"]


def test_the_hud_can_turn_policy_enforcement_on_and_off(tmp_path):
    """The HUD writes control/policy.request; the agent picks it up between turns."""
    from core.control import Strategy
    agent = live_agent()
    agent.state_dir = tmp_path
    agent.trace = Mock()
    agent.enforce_policy = True
    agent._strategy = Strategy.PAUSE_WARM
    control = tmp_path / "control"
    control.mkdir()

    (control / "policy.request").write_text("off")
    agent._poll_policy_request()
    assert agent.enforce_policy is False
    # Turning it off must not leave the agent stuck in the paused strategy it backed off into.
    assert agent._strategy == Strategy.FULL_BURST
    assert not (control / "policy.request").exists(), "request should be consumed"

    (control / "policy.request").write_text("on")
    agent._poll_policy_request()
    assert agent.enforce_policy is True

    # Anything else is refused rather than guessed at, and leaves the setting alone.
    (control / "policy.request").write_text("maybe")
    agent._poll_policy_request()
    assert agent.enforce_policy is True


def test_a_policy_paused_agent_says_so_once_per_reason():
    """A paused agent used to be silent in the trace, looking exactly like a broken one."""
    from core.control import Strategy
    agent = live_agent()
    agent.trace = Mock()
    agent.with_llm = True
    agent._model_loaded = True
    agent._questions = []
    agent._context_reset_pending = None
    agent.enforce_policy = True
    agent._strategy = Strategy.PAUSE_WARM
    agent._last_policy_reason = "gpu=100%"
    agent._policy_pause_told = None
    agent._feed_inbox = Mock(return_value=True)

    agent.work()
    agent.work()
    paused = [c for c in agent.trace.call_args_list if c.args and c.args[0] == "policy_paused"]
    assert len(paused) == 1, f"should say it once per reason, said {len(paused)}"
    assert paused[0].kwargs["reason"] == "gpu=100%"

    agent._last_policy_reason = "memory=92%"
    agent.work()
    paused = [c for c in agent.trace.call_args_list if c.args and c.args[0] == "policy_paused"]
    assert len(paused) == 2, "a new reason is worth saying"
