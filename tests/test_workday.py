"""The simulated day used by the long run of the agent. No model is loaded here."""

import re

from experiments.agent.long import Clock, ScriptedScreen, timeline
from experiments.agent.workday import workday


def test_the_day_is_the_same_every_time_and_grows_with_its_scale():
    small, again, full = workday(0.12), workday(0.12), workday(1.0)
    assert [(e.at, e.app, e.text) for e in small.events] == [(e.at, e.app, e.text) for e in again.events]
    assert 200 < len(small.events) < 300 and 1300 < len(full.events) < 1500
    assert [m.name for m in small.moments] == [m.name for m in full.moments]  # the moments do not depend on the scale
    assert [e.at for e in full.events] == sorted(e.at for e in full.events)
    assert len({e.text for e in full.events}) > 0.95 * len(full.events)  # the filler does not repeat itself


def test_each_moment_has_room_for_a_notification_and_the_answer_is_not_on_screen():
    day = workday(0.12)
    kinds = [m.kind for m in day.moments]
    assert kinds.count("stuck") == 2 and kinds.count("looking") == 2 and kinds.count("remember") == 3 and "away" in kinds and "error" in kinds
    for before, after in zip(day.moments, day.moments[1:]):
        assert after.start - before.start >= 300.0  # further apart than the least time between two notifications
    for moment in day.moments:
        assert moment.end - moment.start >= 180.0 + 60.0  # long enough for the turn that follows a stop
        screens = [e.text for e in day.events if moment.start <= e.at < moment.end - 60.0]
        if moment.kind == "looking":  # where to look has to come from the model
            assert screens and not any(re.search(moment.expect, text, re.IGNORECASE) for text in screens), moment.name
        if moment.kind == "remember":  # what was said has to come from memory: none of it is on screen again
            said = ("--merge-radius 35", "Please use v4", "duplicate-station", "2:30", "4B-217")
            assert screens and not any(words in text for words in said for text in screens), moment.name


def test_what_the_user_hunts_for_was_on_screen_hours_earlier():
    day = workday(1.0)
    moments = {m.name: m for m in day.moments}
    for name, planted in (
        ("the merge radius Tomás gave", "--merge-radius 35"),
        ("which trips export to use", "Please use v4"),
        ("time and room of the review", "room 4B-217"),
    ):
        seen = [e.at for e in day.events if planted in e.text]
        assert seen and max(seen) < moments[name].start - 3 * 3600  # at full length, more than three hours before


def test_the_timeline_looks_at_a_still_screen_and_restarts_during_lunch():
    day = workday(0.12)
    steps = timeline(day)
    assert [at for at, *_ in steps] == sorted(at for at, *_ in steps)
    lunch = next(m for m in day.moments if m.kind == "away")
    idle = [at for at, kind, _ in steps if kind == "idle" and lunch.start < at < lunch.end]
    assert len(idle) > 50 and lunch.start < day.restart_at < lunch.end
    assert sum(kind == "question" for _, kind, _ in steps) == len(day.questions) == 7

    clock = Clock(1_800_000_000.0)
    screen = ScriptedScreen(clock)
    assert screen.observe() is None
    screen.show(day.events[0])
    first = screen.observe()
    assert not first.is_deduped and first.text == day.events[0].text and first.app_name == "Mail"
    clock.t += 240.0
    still = screen.observe()
    assert still.is_deduped and still.idle_seconds == 240.0 and still.text == ""
