"""A window whose title animates must still deduplicate."""

from __future__ import annotations

from tinyjarvis.env.dedup import ChangeDetector, stable_title

SPIN_A = "◐ Agent policies and KV window resizing"
SPIN_B = "◑ Agent policies and KV window resizing"

TERMINAL = """\
with Sinks and RoPE intact but 8K*512 freed only 185.6 MB on Qwen3.5-4B, because
(base) transformer git:(main) % git diff HEAD > transformerl altzhang-ARM.patch
zsh: no such file or directory: transformerlaltzhang-ARM.patch
the hybrid Gated DeltaNet layers leave a -65 MB fixed recurrent floor.
"""


def test_stable_title_strips_animated_decoration():
    assert stable_title(SPIN_A) == stable_title(SPIN_B)
    assert stable_title(SPIN_A) == "agent policies and kv window resizing"
    assert stable_title("(3) inbox") == stable_title("(12) inbox") == "inbox"
    assert stable_title(SPIN_A) != stable_title("◐ Something else entirely")


def _feed(det: ChangeDetector, title: str, text: str, ts: float, *, dhash="h1", skipped=False):
    return det.evaluate(
        window_id=1,
        context_key="iTerm",
        title=title,
        text=text,
        dhash=dhash,
        skipped_by_dhash=skipped,
        ts=ts,
    )


def test_static_terminal_under_a_spinning_title_is_deduped():
    det = ChangeDetector()
    first, _, _ = _feed(det, SPIN_A, TERMINAL, 0.0)
    assert first is False, "the first sighting of a window is always emitted"

    emitted = 0
    for i, title in enumerate([SPIN_B, SPIN_A, SPIN_B, SPIN_A, SPIN_B], start=1):
        is_dup, reason, _ = _feed(det, title, TERMINAL, float(i))
        if not is_dup:
            emitted += 1
        else:
            assert reason is not None and reason.startswith("text_similar")
    assert emitted == 0, f"{emitted} redundant re-reads of a static screen leaked through"


def test_identical_pixels_under_a_spinning_title_are_deduped():
    det = ChangeDetector()
    _feed(det, SPIN_A, TERMINAL, 0.0)
    is_dup, reason, delta = _feed(det, SPIN_B, TERMINAL, 1.0, skipped=True)
    assert is_dup is True and reason == "dhash_unchanged" and delta == ""


def test_real_new_content_in_the_same_window_still_gets_through():
    det = ChangeDetector()
    _feed(det, SPIN_A, TERMINAL, 0.0)
    changed = TERMINAL + "\n% uv run pytest -q\n31 passed in 4.88s\n"
    is_dup, reason, delta = _feed(det, SPIN_B, changed, 1.0)
    assert is_dup is False, "the fix must not suppress genuinely new screen content"
    assert "31 passed" in delta and "git diff HEAD" not in delta, (
        "only the newly appeared lines belong in the delta"
    )


def test_switching_to_a_different_window_is_never_deduped():
    det = ChangeDetector()
    _feed(det, SPIN_A, TERMINAL, 0.0)
    is_dup, _, _ = det.evaluate(
        window_id=1,
        context_key="Messages",
        title="anna",
        text=TERMINAL,
        dhash="h2",
        skipped_by_dhash=False,
        ts=1.0,
    )
    assert is_dup is False


OBSERVED_PREFIXES = [
    "\u25d0 ", "\u25d1 ", "\u2733 ",
    "\u280b ", "\u280f ", "\u2826 ", "\u2827 ",
    "\u2834 ", "\u2838 ", "\u2839 ", "\u283c ",
    "[ ! ] ", "[ . ] ",
]


def test_every_prefix_seen_in_the_wild_collapses_to_one_title():
    base = "Improve debug monitoring and panels | mac-streaming-agent"
    stable = {stable_title(p + base) for p in OBSERVED_PREFIXES} | {stable_title(base)}
    assert len(stable) == 1, f"these prefixes still read as different windows: {sorted(stable)}"


def test_punctuation_that_is_part_of_the_title_is_kept():
    assert stable_title("./scripts/run-adaptive.sh") == "./scripts/run-adaptive.sh"
    assert stable_title("~/Projects/mac-streaming-agent") == "~/projects/mac-streaming-agent"
