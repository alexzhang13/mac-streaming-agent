"""The always-on TinyJarvis agent loop.

One thread does everything, in this order, every `sensor_interval_s`:

  1. `tick()`: sample the sensors, let the policy pick a strategy, observe the screen when
     due, and write the HUD state file. New observations go to the memory folder's log (the
     environment does that) and into an inbox for the model.
  2. `work()`: if a model is loaded and the strategy lets it run, feed the inbox into the
     stream, then answer a waiting question or, when it is time, take a background turn.

A turn is the model writing, calling tools, reading the results, and writing again. While
it writes, `_pace` runs after every token: it keeps ticking, sleeps to hold the strategy's
duty cycle, waits while the strategy says pause, and stops the turn if the policy unloads
the model or the user asks something.

A background turn is taken back out of the stream when it ends, so the model's view holds what
was on the screen and what the user asked, and none of its own background work. What that work
leaves is in the folder, and the next background turn opens with the notes as they stand.

Between restarts the model's view is kept in a KV cache file (`kv.safetensors`) and
everything else it knows is in the memory folder.

By default nothing is loaded (`with_llm=False`): real sensors, real screen observations,
real strategy routing, and no model in RAM.
"""

from __future__ import annotations

import gc
import difflib
import hashlib
import json
import os
import re
import sys
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable

from core.agent.environment import AgentEnvironment, EnvSnapshot
from core.control import Strategy, get_spec

DEFAULT_HUD_STATE_PATH = Path.home() / ".tinyjarvis" / "hud_state.json"
DEFAULT_BUDGET = 16384  # tokens in the sliding window (user, 2026-11-29)
MAX_INBOX = 40  # observations held for the model while it cannot run; older ones stay in the log
ON_SCREEN_S = 600.0  # what was on the screen this recently is something the user can see, not something remembered
SAME_NOTIFICATION = 0.6  # a notification sharing this share of its words with one sent today is the same one again
# Word overlap alone misses a reworded repeat. Measured 2026-12-03 on the real app: 7 notifications
# in 194 s carried only 2 facts -- "loaded by 18:30" three times and "SWSH ends Dec 18th" three
# times -- each reworded enough to stay under 0.6. A notification that introduces no number, time
# or date the user has not already been told, and still talks about the same thing, is a repeat.
SAME_FACTS = 0.35
_FACTS = re.compile(r"\b\d{1,2}:\d{2}\b|\b\d+(?:\.\d+)?\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s*\d*\b")


def _facts(text: str) -> set[str]:
    """The numbers, times and dates in a notification: what it actually tells the user."""
    return {m.group(0).strip().lower() for m in _FACTS.finditer(text)}
# A background turn gives way to a waiting observation this soon when the user has moved to a
# different window: whatever it is writing is about a screen they have left.
YIELD_S = 2.0
# While they are still on the same window it keeps going for this long instead (model-work
# seconds under adaptive enforcement; wall seconds otherwise). Measured
# 2026-12-02: the model needs ~5.3 s to its first output, so yielding at 2 s to every update of
# the screen it is already describing threw away 72% of turns and finished only 36%.
SAME_SCREEN_YIELD_S = 15.0
# In live commentary the repeat check runs over this window rather than the whole day, so the
# agent may return to a topic later but cannot say the same thing three times in a minute.
# Measured 2026-12-02: with the check off entirely, 5 of 8 notifications in a 3-minute run were
# repeats.
CHATTY_REPEAT_S = 180.0
# How many windows' latest observations a chatty turn carries. Measured 2026-12-03: 4 of them at
# up to 2500 chars each is ~2500 tokens, ~4 s of prefill at the 600-700 tok/s this Mac does, and
# prefill was 95% of a turn. Two keeps the newest screen plus the one before it for contrast,
# which is what the prompt actually reasons over.
COALESCE_WINDOWS = 2
# macOS shows `loginwindow` as the frontmost app while the screen is locked or the screensaver is
# up. ScreenCaptureKit cannot capture it, so every observation comes back title-only with no text.
# Measured 2026-12-03: a 222 s run against a locked screen spent 47 ticks and 76 model generations
# producing nothing, because the evidence gate correctly refused notifications with no evidence.
LOCK_SCREEN_BUNDLE = "com.apple.loginwindow"
MIN_QUOTE_CHARS = 12
# The per-turn tick message used to carry its whole instruction block: 472 of its 618 tokens were
# fixed text, re-fed every single turn. Measured 2026-12-02 on this M4 Pro, prefill runs at
# ~675 tok/s, so that was ~0.7 s of every 2.37 s turn spent re-sending words that never change.
# The blocks now live in the system prompt, which is fed once into the sink, and the tick message
# names the one to follow.
TURN_MODES = {"tick_chatty": "live", "tick_new": "new", "tick_stalled": "stalled"}

# A notification worded like this says that something was found in memory, and has to quote where.
# Pure narration: the user is looking at their own screen, so telling them what is on it is
# the one thing that is never worth an interruption. Measured 2026-12-03 on the real app: all 8
# notifications in a 195 s run were of this shape ("Tests passed: 6 in 0.02s", "You're in the MIT
# laude-residency Slack channel"), because the prompt alone did not stop it.
_NARRATES_THE_SCREEN = re.compile(
    r"^\W*(?:"
    r"you(?:'re| are)\s+(?:in|on|at|viewing|looking|browsing|working|editing|reading|debugging)\b"
    r"|the\s+(?:screen|window|page|user|terminal|output|log)\b"
    r"|(?:this|it)\s+(?:is|shows|appears)\b"
    r"|(?:tests?|the\s+test)\s+(?:passed|failed|results?)\b"
    r"|(?:currently|now)\s+(?:viewing|showing|running)\b"
    r"|\w+\s+is\s+(?:now\s+)?(?:running|launching|open)\b"
    r")",
    re.IGNORECASE,
)

_DECLINES_TO_SAY = re.compile(
    r"^\W*IDLE\b"
    r"|\bno (?:actionable|useful|new|further)\s+\w+(?:\s+\w+)?\s+(?:arises|remains|is available|to report|found)"
    r"|^\W*(?:nothing (?:to report|new|further)|no notification needed)\b",
    re.IGNORECASE,
)

_CLAIMS_A_FIND = re.compile(
    r"\b(are you looking for|you were looking for|it was in|was in (your|the)|i found|found (it|in|this|that)|"
    r"earlier today|this morning|yesterday|you (wrote|saw|noted|read) )|^[^\n]*\bfound\b",
    re.IGNORECASE,
)


def _turn_modes_block() -> str:
    """The tick instruction blocks, for the system prompt, so a turn does not re-feed them."""
    from core.prompts import load_prompt

    parts = ["## Turn modes",
             "",
             "Every [TICK ...] message names one mode. Follow that mode's instructions, and ignore",
             "the other modes entirely.",
             ""]
    for steps, mode in TURN_MODES.items():
        parts += [f"### MODE {mode}", "", ("Follow the live instructions in the current tick." if steps == "tick_chatty" else load_prompt(steps).strip()), ""]
    return "\n".join(parts)


def _flat(text: str) -> str:
    """Text with quote marks, markup and line breaks taken out, for comparing a quote with its source."""
    return re.sub(r"[\s`\"'“”‘’*]+", " ", text).strip().lower()


_OBS_HEADER = re.compile(r"^\[OBS [^\]]*\] *(.*)$", re.MULTILINE)


NEAR_VERBATIM = 0.82  # similarity at which a quote is the same sentence, read through OCR noise


def _quotes(cited: str, source: str) -> bool:
    """True when `cited` is in `source`, allowing for the capture pipeline's own OCR damage.

    Screen text arrives through OCR, which drops and invents characters mid-sentence: the captured
    form of one line was "for code2tutorial j core abstractions, simplified code examples," where
    the model, reading the same pixels, quoted the clean sentence without the stray "j". Requiring
    exact containment punishes the model for being right about text our capture got wrong.
    Measured 2026-12-03 over a 379 s run: of 29 quotes refused as absent, 19 were this, sitting at
    0.80-0.90 similarity to a real captured passage.

    Every digit run in the quote must still appear in the matched span, so a time, date, price or
    count can never drift: those are the facts a wrong notification would actually mislead on.
    """
    if cited in source:
        return True
    size = len(cited)
    if size < 20 or len(source) < size:
        return False
    numbers = re.findall(r"\d+", cited)
    step = max(1, size // 3)
    for start in range(0, len(source) - size + step, step):
        window = source[start:start + int(size * 1.3)]
        matcher = difflib.SequenceMatcher(None, cited, window)
        if matcher.quick_ratio() < NEAR_VERBATIM:
            continue
        if matcher.ratio() >= NEAR_VERBATIM and all(n in window for n in numbers):
            return True
    return False


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]{4,}", text.lower()))


@dataclass(frozen=True)
class Notification:
    id: str
    title: str
    body: str
    ts: float
    search_hint: str | None = None


class _Stop(BaseException):
    """Raised between tokens to end a turn early. Not an Exception, so tool code cannot swallow it."""


def write_hud_state_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically replace hud_state.json so the Swift HUD never reads a partial write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class TinyJarvisAgent:
    """Bridges AgentEnvironment, AdaptivePolicy, the StreamingLLM with its tools, and the HUD."""

    def __init__(
        self,
        env: AgentEnvironment,
        *,
        debug: bool = False,
        with_llm: bool = False,
        with_vision: bool = False,
        with_repl: bool = True,
        vision_latest: int = 0,
        vision_max_pixels: int = 245_760,
        model_repo: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
        hud_state_path: Path = DEFAULT_HUD_STATE_PATH,
        sensor_interval_s: float = 0.5,
        state_dir: Path | None = None,
        budget: int = DEFAULT_BUDGET,
        kv_mode: str = "bf16",
        sampler: Any = None,
        think_interval_s: float = 0.0,
        chatty: bool = True,
        notify_interval_s: float = 5.0,
        kv_save_interval_s: float = 300.0,
        # A window older than this is discarded rather than restored: see StreamingLLM.restore.
        kv_max_age_s: float = 900.0,
        window_id: int | None = None,
        enforce_policy: bool = False,
        no_backoff: bool = False,
        review_notifications: bool = False,
        ground_notifications: bool = False,
        recall_observations: bool = False,
        llm: tuple[Any, Any] | None = None,
        stall_s: float = 90.0,
        clock: Callable[[], float] | None = None,
        context_dir: str | Path | None = None,
        max_subagent_parallel: int | None = None,
        kv_pool_policy: str = "auto",
        kv_pool_mb: float | None = None,
    ) -> None:
        self.env = env
        self._hud_cpu_sample = (time.monotonic(), time.process_time())
        self._last_sensing_error: str | None = None
        self.debug = debug
        self.with_llm = with_llm
        self.with_vision = with_vision
        self.with_repl = with_repl
        self.vision_latest = max(0, int(vision_latest))
        self.vision_max_pixels = int(vision_max_pixels)
        self.model_repo = model_repo
        self.hud_state_path = hud_state_path
        self.sensor_interval_s = sensor_interval_s
        self.state_dir = Path(state_dir) if state_dir is not None else hud_state_path.parent
        self.budget = budget
        self.kv_mode = kv_mode
        self.sampler = sampler
        self.stats: dict[str, Any] = {
            "main_decode_tokens": 0,
            "main_decode_s": 0.0,
            "sub_decode_tokens": 0,
            "sub_decode_s": 0.0,
            "sub_calls": 0,
            "tool_calls": 0,
            "kv_pool_events": [],
        }
        self.think_interval_s = think_interval_s  # start-to-start background interval
        # Live mode considers distinct useful details on repeated turns. It does not
        # guarantee an emission: repetition, unsupported evidence and narration are refused.
        self.chatty = chatty
        self.notify_interval_s = notify_interval_s  # live update target; selective-mode cooldown
        self.kv_save_interval_s = kv_save_interval_s
        self.kv_max_age_s = kv_max_age_s
        self.window_id = window_id  # observe only this window; None is whichever is frontmost
        self.enforce_policy = enforce_policy  # False: the strategy is computed and shown, and not acted on
        self.stall_s = stall_s  # an unchanged screen for this long gets one background turn; 0 for never
        # The time of day, for stamps and for the think, notify and stall intervals. A simulated day passes its own.
        self.clock = clock or time.time
        self.context_dir = Path(context_dir).resolve() if context_dir is not None else None
        self.max_subagent_parallel = max_subagent_parallel
        from core.harness.pool import GlobalKVPool

        self._kv_pool = GlobalKVPool(
            policy=kv_pool_policy,
            pool_mb=kv_pool_mb,
            spill_dir=self.state_dir / "spill",
        )
        self.memory = env.memory
        if with_llm and self.memory is None:
            raise ValueError("an agent with a model needs AgentEnvironment(memory=MemoryFolder(...))")
        if self.with_vision and self.vision_latest > 0 and self.env.enable_screen:
            self.env.save_images = True

        self.index = self.tools = None
        if self.memory is not None:
            from core.agent.tools import Toolbox
            from core.memory import FolderIndex

            self.index = FolderIndex(self.memory, self.state_dir / "memory.index.db")
            self.tools = Toolbox(
                self.memory,
                self.index,
                self._notify_tool,
                self._subagent,
                vision_enabled=self.with_vision,
                repl_enabled=self.with_repl,
                subagents=self._subagents,
                context_dir=str(self.context_dir) if self.context_dir is not None else None,
            )

        self._llm = llm  # a (model, tokenizer) already in RAM, used in place of loading one
        self._model: Any = None
        self._tokenizer: Any = None
        self._stream: Any = None
        self._model_loaded = False
        self._strategy = Strategy.FULL_BURST
        self._shrunk = False
        self._in_turn = False
        self._boost = False  # the user is waiting: do not throttle
        self._must_unload = False
        self._inbox: deque[str] = deque(maxlen=MAX_INBOX)
        self._recent_screenshots: deque[tuple[str, str]] = deque(maxlen=max(16, self.vision_latest * 4))
        self._fed_screenshots: set[str] = set()
        self._unseen = 0  # observations fed since the last background turn
        self._questions: deque[tuple[str, str]] = deque()
        self.answers: dict[str, str] = {}
        self.events: deque[dict[str, Any]] = deque(maxlen=5000)
        self._notification_history: deque[dict[str, Any]] = deque(maxlen=32)

        self._last_tok_s: float | None = None
        self._last_tok_ms: float | None = None
        self._best_tok_ms: float | None = None
        self._steps = 0
        self._step_started: float | None = None
        self._ran = False  # the model has run since the last sensor sample
        self._last_tick = 0.0
        self._last_screen_t = 0.0
        self._last_think = 0.0
        self._last_policy_reason = "starting"
        self._policy_pause_told: str | None = None
        self._last_notified = 0.0
        self._background_started: float | None = None
        self._run_deadline: float | None = None
        self._last_saved = time.monotonic()
        self._last_obs_summary = ""
        self._latest_full_observation = ""
        self._grounding_cache: dict[str, str] = {}
        self.recall_observations = recall_observations
        self.ground_notifications = ground_notifications
        self.review_notifications = review_notifications
        self.no_backoff = bool(no_backoff)  # --full-blast: speak on every screen change, hold nothing back
        self._recent_sent: deque[tuple[float, str, str]] = deque(maxlen=32)  # (sent at, title, body)
        self._screen_sig: str | None = None  # what is physically on the screen right now
        self._sig_when_last_sent: str | None = None  # ...and what was, when it last said something
        self._latest_context_key: str | None = None  # the window the newest observation came from
        self._turn_context_key: str | None = None  # ...and the one the running turn is writing about
        self._last_obs_at = 0.0  # when the screen last changed, on `clock`
        self._idle_s = 0.0  # seconds since the user's last input, as the newest observation reported it
        self._stall_told = True  # the model has had its turn about the current unchanged stretch
        self._live_evidence: dict[int, dict[str, Any]] = {}
        # passages already quoted, per window, so the next turn is offered what is left
        self._used_passages: dict[str, deque] = {}
        self._focus_cursor = 0
        self._sent_by_focus: dict[str, deque[tuple[str, str]]] = {}
        self._turn_focus: dict[str, Any] | None = None
        self._on_screen: deque[tuple[float, str]] = deque(maxlen=60)  # recent observations: (time on `clock`, text)
        self._activity = ""
        self._notification: Notification | None = None
        self._running = False
        self._context_reset_pending: str | None = None
        self._context_reset_id: str | None = None
        self._context_reset_error: str | None = None
        self._context_needs_observation = False

    # ---- what the user sees and asks ----

    def notify(self, title: str, body: str, *, search_hint: str | None = None, source_evidence: dict[str, Any] | None = None) -> Notification:
        """Emit a compact notification shown in the top-right TinyJarvis HUD pill."""
        self._notification = Notification(
            id=uuid.uuid4().hex[:8],
            title=title,
            body=body,
            ts=time.time(),
            search_hint=search_hint,
        )
        self._last_notified = self.clock()
        # Save exactly what was delivered with source evidence, even outside debug mode.
        evidence = [{"captured_at": at, "text": text[:2600]} for at, text in list(self._on_screen)[-3:]]
        if source_evidence is not None:
            evidence.insert(0, {"captured_at": source_evidence["captured_at"],
                                "text": f"[{source_evidence.get('role', 'earlier')}] {source_evidence['title']}\n{source_evidence['text']}"})
        record = {**asdict(self._notification), "evidence": evidence,
                  "source_evidence": source_evidence,
                  "focus_evidence": getattr(self, "_turn_focus", None)}
        self._notification_history.append(record)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with (self.state_dir / "notifications.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.trace("notify", **record)
        return self._notification

    def _maybe_live_notification(self) -> None:
        """A source-labelled screen update when model commentary has not arrived in time.

        Runs on the existing sensor tick, including during decode; does not run a second model.
        This is a best-effort cadence, not a realtime deadline across blocking OS/tool calls.
        """
        # Off by default: with no model this path can only restate what is on the screen, and a
        # notification that does that is worse than none. TINYJARVIS_LIVE_NARRATION=1 brings it
        # back for demos where a guaranteed cadence matters more than the content.
        if os.environ.get("TINYJARVIS_LIVE_NARRATION", "0") != "1":
            return
        if not self.with_llm or not self.chatty or self._boost or not self._on_screen:
            return
        now = self.clock()
        if self._last_notified and now - self._last_notified < self.notify_interval_s:
            return
        observed_at, text = self._on_screen[-1]
        excerpt = " ".join(text.split())[:220]
        if not excerpt:
            return
        age = max(0, now - observed_at)
        body = f"Last screen change {age:.0f}s ago: {excerpt}"
        self.notify("Live screen · captured text", body)
        self._last_notified = now
        self.memory.record_sent(f"## {self._stamp('%H:%M')} notification: Live screen · captured text\n{body}", now)

    def clear_notification(self) -> None:
        self._notification = None

    def ask(self, question: str) -> str:
        """Queue a question for the running loop. The answer appears in `answers` under the returned id."""
        qid = uuid.uuid4().hex[:8]
        self._questions.append((qid, question))
        return qid

    def remember_screenshot(self, path: str | Path, label: str = "") -> None:
        """Record a stored screenshot in the bounded latest-N buffer."""
        p = str(Path(path).expanduser().resolve())
        self._recent_screenshots.append((p, label))

    def _latest_screenshot_paths(self, *, only_unseen: bool = False) -> list[str]:
        """Return up to `vision_latest` existing screenshots in chronological order (oldest -> newest)."""
        if not self.with_vision or self.vision_latest <= 0:
            return []
        if self._stream is None or not self._stream.has_vision:
            return []
        picked: list[str] = []
        seen_in_batch: set[str] = set()
        for path, _ in reversed(self._recent_screenshots):
            if path in seen_in_batch:
                continue
            if only_unseen and path in self._fed_screenshots:
                continue
            if not Path(path).is_file():
                continue
            picked.append(path)
            seen_in_batch.add(path)
            if len(picked) >= self.vision_latest:
                break
        picked.reverse()
        self._fed_screenshots.update(picked)
        if len(self._fed_screenshots) > 512:
            keep = {p for p, _ in self._recent_screenshots}
            self._fed_screenshots &= keep
        return picked

    def query(self, question: str, *, images: list[Any] | None = None) -> str:
        """Answer a question now, on the calling thread, which has to be the loop's thread.

        The user is waiting, so this loads the model if it is not loaded and runs unthrottled.
        Only an unload forced by memory pressure stops it.
        """
        if not self.with_llm:
            return "(no model: start the agent with a model to ask it questions)"
        self._boost = True
        try:
            self._ensure_llm_loaded()
            answer, stopped = "", True
            if self._feed_inbox():
                turn_images = list(images) if images is not None else self._latest_screenshot_paths(only_unseen=False)
                answer, stopped = self._turn(
                    f"[ASK {self._stamp('%Y-%m-%d %H:%M')}] {question.strip()}",
                    "ask",
                    images=turn_images or None,
                )
        finally:
            self._boost = False
        if stopped:
            answer = (answer + "\n" if answer else "") + "(Stopped before finishing: the model was unloaded to free memory.)"
        self.memory.record_sent(f"## {self._stamp('%H:%M')} question\nQ: {question.strip()}\nA: {answer}", self.clock())
        self.notify("Answer", answer[:280])
        return answer

    # ---- the model ----

    def _ensure_llm_loaded(self) -> None:
        if not self.with_llm or self._model_loaded:
            return
        import mlx.core as mx

        from core.agent.tools import tools_for
        from core.harness.streaming import StreamingLLM
        from core.memory import TokenEmbedder
        from core.prompts import load_prompt
        from core.runtime.loading import load_model

        started = time.monotonic()
        self._model, self._tokenizer = self._llm or load_model(self.model_repo, with_vision=self.with_vision)
        from mlx.utils import tree_flatten
        self._model_weight_gib = sum(a.nbytes for _, a in tree_flatten(self._model.parameters())) / 1024**3
        has_vision = self.with_vision and getattr(self._model, "vision_tower", None) is not None
        if self.tools is not None:
            self.tools.vision_enabled = has_vision
        layout = load_prompt("memory_layout").partition("\n\n")[2]  # without its title
        prompt = load_prompt("agent").replace("{memory_layout}", layout)
        prompt += "\n\n" + _turn_modes_block()
        self._stream = StreamingLLM(
            self._model,
            self._tokenizer,
            prompt,
            budget=self.budget,
            tools=tools_for(with_vision=has_vision, with_repl=self.with_repl),
            vision=getattr(self._model, "vision_tower", None) if has_vision else None,
            vision_max_pixels=self.vision_max_pixels,
            kv_mode=self.kv_mode,
            sampler=self.sampler,
        )
        how = self._stream.restore(self.kv_path, tag=self.model_repo, max_age_s=self.kv_max_age_s)
        self._stream.pace = self._pace
        mx.set_cache_limit(256 * 1024 * 1024)
        self.index.embedder = TokenEmbedder(self._model, self._tokenizer, tag=self.model_repo.rpartition("/")[2])
        self._model_loaded = True
        self._best_tok_ms, self._steps = None, 0
        self.trace(
            "loaded", stream=how, context=self._stream.context, sink=len(self._stream.sink),
            budget=self.budget, vision=has_vision, vision_latest=self.vision_latest,
            seconds=round(time.monotonic() - started, 2),
        )  # fmt: skip

    def _unload(self) -> None:
        """Save the stream's KV cache, then give the model's memory back."""
        import mlx.core as mx

        self._must_unload = False
        if not self._model_loaded:
            return
        self.save_stream()
        self.index.embedder = None
        self._stream = self._model = self._tokenizer = None
        self._model_loaded = False
        self._last_tok_s = self._last_tok_ms = None
        gc.collect()
        mx.clear_cache()
        self.trace("unloaded")

    def system_prompt(self) -> str:
        """What is in the sink: the agent prompt plus every turn mode's instructions."""
        from core.prompts import load_prompt

        layout = load_prompt("memory_layout").partition("\n\n")[2]
        return load_prompt("agent").replace("{memory_layout}", layout) + "\n\n" + _turn_modes_block()

    @property
    def kv_path(self) -> Path:
        return self.state_dir / "kv.safetensors"

    def save_stream(self) -> None:
        """Write the KV cache to disk: the sink (system prompt and tools) and the current window."""
        if self._stream is None or self._stream.context == 0:
            return
        started = time.monotonic()
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._stream.save(self.kv_path, tag=self.model_repo)
        self._last_saved = time.monotonic()
        self.trace(
            "saved", context=self._stream.context, mb=round(self.kv_path.stat().st_size / 1e6, 1),
            seconds=round(self._last_saved - started, 2),
        )  # fmt: skip

    def _poll_context_reset(self) -> None:
        request = self.state_dir / "control" / "reset-context.request"
        if not request.is_file():
            return
        try:
            request_id = str(uuid.UUID(request.read_text().strip()))
            request.unlink()
            self._context_reset_pending = request_id
        except (OSError, ValueError) as error:
            self.trace("context_reset_request_error", error=str(error))

    def _poll_policy_request(self) -> None:
        """Turn the resource policy on or off at runtime, from the HUD's toggle.

        `control/policy.request` holds "on" or "off". Off is what `--full-blast` and
        `--ignore-policy` do at launch: the strategy is still computed and reported, so the HUD
        keeps showing what the policy WOULD do, and only enforcement stops.
        """
        request = self.state_dir / "control" / "policy.request"
        if not request.is_file():
            return
        try:
            wanted = request.read_text().strip().lower()
            request.unlink()
        except OSError as error:
            self.trace("policy_request_error", error=str(error))
            return
        if wanted not in {"on", "off"}:
            self.trace("policy_request_error", error=f"expected on/off, got {wanted!r}")
            return
        enforce = wanted == "on"
        if enforce == self.enforce_policy:
            return
        self.enforce_policy = enforce
        if not enforce:
            # Enforcement off means the agent runs at full speed again immediately, rather than
            # waiting for the policy to climb back out of a paused strategy.
            self._strategy = Strategy.FULL_BURST
        self._policy_pause_told = None
        self.trace("policy_enforcement", enforced=enforce, running=self._strategy.short_code)

    def _reset_context(self) -> None:
        """Reset between turns so an in-flight rollback cannot restore the old state."""
        request_id = self._context_reset_pending
        self._context_reset_pending = None
        try:
            reset_capture = getattr(getattr(self, "env", None), "reset_capture", None)
            if callable(reset_capture):
                reset_capture()
            if self._stream is not None:
                self._stream.reset()  # clears KV, recurrent state, token history and speculation
            # Do not restore pre-reset context on the next load, even if currently unloaded.
            self.kv_path.unlink(missing_ok=True)
            self._inbox.clear()
            self._unseen = 0
            self._latest_full_observation = ""
            self._on_screen.clear()
            self._live_evidence.clear()
            getattr(self, "_grounding_cache", {}).clear()
            self._turn_focus = None
            self._focus_cursor = 0
            self._last_obs_summary = ""
            self._latest_context_key = self._turn_context_key = None
            self._screen_sig = self._sig_when_last_sent = None
            self._recent_screenshots.clear()
            self._fed_screenshots.clear()
            if self.tools is not None:
                self.tools.found.clear()
            self._shrunk = False
            self._last_think = 0.0
            self._stall_told = True
            self._context_needs_observation = True
            self._last_tok_s = self._last_tok_ms = None
            self._context_reset_error = None
            self.trace("context_reset", request_id=request_id)
        except Exception as error:
            self._context_reset_error = str(error)
            self.trace("context_reset_error", error=str(error))
        self._context_reset_id = request_id

    def _enact_runtime_strategy(self, strategy: Strategy) -> None:
        """Apply the discrete StrategySpec knobs to MLX / StreamingLLM when loaded."""
        if not self.with_llm or not self._model_loaded:
            return
        import mlx.core as mx

        spec = get_spec(strategy)
        mx.set_cache_limit(spec.mlx_cache_limit_mb * 1024 * 1024)

        if spec.clear_mlx_cache:
            mx.clear_cache()

        if spec.shrink_kv_to is not None and self._stream is not None:
            before = self._stream.context
            # The sink (prompt and tools) is never evicted, so the trim is counted in history kept after it.
            keep = min(self.budget, len(self._stream.sink) + spec.shrink_kv_to)
            for c in self._stream.windows:
                if c.size > keep and c.offset > keep:
                    c.size = keep
                    c.evict_for_space(0)
                    self._shrunk = True
            mx.eval([c.state for c in self._stream.cache])
            mx.clear_cache()
            if self._stream.context < before:
                self.trace("trimmed", was=before, now=self._stream.context, sink=len(self._stream.sink))
        elif self._shrunk and strategy <= Strategy.ECO_CRUISE and self._stream is not None:
            for c in self._stream.windows:  # the pressure is over: let the window grow back to its budget
                c.size = self.budget
            self._shrunk = False

        if spec.unload_model:
            if self._in_turn:
                self._must_unload = True  # _pace stops the turn, and the turn unloads once it has closed
            else:
                self._unload()

    def _pace(self, tokens: int) -> None:
        """Runs after every model step. Keeps the loop alive and the agent out of the user's way."""
        now = time.monotonic()
        if getattr(self, "_background_active_s", None) is not None and self._step_started is not None:
            # Count model work, excluding duty-cycle sleeps and policy pauses. A wall-clock
            # deadline otherwise cancels low-duty turns before they can compose a reply.
            self._background_active_s += max(0.0, now - self._step_started)
        self._ran = True
        if tokens == 1 and self._step_started is not None:
            ms = (now - self._step_started) * 1000.0
            self._last_tok_ms = ms if self._last_tok_ms is None else 0.9 * self._last_tok_ms + 0.1 * ms
            self._last_tok_s = round(1000.0 / max(self._last_tok_ms, 0.1), 1)
            self._steps += 1
            if self._steps >= 32 and (self._best_tok_ms is None or self._last_tok_ms < self._best_tok_ms):
                self._best_tok_ms = self._last_tok_ms  # the fastest it has run here is what "alone" looks like
                self.env.policy.calibrate_solo_token_ms(self._best_tok_ms)
        if now - self._last_tick >= self.sensor_interval_s:
            self.tick()
        self._check_stop()
        if not self._boost:
            duty = get_spec(self._strategy).duty_cycle
            while duty <= 0.0:  # paused: the weights and the KV cache stay where they are
                time.sleep(self.sensor_interval_s)
                self.tick()
                self._check_stop()
                duty = get_spec(self._strategy).duty_cycle
            if duty < 1.0:  # rest in proportion to the time the step took
                time.sleep(min(2.0, (now - (self._step_started or now)) * (1 - duty) / duty))
        self._step_started = time.monotonic()

    def _should_yield_to_inbox(self, started: float | None) -> bool:
        """Whether waiting observations should take this background turn away from what it is doing.

        Two callers, one rule. `started` is the turn's start time while it is writing; None at a
        tool boundary, where the model has already composed something and only a screen it can no
        longer be about is worth throwing that away for.

        Adaptive same-window turns use model-work time so pacing and resource pauses do not
        consume their opportunity to finish. Different-window freshness still uses wall time.

        Nothing interrupts a turn under --full-blast: the user asked for a notification per screen
        change, and with a 0.5 s poll the inbox is never empty by the time the model has finished
        writing, so a check here discarded almost every notification just before it was sent --
        measured 2026-12-02: 34 replies written, 6 sent, 21 turns lost at this boundary.
        """
        if self._boost or not self._inbox or getattr(self, "no_backoff", False):
            return False
        latest = getattr(self, "_latest_context_key", None)
        same_screen = latest is not None and latest == getattr(self, "_turn_context_key", None)
        if started is None:
            return not same_screen
        if same_screen and getattr(self, "enforce_policy", False):
            active_s = getattr(self, "_background_active_s", None)
            if active_s is not None:
                return active_s >= SAME_SCREEN_YIELD_S
        return time.monotonic() - started >= (SAME_SCREEN_YIELD_S if same_screen else YIELD_S)

    def _check_stop(self) -> None:
        if getattr(self, "_run_deadline", None) is not None and time.monotonic() >= self._run_deadline:
            raise _Stop("duration")
        # Finish/rollback before ingesting, rather than feeding observations into a turn
        # whose rollback would discard them. Bound background ownership when updates wait.
        started = getattr(self, "_background_started", None)
        if started is not None and self._should_yield_to_inbox(started):
            raise _Stop("new observations")
        if self._context_reset_pending and not self._boost:
            raise _Stop("context reset")
        if self._must_unload:
            raise _Stop("unload")
        if self._questions and not self._boost:
            raise _Stop("question")  # the user comes before background work

    def _feed_inbox(self) -> bool:
        """Feed the waiting observations into the stream. False if it was stopped before the end."""
        self._in_turn, self._step_started = True, None
        try:
            if self.chatty and len(self._inbox) > 1:
                latest_by_window = {}
                for item in self._inbox:
                    header = item.splitlines()[0].split("]", 1)[-1] if item.startswith("[OBS ") else "unknown"
                    latest_by_window.pop(header, None)
                    latest_by_window[header] = item
                kept = list(latest_by_window.values())[-COALESCE_WINDOWS:]
                skipped = len(self._inbox) - len(kept)
                self._inbox.clear()
                self._inbox.extend(kept[:-1] + [self._latest_full_observation or kept[-1]])
                self.trace("observations_coalesced", skipped=skipped)
            # Feed only what was waiting when this call began. The observer thread keeps appending
            # while prefill runs, and an observation is ~650 tokens against ~700 tok/s of prefill,
            # so a plain `while self._inbox` drain is refilled faster than it empties and never
            # returns. Measured 2026-12-03: that starved the model tick for 47 s while ~34
            # observations (~22 K tokens) were fed, which is the single largest cadence gap in the
            # run. Anything that arrives mid-drain waits for the next call, where coalescing
            # collapses it to the newest window instead of replaying every frame.
            pending = len(self._inbox)
            while self._inbox and pending > 0:
                pending -= 1
                self._unseen += 1
                self._stream.feed(self._inbox.popleft())  # a stopped feed still completes its turn
        except _Stop as stop:
            self.trace("stopped", why=str(stop))
            return False
        finally:
            self._in_turn = False
            if self._must_unload:
                self._unload()
        return True

    def _turn(
        self,
        prompt: str,
        kind: str,
        max_steps: int = 6,
        max_tokens: int = 500,
        *,
        images: list[Any] | None = None,
    ) -> tuple[str, bool]:
        """One turn: the model writes, its tool calls run, it reads the results, until it stops calling.

        Returns what it said in words on its last step, and whether the turn was stopped early.
        """
        from core.agent.tools import parse_calls, spoken

        said, self._in_turn, self._step_started = "", True, None
        self.trace(kind, prompt=prompt, images=len(images) if images else 0)
        mark = self._stream.mark() if kind == "tick" else None
        self.tools.found.clear()  # a quote in a notification has to come from a search made on this turn
        try:
            self._stream.feed(prompt, images=images)
            for _ in range(max_steps):
                self._activity = f"{kind}: writing"
                t_gen0 = time.perf_counter()
                tok_before = len(self._stream.tokens) + len(self._stream.pending) + len(self._stream.opener)
                text = "".join(self._stream.respond(max_tokens))
                self.stats["main_decode_s"] += time.perf_counter() - t_gen0
                self.stats["main_decode_tokens"] += max(0, len(self._stream.tokens) - tok_before)
                said = spoken(text)
                self.trace("says", text=text)
                calls = parse_calls(text)
                if not calls:
                    break
                results, sent_body = [], None
                for name, args in calls:
                    if kind == "tick" and self._should_yield_to_inbox(None):
                        raise _Stop("new observations")  # reconsider before acting on an older screen
                    self.stats["tool_calls"] += 1
                    self._activity = f"{kind}: {name}"
                    refusal = (self._review_notification(args)
                               if name == "notify" and kind == "tick" and getattr(self, "review_notifications", False)
                               else None)
                    result = refusal or self.tools.run(name, args)
                    self.trace("tool", name=name, args=args, result=result)
                    results.append(f"<tool_response>\n{result}\n</tool_response>")
                    if name == "notify" and result.startswith("Sent"):
                        sent_body = str(args.get("body") or "").strip()
                tool_images = self.tools.take_images()
                self._step_started = None  # the time the tools took is not the model's
                self._stream.feed("\n".join(results), images=tool_images or None)
                # Full blast: once something has been sent, the remaining step only produces a
                # closing line that restates it. Measured 2026-12-03 over a 180 s run: 38
                # generations yielded 16 notifications, and each closing line cost a whole
                # generation (tick -> output median 3.10 s) to say what the user had just read.
                # The notification body becomes the journal line instead. Safe to leave the tool
                # response unanswered because a tick turn is rolled back to `mark` regardless.
                if sent_body and kind == "tick" and getattr(self, "no_backoff", False):
                    said = sent_body
                    break
            else:
                self.trace("stopped", why=f"{max_steps} steps without finishing")
                if kind == "tick":
                    said = ""  # its last words came with a tool call, so they do not close the turn
            stopped = False
        except _Stop as stop:
            self.trace("stopped", why=str(stop))
            stopped = True
        finally:
            self._in_turn, self._activity = False, ""
            if mark is not None:
                self._stream.rollback(mark)
        if self._must_unload:
            self._unload()
        elif time.monotonic() - self._last_saved >= self.kv_save_interval_s:
            self.save_stream()
        return said, stopped

    def _background(self, steps: str, news: str, images: list[Any] | None = None) -> bool:
        """A background turn. Its closing line, unless that is IDLE, goes into the journal. False if it was cut short."""
        # Keep commentary short; the sensor-tick fallback covers slow generation.
        # Waiting observations can interrupt this turn and are ingested after rollback.
        self._background_started = time.monotonic()
        self._background_active_s = 0.0
        self._turn_context_key = self._latest_context_key
        try:
            # Leave room for source evidence and one correction after a refused call.
            # A successful full-blast notification ends the turn without another generation.
            if self.no_backoff:
                limits = {"max_steps": 3, "max_tokens": 240}
            else:
                limits = {"max_steps": 4, "max_tokens": 240} if self.chatty else {}
            prompt = self._tick_prompt(steps, news)
            if steps == "tick_chatty" and getattr(self, "ground_notifications", False):
                prompt += "\n\nSource ledger (exact quoted passages; arithmetic evaluated locally):\n" + self._grounding_ledger()
            said, stopped = self._turn(prompt, "tick", images=images or None, **limits)
        finally:
            self._background_started = None
            self._background_active_s = None
        line = said.splitlines()[0].strip()[:200] if said else ""
        if line and not stopped and not re.fullmatch(r"\W*idle\W*", line, re.IGNORECASE):
            self.memory.add_to_journal(line, self.clock())
            self.trace("journal", line=line)
        return not stopped

    def _tick_prompt(self, steps: str, news: str) -> str:
        """Open a background turn without reintroducing evicted external memory."""
        from core.prompts import load_prompt

        # The timeline is live evidence the model can reason over -- what changed, what keeps
        # coming back -- not the saved notes that used to be re-injected here and get mistaken
        # for the present. "Already sent" is only there so it does not repeat itself; both are
        # explicitly labelled as history in tick.md.
        now = self.clock()
        recent = []
        for at, text in list(self._on_screen)[-8:]:
            title = (text.splitlines() or [""])[0].strip()[:70]
            body = " ".join(text.split()[len(title.split()):])[:110]
            recent.append(f"- {max(0, now - at):>4.0f}s ago  {title}" + (f"  |  {body}" if body else ""))
        candidates = [e for _, e in sorted(getattr(self, "_live_evidence", {}).items()) if now - e["captured_at"] <= 180]
        focus = "(no substantive captured text available)"
        self._turn_focus = None
        if steps == "tick_chatty" and candidates:
            self._turn_focus = self._select_focus(candidates)
            e = self._turn_focus
            focus = (f"Captured {max(0, now-e['captured_at']):.0f}s ago; role={e['role']}; {e['title']}\n"
                     f"{self._unused_first(e)}")
        if self._turn_focus is not None:
            key = self._turn_focus.get("context_key", self._turn_focus["title"])
            sent = [f"- {title}: {body}" for title, body in list(getattr(self, "_sent_by_focus", {}).get(key, ()))[-6:]]
        else:
            sent = [f"- {at} {title}: {body[:90]}" for at, title, body in self._sent_today()[-3:]]
        template = load_prompt("tick")
        values = {
            "time": self._stamp("%Y-%m-%d %H:%M"),
            "news": news,
            "focus": focus,
            "recent": "\n".join(recent) or "(nothing captured yet)",
            "sent": "\n".join(sent) or "(none)",
            # Typing / reading / idle, so the model can tell "wants a fact" from "is stalled".
            "tempo": getattr(self, "_last_tempo", "unknown"),
            "recall": (self._turn_recall_block()
                       if steps == "tick_chatty" and getattr(self, "recall_observations", False) and "{recall}" in template
                       else "(automatic historical recall disabled; use search when relevant)"),
            # Just the pointer; the block itself is already in the sink.
            "steps": ("MODE live — instructions for this turn:\n" + load_prompt(steps)
                      if steps == "tick_chatty" else
                      f"Follow **MODE {TURN_MODES[steps]}** from the system prompt, and nothing from the other modes."
                      if steps in TURN_MODES else load_prompt(steps)),
        }
        return re.sub(r"\{(\w+)\}", lambda m: values.get(m[1], m[0]), template)

    def _grounding_ledger(self) -> str:
        from core.agent.grounding import calculate
        from core.prompts import load_prompt

        focus = getattr(self, "_turn_focus", None)
        if focus is None:
            return "No substantive source. IDLE."
        cache_key = hashlib.sha256(focus["text"].encode()).hexdigest()
        cache = getattr(self, "_grounding_cache", {})
        if cache_key in cache:
            return cache[cache_key]
        mark = self._stream.mark()
        started = time.perf_counter()
        try:
            self._stream.feed(load_prompt("grounding") + "\n\nSOURCE:\n" + focus["text"])
            before = len(self._stream.tokens)
            raw = "".join(self._stream.respond(300)).strip()
            self.stats["main_decode_tokens"] += max(0, len(self._stream.tokens) - before)
            try:
                data = json.loads(raw.removeprefix("```json").removesuffix("```").strip())
                if not isinstance(data, dict):
                    raise ValueError("ledger is not an object")
            except (ValueError, TypeError):
                self.trace("grounding_ledger", error="invalid JSON", raw=raw)
                return "Extraction failed. Read the complete source and respect its explicit constraints."
            ledger = {}
            for key in ("constraints", "resolved"):
                quotes = data.get(key, [])
                ledger[key] = [q for q in (quotes[:6] if isinstance(quotes, list) else [])
                               if isinstance(q, str) and len(q) >= 10 and _flat(q) in _flat(focus["text"])]
            ledger["calculations"] = []
            expressions = data.get("calculations", [])
            for expression in (expressions[:3] if isinstance(expressions, list) else []):
                try:
                    ledger["calculations"].append(f"{expression} = {calculate(expression):g}")
                except (ValueError, TypeError, SyntaxError, ZeroDivisionError):
                    continue
            self.trace("grounding_ledger", raw=raw, ledger=ledger)
            result = json.dumps(ledger, ensure_ascii=False)
            cache[cache_key] = result
            while len(cache) > 8:
                cache.pop(next(iter(cache)))
            self._grounding_cache = cache
            return result
        finally:
            self.stats["main_decode_s"] += time.perf_counter() - started
            self._stream.rollback(mark)

    def _unused_first(self, source: dict[str, Any]) -> str:
        """The window's text with already-quoted lines moved to the end.

        A captured window holds a median of ~2400 characters but yields only one to five
        notifications before the agent starts repeating itself: measured 2026-12-03, 34 of 79
        notify attempts in one run were refused as repeats while most of the window had never been
        cited. The agent was not out of material, it was re-reading the most salient line. Showing
        what it has not used yet turns one screen into several turns' worth of new points, without
        relaxing the repeat rule that keeps those points distinct.

        Nothing is hidden: used lines still follow, so a consequence that needs them can be drawn.
        """
        text = source["text"][:2500]
        used = getattr(self, "_used_passages", {}).get(source.get("context_key") or source.get("title", ""))
        if not used:
            return text
        fresh, spent = [], []
        for line in text.splitlines():
            flat = _flat(line)
            (spent if flat and any(passage in flat or flat in passage for passage in used) else fresh).append(line)
        if not fresh or not spent:
            return text
        return "\n".join([*fresh, "", "(already used this turn-series, for context only:)", *spent])

    def _select_focus(self, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        """The screen the user is actually on, falling back to rotation only when it is unchanged.

        Focus used to be a strict round robin over every window captured in the last 180 s, so the
        window the user was looking at got no more weight than one they had left. Measured over a
        372 s run: 20 of 41 turns took a background window as focus, the median focus was 39 s old,
        and because each Messages conversation is its own window title, a thread the user had moved
        on from stayed in the rotation for the full 180 s and was quoted back to them (user,
        2026-12-03: "it sticks to things that are unrelated").

        Rotation still exists because it is the novelty supply: on a screen that is not changing the
        agent exhausts the foreground window within a few turns and then refuses itself as
        repetitive. So it is now the fallback, entered only when the foreground text is the same as
        at the last turn, rather than the rule.
        """
        foreground = [e for e in candidates if e.get("role") == "foreground"]
        current = max(foreground, key=lambda e: e["captured_at"]) if foreground else None
        if current is None:
            cursor = getattr(self, "_focus_cursor", 0)
            self._focus_cursor = cursor + 1
            return candidates[cursor % len(candidates)]
        signature = (current.get("context_key") or current["title"], _flat(current["text"])[:600])
        if signature != getattr(self, "_last_focus_sig", None):
            self._last_focus_sig = signature
            self._fg_unchanged_turns = 0
            self._focus_cursor = 0  # a fresh screen restarts the fallback order
            return current
        # One unchanged turn is not a static screen. Screen capture deduplicates identical frames
        # (`dhash_skip`), which leaves `_live_evidence` unrefreshed for the foreground window, so a
        # single skipped frame looks exactly like the user having stopped. Measured 2026-12-03:
        # rotating on the first unchanged turn held foreground focus at only 54% of turns, barely
        # above the 51% of the round robin it replaced. Give the foreground a second turn before
        # looking elsewhere: a genuinely static screen still reaches rotation, one skipped frame does not.
        self._fg_unchanged_turns = getattr(self, "_fg_unchanged_turns", 0) + 1
        if self._fg_unchanged_turns < 2:
            return current
        others = [e for e in candidates if e is not current]
        if not others:
            return current
        cursor = getattr(self, "_focus_cursor", 0)
        self._focus_cursor = cursor + 1
        return others[cursor % len(others)]

    def _notification_source(self, evidence: str | None) -> dict[str, Any] | None:
        """Resolve the window a cited passage really came from, live first, then earlier screens.

        The gate asks one question: did the user actually see these words? A live window answers
        it, and so does `log/`, which is nothing but screen text this agent captured earlier in
        the session. Measured 2026-12-03 over a 324 s run: of 45 notify attempts refused for
        missing evidence, 21 quoted captured screen text *exactly* and were refused only because
        this method would not look outside the 180 s live set -- while the tick prompt was at the
        same time telling the agent to use the earlier-screen passage. The remaining 24 were not
        on screen at all and are still refused, so fidelity is unchanged; an OCR-tolerant match
        was measured against the same 45 and recovered 0 more, so none is used.

        An earlier passage is attributed as such by its caller, never as the current window.
        """
        cited = _flat(evidence or "")
        if len(cited) < 20:
            return None
        focus = getattr(self, "_turn_focus", None)
        live = ([focus] if focus is not None else []) + list(getattr(self, "_live_evidence", {}).values())
        now = self.clock()
        for source in live:
            if now - source.get("captured_at", now) <= 180 and _quotes(cited, _flat(source["text"])):
                return dict(source)
        for title, text in self._captured_segments():
            if _quotes(cited, text):
                return {"title": title, "text": evidence or "", "captured_at": 0.0, "earlier": True}
        return None

    def _review_notification(self, args: dict[str, str]) -> str | None:
        """Private bounded critique in the same model/stream; candidate remains unsent.

        A reviewer pass is necessary but does not replace source/repeat checks in notify.
        Roll back the critique so it cannot become future screen evidence or journal content.
        """
        from core.prompts import load_prompt

        if args.get("quote"):
            return None  # historical quotes keep their existing provenance checks
        focus = self._notification_source(args.get("evidence"))
        if focus is None:
            return None  # deterministic evidence gate refuses without another generation
        already = [t for _, t, _ in list(getattr(self, "_recent_sent", []))[-6:]]
        prompt = [load_prompt("notification_review"),
                  "",
                  "SOURCE:",
                  str(focus.get("text") or ""),
                  "",
                  "ALREADY SENT:",
                  "\n".join(f"- {t}" for t in already) or "(nothing yet)",
                  "",
                  "CANDIDATE:",
                  f"{args.get('title', '')}: {args.get('body', '')}"]
        mark = self._stream.mark()
        started = time.perf_counter()
        try:
            self._stream.feed("\n".join(prompt))
            before = len(self._stream.tokens)
            raw = "".join(self._stream.respond(200)).strip()
            self.stats["main_decode_tokens"] += max(0, len(self._stream.tokens) - before)
            verdict = raw.splitlines()[-1].strip().upper() if raw.strip() else ""
            passed = verdict == "VERDICT: PASS"
            self.trace("notification_review", raw=raw, passed=passed)
            if passed:
                return None
            reason = " ".join(raw.splitlines()[:-1]).strip() if len(raw.splitlines()) > 1 else raw.strip()
            return ("Not sent: your own review rejected it"
                    + (f" ({reason[:160]})" if reason else "")
                    + ". Fix the unsupported claim, choose a different point from the source, or answer IDLE.")
        finally:
            self.stats["main_decode_s"] += time.perf_counter() - started
            self._stream.rollback(mark)

    def _turn_recall_block(self) -> str:
        """One older observation from `log/`, rotated each turn, as a second source of novelty.

        On a screen that is not changing the agent exhausts the foreground window within a few
        turns and then correctly refuses itself as repetitive. Measured 2026-12-03: 24 of 43
        notify attempts in one run were refused as repeats. `log/` holds real past screen text,
        so a passage from it is grounded evidence in the same way the live window is, and it is
        the "remind me what I saw" case the agent exists for.
        """
        try:
            root = Path(self.memory.root) / "log"
        except TypeError:  # a stubbed memory folder in tests has no real path
            self._turn_recall = None
            return "(no earlier screens recorded yet)"
        if not root.is_dir():
            self._turn_recall = None
            return "(no earlier screens recorded yet)"
        files = sorted(f for f in root.rglob("*.md") if f.is_file())
        if not files:
            self._turn_recall = None
            return "(no earlier screens recorded yet)"
        cursor = getattr(self, "_recall_cursor", 0)
        self._recall_cursor = cursor + 1
        blocks: list[tuple[str, str]] = []
        for f in files[-6:]:
            try:
                text = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for chunk in text.split("\n\n"):
                chunk = chunk.strip()
                if len(chunk) >= 120:
                    blocks.append((f"log/{f.parent.name}/{f.name}", chunk))
        if not blocks:
            self._turn_recall = None
            return "(no earlier screens recorded yet)"
        path, chunk = blocks[cursor % len(blocks)]
        self._turn_recall = {"path": path, "text": chunk[:1200]}
        return f"From {path}:\n{chunk[:1200]}"

    def _captured_segments(self) -> list[tuple[str, str]]:
        """Screen text captured this session as (window, flattened text), cached briefly.

        `log/` is split on its `[OBS <time>] <App> - <Window>` headers so a matched passage can be
        attributed to the window the user actually read it in, rather than to "earlier".
        """
        try:
            root = Path(self.memory.root) / "log"
        except TypeError:  # a stubbed memory folder in tests has no real path
            return []
        if not root.is_dir():
            return []
        files = sorted(f for f in root.rglob("*.md") if f.is_file())[-6:]
        # Keyed on the files themselves: the log only ever grows, so re-flattening hundreds of
        # kilobytes on a wall clock burned decode time every turn and halved the tick rate
        # (measured 2026-12-03: 7.4 s/tick fell to ~19 s). Only a changed file costs anything.
        stamp = tuple((str(f), f.stat().st_mtime, f.stat().st_size) for f in files)
        cached = getattr(self, "_segment_cache", None)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        segments: list[tuple[str, str]] = []
        for f in files:
            try:
                raw = f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            pieces = _OBS_HEADER.split(raw)
            # split() yields [before, title1, body1, title2, body2, ...]
            for i in range(1, len(pieces) - 1, 2):
                title = " ".join(pieces[i].split())[:80]
                body = _flat(pieces[i + 1])
                if len(body) >= 20:
                    segments.append((title, body))
        self._segment_cache = (stamp, segments)
        return segments

    def _notify_tool(self, title: str, body: str, search_hint: str | None = None, quote: str | None = None, evidence: str | None = None) -> str:
        """The model's `notify` tool. Recorded in the folder's `sent/`.

        Refused when it repeats one sent today, when it says something was found in memory without
        quoting a logged passage that `search` returned on this turn, and when one went out too recently.
        """
        if self._boost:
            return "Not sent: the user asked you directly and your reply is what they see. Answer in words."
        # The model sometimes routes its own silence through the tool, as notify(title="IDLE",
        # body="No actionable gap arises"). That is an IDLE turn, not a notification, and the user
        # should never see it on the HUD (observed 2026-12-03 on the real app).
        if _DECLINES_TO_SAY.search(f"{title}\n{body}".strip()):
            return "Not sent: that is an IDLE turn. Answer IDLE in words instead of calling notify."
        if _NARRATES_THE_SCREEN.search(body.strip()) or _NARRATES_THE_SCREEN.search(title.strip()):
            return ("Not sent: that only describes what is already on their screen. Send what they "
                    "use: an evidence-backed consequence, comparison, next step, or unresolved decision. "
                    "Do not invent a command or an issue. Rewrite it or answer IDLE.")
        source_evidence = None
        focus = getattr(self, "_turn_focus", None)
        if getattr(self, "_in_turn", False) and (self.chatty or self.no_backoff) and not quote:
            source_evidence = self._notification_source(evidence)
            if source_evidence is None:
                # Measured 2026-12-03 over a 372 s run: of 51 refusals here, 24 carried no
                # `evidence` at all or fewer than 20 characters, and 27 carried words that are in
                # no captured window. Those are different mistakes, and one message for both told
                # the model to be "exact" when half the time it had simply left the field out.
                if len((evidence or "").strip()) < 20:
                    return ("Not sent: the `evidence` parameter was missing or too short. Copy one "
                            "contiguous passage of 20-100 characters out of the Focus text above, "
                            "word for word, and send the same notify again with it.")
                return ("Not sent: those words are not in any window captured in the last 180 seconds, "
                        "so they cannot be quoted as evidence. Copy a passage that really appears in "
                        "the Focus text, or answer IDLE.")
            source = source_evidence.get("title", "")
            if re.search(r"(?i)^(?:you['’]ve been away|you are away|you['’]re away|no new work|you['’]re (?:at|in|running|testing)\b)", body.strip()):
                return "Not sent: this narrates activity or a window. Give a consequence or specific decision supported by the evidence, or IDLE."
            # Name where the fact came from. Without it a notification like "equipment must be
            # loaded by 18:30" is unreadable: the user cannot tell which window it refers to, or
            # that it came from a demo fixture rather than their own work (user, 2026-12-03).
            if source and _flat(source)[:40] not in _flat(f"{title} {body}"):
                # An earlier passage is marked as earlier. Without it the user reads a line from a
                # window they closed an hour ago as a statement about the screen in front of them.
                when = " (seen earlier)" if source_evidence.get("earlier") else ""
                body = f"{body}\n— from {source}{when}"
        # Compare what the agent actually SAID, before the "— from <window>" line is added. Two
        # identical points cited to different windows must still count as the same point: measured
        # 2026-12-03, attribution words diluted the overlap of two identical bodies to 11 of 19
        # (0.58) against a 0.60 threshold, and both went out 47 s apart.
        said = body.split("\n— from ")[0]
        words = _words(f"{title} {said}")
        # Novelty belongs to the information, not the pixels. Several useful topics can
        # coexist on one static screen; a changed screen can still prompt repeated advice.
        recent = self.clock() - CHATTY_REPEAT_S
        already = ([(self._stamp("%H:%M", at), t, b) for at, t, b in self._recent_sent if at >= recent]
                   if self.chatty or self.no_backoff else self._sent_today())
        facts = _facts(f"{title} {said}")
        for at, old_title, old_body in already:
            old = _words(f"{old_title} {old_body}")
            if words and old and len(words & old) >= SAME_NOTIFICATION * min(len(words), len(old)):
                return f"Not sent: you already told the user this at {at} ({old_title}). Do not send it again."
            # Reworded repeat: same subject, and no number, time or date they have not already had.
            old_facts = _facts(f"{old_title} {old_body}")
            if (facts and old_facts and facts <= old_facts and words and old
                    and len(words & old) >= SAME_FACTS * min(len(words), len(old))):
                return (f"Not sent: at {at} you already told them {' and '.join(sorted(facts))} "
                        f"({old_title}). Say something that adds a fact they do not have yet, or answer IDLE.")
        if quote or _CLAIMS_A_FIND.search(f"{title}\n{body}"):
            seen, why = self._quoted_from(quote or "")
            if seen is None:
                # Measured 2026-12-03 on the real app: 49 of 64 notify attempts in 195 s died
                # here, because the model attaches a quote to ordinary advice and then retries
                # with another bad quote. The evidence rule itself is right -- without it the
                # agent states remembered values it cannot support -- so the refusal instead
                # tells it the one move that works: drop the quote and keep the advice.
                if quote and not _CLAIMS_A_FIND.search(f"{title}\n{body}"):
                    return (f"{why} If this is about what is on screen now rather than something "
                            "you recalled, send it again with no `quote` at all.")
                return why
            body = f'{body}\nSeen in {seen}: "{" ".join(quote.split())}"'
        # In live mode five seconds is an update target, not a ban on earlier useful advice.
        wait = 0.0 if (self.chatty or self.no_backoff) else self.notify_interval_s - (self.clock() - self._last_notified)
        if wait > 0 and self._last_notified:
            return f"Not sent: a notification went out {self.notify_interval_s - wait:.0f} s ago. Wait {wait:.0f} s."
        self._last_notified = self.clock()
        self._sig_when_last_sent = self._screen_sig
        self._recent_sent.append((self.clock(), title, said))
        source_args = {"source_evidence": source_evidence} if source_evidence is not None else {}
        self.notify(title, body, search_hint=search_hint, **source_args)
        if source_evidence is not None:
            key = source_evidence.get("context_key", source_evidence["title"])
            if not hasattr(self, "_sent_by_focus"):
                self._sent_by_focus = {}
            self._sent_by_focus.setdefault(key, deque(maxlen=16)).append((title, body))
            cited = _flat(evidence or "")
            if len(cited) >= 20:
                if not hasattr(self, "_used_passages"):
                    self._used_passages = {}
                self._used_passages.setdefault(key, deque(maxlen=24)).append(cited)
            while len(self._sent_by_focus) > 16:
                self._sent_by_focus.pop(next(iter(self._sent_by_focus)))
        hint = f"\nSuggested search: {search_hint}" if search_hint else ""
        self.memory.record_sent(f"## {self._stamp('%H:%M')} notification: {title}\n{body}{hint}", self.clock())
        return "Sent."

    def _sent_today(self) -> list[tuple[str, str, str]]:
        """The notifications sent today, oldest first: (HH:MM, title, first line of the body)."""
        path = self.memory.root / "sent" / f"{self._stamp('%Y-%m-%d')}.md"
        text = path.read_text(errors="replace") if path.is_file() else ""
        return re.findall(r"^## (\d\d:\d\d) notification: (.*)\n(.*)", text, re.MULTILINE)

    def _quoted_from(self, quote: str) -> tuple[str | None, str]:
        """Where the user saw the words a notification quotes, or None and what to tell the model.

        The words have to be in a passage of `log/` that `search` returned on this turn, so that what
        the user is told was on their screen. The agent's own notes do not count, and neither does
        what is on the screen now.
        """
        flat, now = _flat(quote), self.clock()
        if len(flat) < MIN_QUOTE_CHARS:
            return None, (
                "Not sent: this tells the user something from memory. Call `search`, and pass the exact words "
                "of a result under log/ that hold it as `quote`. If no result holds it, send nothing."
            )
        if any(flat in _flat(text) for at, text in self._on_screen if now - at <= ON_SCREEN_S):
            return None, "Not sent: those words are on the user's screen now, so they are not something you found. Send nothing unless `search` returns the answer."
        for hit in self.tools.found:
            if hit["path"].startswith("log/") and flat in _flat(hit["text"][:600]):
                return self._seen(hit), ""
        return None, (
            "Not sent: those words are not in a passage under log/ that `search` returned on this turn. "
            "Quote a result exactly, or send nothing."
        )

    def _seen(self, hit: dict) -> str:
        """The window a logged passage was seen in and when, from the observation it belongs to."""
        try:
            lines = (self.memory.root / hit["path"]).read_text(errors="replace").splitlines()[: int(hit["line"])]
        except OSError:
            lines = []
        for line in reversed(lines):
            if header := re.match(r"\[OBS (\d{4}-\d\d-\d\d)T(\d\d:\d\d)\S*\] (.*)", line):
                day, at, window = header.groups()
                return f"{window[:80]} {'' if day == self._stamp('%Y-%m-%d') else f'on {day} '}at {at}"
        return hit["path"]

    def _stamp(self, form: str, at: float | None = None) -> str:
        return time.strftime(form, time.localtime(self.clock() if at is None else at))

    def _subagent(self, prompt: str, context: str = "", *, sub_budget: int = 4096) -> str:
        """The sandbox's `subagent(prompt, context)`: one question to a fresh stream of the same model."""
        from core.harness.streaming import StreamingLLM
        from core.prompts import load_prompt

        with self._kv_pool.reserve(self._stream, requested_slots=1, sub_budget_tokens=sub_budget, num_tasks=1) as res:
            sub = StreamingLLM(self._model, self._tokenizer, load_prompt("subagent"), budget=sub_budget, sampler=self.sampler)
            sub.pace, self._step_started = self._pace, None
            t_sub0 = time.perf_counter()
            tok_before = len(sub.tokens)
            answer = "".join(sub.reply(f"Text:\n{context[:24000]}\n\nQuestion: {prompt}", max_tokens=300)).strip()
            self.stats["sub_decode_s"] += time.perf_counter() - t_sub0
            self.stats["sub_decode_tokens"] += max(0, len(sub.tokens) - tok_before)
            self.stats["sub_calls"] += 1
            del sub
        self.stats["kv_pool_events"].append({
            "resolved": res.resolved_policy or res.policy,
            "granted": res.granted_slots,
            "evicted": res.evicted_tokens,
            "shrink_or_spill_ms": res.shrink_or_spill_ms,
            "restore_ms": res.restore_ms,
        })
        self.trace(
            "subagent",
            prompt=prompt,
            context_chars=len(context),
            answer=answer,
            kv_pool=res.resolved_policy or res.policy,
            evicted_main_tokens=res.evicted_tokens,
        )
        return answer

    def _effective_subagent_parallel(self) -> int:
        """Adaptive depth-1 batch parallelism governed by StrategySpec, hard-capped at 8 slots."""
        hard_cap = 8
        spec_cap = get_spec(Strategy.FULL_BURST if (self._boost or not self.enforce_policy) else self._strategy).max_subagent_parallel
        if self.max_subagent_parallel is not None:
            return max(0, min(hard_cap, int(self.max_subagent_parallel), max(spec_cap, 1 if self._boost else 0)))
        return min(hard_cap, spec_cap)

    def _subagents(self, tasks: list[dict[str, str]], max_tokens: int = 300, *, sub_budget: int = 2048) -> list[str]:
        """Batched depth-1 sub-agent calls via `BatchGenerator`, conserved under `GlobalKVPool`."""
        if not tasks:
            return []
        max_tokens = max(1, min(512, int(max_tokens)))
        parallel = self._effective_subagent_parallel()
        if parallel == 0:
            self._pace()
            parallel = max(1, self._effective_subagent_parallel())

        if len(tasks) == 1 or parallel <= 1:
            return [self._subagent(t.get("prompt", ""), t.get("context", ""), sub_budget=sub_budget) for t in tasks]

        import mlx.core as mx
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.sample_utils import make_sampler

        from core.prompts import load_prompt

        sys_prompt = load_prompt("subagent")
        encoded: list[list[int]] = []
        for t in tasks:
            user_msg = f"Text:\n{str(t.get('context', ''))[:16000]}\n\nQuestion: {t.get('prompt', '')}"
            rendered = self._tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            encoded.append(self._tokenizer.encode(rendered, add_special_tokens=False))

        with self._kv_pool.reserve(
            self._stream,
            requested_slots=min(parallel, len(tasks)),
            sub_budget_tokens=sub_budget,
            num_tasks=len(tasks),
        ) as res:
            effective_batch = max(1, res.granted_slots)
            try:
                gen = BatchGenerator(
                    self._model,
                    max_tokens=max_tokens,
                    stop_tokens=[[t] for t in self._tokenizer.eos_token_ids],
                    sampler=make_sampler(temp=0.0),
                    completion_batch_size=effective_batch,
                    prefill_batch_size=effective_batch,
                )
            except Exception:
                # Tiny test mock models without full BatchKVCache support fall back cleanly to sequential.
                return [self._subagent(t.get("prompt", ""), t.get("context", ""), sub_budget=sub_budget) for t in tasks]

            results: dict[int, list[int]] = {}
            t_sub0 = time.perf_counter()
            sub_toks = 0
            try:
                uids = gen.insert(encoded, [max_tokens] * len(encoded))
                results = {uid: [] for uid in uids}
                self._step_started = None
                while responses := gen.next_generated():
                    for r in responses:
                        if r.finish_reason != "stop":
                            results[r.uid].append(r.token)
                            sub_toks += 1
                    self._pace(len(responses))
                answers = [self._tokenizer.decode(results[uid]).strip() for uid in uids]
            finally:
                self.stats["sub_decode_s"] += time.perf_counter() - t_sub0
                self.stats["sub_decode_tokens"] += sub_toks
                self.stats["sub_calls"] += len(tasks)
                gen.close()
                mx.clear_cache()

        self.stats["kv_pool_events"].append({
            "resolved": res.resolved_policy or res.policy,
            "granted": res.granted_slots,
            "evicted": res.evicted_tokens,
            "shrink_or_spill_ms": res.shrink_or_spill_ms,
            "restore_ms": res.restore_ms,
        })

        self.trace(
            "subagents",
            n=len(tasks),
            requested_parallel=parallel,
            granted_parallel=res.granted_slots,
            kv_pool=res.resolved_policy or res.policy,
            evicted_main_tokens=res.evicted_tokens,
            shrink_or_spill_ms=res.shrink_or_spill_ms,
            restore_ms=res.restore_ms,
        )
        return answers

    # ---- the loop ----

    def trace(self, kind: str, **data: Any) -> None:
        """Record what the agent did. In debug mode, also print it and append it to trace.jsonl."""
        event = {"t": round(time.time(), 3), "kind": kind, **data}
        if self.clock is not time.time:
            event["sim"] = self._stamp("%H:%M:%S")  # the time of day in the simulated day
        self.events.append(event)
        if self.debug:
            self.state_dir.mkdir(parents=True, exist_ok=True)
            with (self.state_dir / "trace.jsonl").open("a", encoding="utf-8") as file:
                file.write(json.dumps(event, ensure_ascii=False) + "\n")
            shown = " ".join(f"{k}={str(v)!r}"[:160] for k, v in data.items()).replace("\\n", " ")
            print(f"[{time.strftime('%H:%M:%S')}] {kind:9s} {shown}"[:400], file=sys.stderr, flush=True)

    def build_hud_payload(self, snap: EnvSnapshot) -> dict[str, Any]:
        """System and agent counters consumed by `ui/TinyJarvisHUD`."""
        wall, cpu = time.monotonic(), time.process_time()
        prev_wall, prev_cpu = self._hud_cpu_sample
        elapsed = wall - prev_wall
        cpu_pct = max(0.0, 100.0 * (cpu - prev_cpu) / elapsed) if elapsed > 0 else None
        self._hud_cpu_sample = (wall, cpu)
        m = snap.metrics
        # `duty_cycle` and `capture_profile` describe what the agent is actually doing, so they
        # come from the running strategy. With the policy enforced that is the decision; with
        # --full-blast it is S0 while `code`/`reason` still report the recommendation.
        spec = get_spec(self._strategy)
        return {
            "ts": round(m.ts, 3),
            "debug_mode": self.debug,
            "control_dir": str(self.state_dir / "control"),
            # Where the HUD drops a one-off question and picks the answer back up. Same protocol
            # as `python -m core.agent --ask`: write <id>.question, read <id>.answer.
            "ask_dir": str(self.state_dir / "ask"),
            "context_reset_id": self._context_reset_id,
            "context_reset_error": self._context_reset_error,
            "mode": "llm" if self._model_loaded else "dry_run",
            "vision_enabled": bool(self.with_vision),
            "vision_latest": self.vision_latest,
            "chip": self.env.profile.chip,
            "has_fan": self.env.profile.has_fan,
            # The 5 core metrics displayed in the top-left Debug Mode HUD
            "metrics": {
                "system_power_w": m.system_power_w,
                "cpu_power_w": m.cpu_power_w,
                "gpu_power_w": m.gpu_power_w,
                "mem_used_gib": m.mem_used_gib,
                "mem_total_gib": m.mem_total_gib,
                "compress_mbps": m.compress_mbps,
                "swapout_mbps": m.swapout_mbps,
                "swap_used_gib": m.swap_used_gib,
                "pressure_level": m.pressure_level,
                "mem_bw_power_w": m.mem_bw_power_w,
                "gpu_active_pct": m.gpu_active_pct,
                "gpu_pstate": m.gpu_pstate,
                "die_temp_c": m.die_temp_c,
                "fan_pct": m.fan_pct,
                "fan_rpm": m.fan_rpm,
                "pcpu_active_pct": m.pcpu_active_pct,
                "ecpu_active_pct": m.ecpu_active_pct,
                "on_battery": m.on_battery,
                "battery_pct": m.battery_pct,
                "agent_footprint_mb": m.agent_footprint_mb,
                "agent_cpu_pct": round(cpu_pct, 1) if cpu_pct is not None else None,
                # Current telemetry exposes system/subsystem energy, not per-process watts.
                "agent_power_w": None,
            },
            "strategy": {
                "code": snap.decision.strategy.short_code,
                "name": snap.decision.strategy.name,
                "label": spec.label,
                "level": int(snap.decision.strategy),
                "duty_cycle": spec.duty_cycle,
                "capture_profile": spec.capture_profile,
                "reason": snap.decision.reason,
                "tok_s": self._last_tok_s if self._in_turn else None,
                # False when --full-blast/--ignore-policy is on: the fields above are the
                # policy's recommendation, and `running` is what the agent is actually at.
                "enforced": self.enforce_policy,
                "running": self._strategy.short_code,
                # True when the agent is taking no turns at all, so the HUD can say so rather
                # than leaving the user to guess why nothing has arrived.
                "paused": get_spec(self._strategy).duty_cycle <= 0.0,
            },
            "pressure": snap.decision.pressure.to_dict(),
            "memory_root": str(self.memory.root) if self.memory is not None else None,
            "runtime": {
                "pid": os.getpid(),
                "model_repo": getattr(self, "model_repo", None),
                **{key: getattr(self, "stats", {}).get(key, 0) for key in (
                    "main_decode_tokens", "main_decode_s", "sub_decode_tokens", "sub_decode_s",
                    "sub_calls", "tool_calls",
                )},
            },
            "capture": getattr(self.env, "capture_status", None),
            "context": {
                "window_tokens": self._stream.context if self._stream is not None else 0,
                "budget_tokens": self.budget,
                "inbox_pending": len(self._inbox),
                "cache_bytes": self._stream.cache_bytes if self._stream is not None else 0,
                "index_db": str(self.state_dir / "memory.index.db") if self.index is not None else None,
                "sensing_error": self._last_sensing_error,
            },
            # While the agent is working this line says what it is doing; otherwise what it last saw.
            "last_context": self._activity or self._last_obs_summary,
            "notification_history": list(getattr(self, "_notification_history", ())),
            "notification_log": str(self.state_dir / "notifications.jsonl"),
            "notification": asdict(self._notification) if self._notification is not None else None,
        }

    def tick(self, *, force_screen: bool = False) -> EnvSnapshot:
        """Run one fast control tick (and a screen observation tick when due)."""
        now = time.monotonic()
        poll_interval = self.env.screen.budget.poll_interval_s if self.env.screen is not None else 3.0
        self._poll_context_reset()
        self._poll_policy_request()
        do_screen = self.env.enable_screen and (
            force_screen or self._context_needs_observation or (now - self._last_screen_t) >= poll_interval
        )

        # GPU time in this sample is the agent's own if the model ran during it. The policy tells that
        # apart from someone else's by the token time, so it gets one for every such sample: the measured
        # one, or its own baseline when only a prompt was read and no token has been timed yet.
        token_ms = None
        if self._ran:
            token_ms = self._last_tok_ms or getattr(self.env.policy, "solo_token_ms", None)
        self._ran = False
        snap = self.env.step(
            observe_screen=do_screen,
            recent_token_ms=token_ms,
            model_footprint_gib=getattr(self, "_model_weight_gib", 3.0) if self._model_loaded else 0.2,
            window_id=self.window_id,
            # With the policy off the agent runs at S0, so sensing must run at S0 too. The
            # decision is still computed and reported, so the HUD and trace show what the
            # policy would have done.
            strategy_override=None if self.enforce_policy else Strategy.FULL_BURST,
            **({"force_ocr": True} if self._context_needs_observation or getattr(self, "no_backoff", False) else {}),
        )
        self._last_tick = time.monotonic()
        if do_screen:
            self._last_screen_t = now
        observations = getattr(snap, "observations", ()) or ((snap.observation,) if snap.observation is not None else ())
        for obs in observations:
            if obs is not None:
                self._idle_s = obs.idle_seconds  # an unchanged screen still reports how long the user has been idle
            if obs is not None and (not obs.is_deduped or self._context_needs_observation):
                # Seed an empty context with full current text, rather than a delta
                # against observations that the user just discarded.
                stream_obs = replace(obs, delta_text="") if self._context_needs_observation else obs
                self._context_needs_observation = False
                # Async delivery may arrive later than capture; preserve source age in prompts.
                observed_at = obs.ts if getattr(self.env, "capture_status", None) is not None else self.clock()
                self._last_obs_at, self._stall_told = observed_at, False
                role = obs.structured.get("capture_role", "foreground")
                if obs.text and obs.extraction_method != "redacted_app":
                    self._live_evidence.pop(obs.window_id, None)
                    self._live_evidence[obs.window_id] = dict(captured_at=observed_at,
                        title=f"{obs.app_name}: {obs.window_title}", text=obs.text[:2500], role=role, context_key=obs.context_key)
                    while len(self._live_evidence) > 8:
                        self._live_evidence.pop(next(iter(self._live_evidence)))
                self._on_screen.append((observed_at, f"[{role}] {obs.window_title}\n{obs.text}"))
                self._last_obs_summary = f"{obs.app_name}: {obs.window_title[:60]}"
                self._last_tempo = obs.input_tempo  # typing / reading / idle, for the tick prompt
                self._screen_locked = obs.bundle_id == LOCK_SCREEN_BUNDLE
                if obs.structured.get("capture_role") != "background":
                    self._latest_context_key = obs.context_key
                # Retain a signature for screen diagnostics. Notification eligibility is
                # based on distinct information and evidence rather than pixel changes.
                self._screen_sig = f"{obs.context_key}|{obs.dhash or ''}|{hashlib.sha256(obs.text.encode()).hexdigest()}"
                if obs.image_path:
                    self.remember_screenshot(obs.image_path, self._last_obs_summary)
                self.trace(
                    "obs",
                    app=obs.app_name,
                    window=obs.window_title[:80],
                    chars=len(obs.text),
                    via=obs.extraction_method,
                    image=bool(obs.image_path),
                    text=obs.text,
                    capture_role=obs.structured.get("capture_role", "foreground"),
                )
                if self.with_llm:
                    from core.env.formatter import format_for_stream

                    rel_img = (
                        self.memory.relative_path(obs.image_path)
                        if (obs.image_path and self.memory is not None)
                        else obs.image_path
                    )
                    self._latest_full_observation = format_for_stream(
                        replace(obs, delta_text=""), max_body_chars=2500, screenshot_display=rel_img
                    )
                    self._inbox.append(
                        format_for_stream(stream_obs, max_body_chars=2500, screenshot_display=rel_img)
                    )

        # Surface sensing failures. A denied TCC grant or a stalled daemon used to be silent:
        # observations just arrived with no text, and nothing said why the agent had nothing
        # to talk about. CGPreflightScreenCaptureAccess can report true while the capture is
        # refused, so the error text from the daemon is the only reliable signal.
        screen = self.env.screen
        cap_err = getattr(screen, "last_capture_error", None) if screen is not None else None
        obs_err = self.env.last_observe_error
        err = cap_err or obs_err
        if err != self._last_sensing_error:
            self._last_sensing_error = err
            if err:
                self.trace(
                    "sensing_failed", error=err[:200],
                    capture_failures=getattr(screen, "capture_failures", 0) if screen is not None else 0,
                    observe_failures=self.env.observe_failures,
                )
            else:
                self.trace("sensing_recovered")

        decision = getattr(snap, "decision", None)
        if decision is not None:
            self._last_policy_reason = decision.reason
        strategy = decision.strategy if (self.enforce_policy and decision is not None) else Strategy.FULL_BURST
        if strategy != self._strategy:
            self.trace("strategy", was=self._strategy.short_code, now=strategy.short_code, reason=snap.decision.reason)
            self._strategy = strategy
            self._enact_runtime_strategy(strategy)

        ask_dir = self.state_dir / "ask"
        if ask_dir.is_dir():  # questions from `python -m core.agent --ask`
            for path in sorted(ask_dir.glob("*.question")):
                self._questions.append((path.stem, path.read_text(encoding="utf-8")))
                path.unlink()

        self._maybe_live_notification()
        write_hud_state_atomic(self.hud_state_path, self.build_hud_payload(snap))
        return snap

    def work(self) -> None:
        """Let the model do what is due: answer a question, or take a background turn."""
        if self._context_reset_pending:
            self._reset_context()
            return
        if not self.with_llm:
            return
        if self._questions:
            qid, question = self._questions.popleft()
            self.answers[qid] = answer = self.query(question)
            ask_dir = self.state_dir / "ask"
            ask_dir.mkdir(parents=True, exist_ok=True)
            (ask_dir / f"{qid}.partial").write_text(answer, encoding="utf-8")
            os.replace(ask_dir / f"{qid}.partial", ask_dir / f"{qid}.answer")
            return
        if not self._model_loaded:
            if self._strategy <= Strategy.ECO_CRUISE:
                self._ensure_llm_loaded()
            return
        if get_spec(self._strategy).duty_cycle <= 0.0:
            # This return used to be silent, so a paused agent looked identical to a broken one:
            # the user asked why `run-adaptive.sh` produced no notifications and nothing in the
            # trace said it had been paused (2026-12-03). Say it once per distinct reason.
            reason = f"{self._strategy.short_code}: {self._last_policy_reason}"
            if getattr(self, "_policy_pause_told", None) != reason:
                self._policy_pause_told = reason
                self.trace("policy_paused", strategy=self._strategy.short_code,
                           reason=self._last_policy_reason, duty_cycle=0.0)
            return
        self._policy_pause_told = None
        if getattr(self, "_screen_locked", False) and not self._questions:
            # Nothing is on screen to reason about, and a question still gets answered above.
            if not getattr(self, "_told_locked", False):
                self.trace("screen_locked", skipping="background turns until unlocked")
                self._told_locked = True
            return
        self._told_locked = False
        if not self._feed_inbox():
            return
        now = self.clock()
        if now - self._last_think < self.think_interval_s:
            return
        if self._unseen:
            unseen, self._unseen = self._unseen, 0
            s = " is" if unseen == 1 else "s are"
            tick_images = (
                self._latest_screenshot_paths(only_unseen=True)
                if self._strategy < Strategy.TRIM_MEMORY
                else []
            )
            steps = "tick_chatty" if self.chatty else "tick_new"
            if not self._background(steps, f"The last {unseen} [OBS] message{s} new.", tick_images):
                self._unseen += unseen  # cut short and taken back, so these still need their turn
                return
        elif self.chatty and self._on_screen and now - self._last_think >= max(5.0, self.notify_interval_s):
            # Dedup suppresses repeated acquisition, not reasoning about unused evidence.
            if not self._background("tick_chatty", "No new screen change. Consider a DIFFERENT detail, question, or connection in the captured evidence. Do not repeat already-sent advice; IDLE if exhausted."):
                return
        elif self.stall_s and not self._stall_told and now - self._last_obs_at >= self.stall_s:
            # The user has stopped. Once per unchanged stretch, the model gets a turn to consider why.
            self._stall_told = True
            idle = f"{self._idle_s / 60:.0f} min" if self._idle_s >= 90 else f"{self._idle_s:.0f} s"
            stall_images = (
                self._latest_screenshot_paths(only_unseen=False)[:1]
                if self._strategy < Strategy.TRIM_MEMORY
                else []
            )
            news = (
                f"Nothing on the screen has changed for {(now - self._last_obs_at) / 60:.0f} min, "
                f"and the user's last input was {idle} ago. Still showing: {self._last_obs_summary}."
            )
            if not self._background("tick_stalled", news, stall_images):
                self._stall_told = False
                return
        else:
            return
        self._last_think = now  # interval is start-to-start, not an added wait after generation

    def run(self, *, duration_s: float | None = None) -> None:
        """Run the loop until interrupted or `duration_s` elapses."""
        self._running = True
        start = time.monotonic()
        self._run_deadline = start + duration_s if duration_s is not None else None
        try:
            self.env.start_capture(window_id=self.window_id)
            if self.with_llm:
                self._ensure_llm_loaded()
            while self._running:
                t0 = time.monotonic()
                if duration_s is not None and (t0 - start) >= duration_s:
                    break
                self.tick(force_screen=(t0 - start) < 0.01)
                self.work()
                sleep_for = max(0.0, self.sensor_interval_s - (time.monotonic() - t0))
                if duration_s is not None:
                    sleep_for = min(sleep_for, max(0.0, duration_s - (time.monotonic() - start)))
                if sleep_for > 0:
                    time.sleep(sleep_for)
        except KeyboardInterrupt:
            pass
        finally:
            self._running = False
            self.close()

    def close(self) -> None:
        """Save the stream, unload the model, and stop the sandbox. The agent can be run again after this."""
        if self._model_loaded:
            self._unload()
        if self.tools is not None:
            self.tools.close()
