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
import json
import os
import re
import sys
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from core.agent.environment import AgentEnvironment, EnvSnapshot
from core.control import Strategy, get_spec

DEFAULT_HUD_STATE_PATH = Path.home() / ".tinyjarvis" / "hud_state.json"
DEFAULT_BUDGET = 16384  # tokens in the sliding window (user, 2026-11-29)
MAX_INBOX = 40  # observations held for the model while it cannot run; older ones stay in the log
ON_SCREEN_S = 600.0  # what was on the screen this recently is something the user can see, not something remembered
SAME_NOTIFICATION = 0.6  # a notification sharing this share of its words with one sent today is the same one again
MIN_QUOTE_CHARS = 12

# A notification worded like this says that something was found in memory, and has to quote where.
_CLAIMS_A_FIND = re.compile(
    r"\b(are you looking for|you were looking for|it was in|was in (your|the)|i found|found (it|in|this|that)|"
    r"earlier today|this morning|yesterday|you (wrote|saw|noted|read) )|^[^\n]*\bfound\b",
    re.IGNORECASE,
)


def _flat(text: str) -> str:
    """Text with quote marks, markup and line breaks taken out, for comparing a quote with its source."""
    return re.sub(r"[\s`\"'“”‘’*]+", " ", text).strip().lower()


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
        think_interval_s: float = 60.0,
        notify_interval_s: float = 300.0,
        kv_save_interval_s: float = 300.0,
        window_id: int | None = None,
        enforce_policy: bool = True,
        llm: tuple[Any, Any] | None = None,
        stall_s: float = 180.0,
        clock: Callable[[], float] | None = None,
        context_dir: str | Path | None = None,
        max_subagent_parallel: int | None = None,
        kv_pool_policy: str = "auto",
        kv_pool_mb: float | None = None,
    ) -> None:
        self.env = env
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
        self.think_interval_s = think_interval_s  # the least time between background turns
        self.notify_interval_s = notify_interval_s  # the least time between notifications the model sends
        self.kv_save_interval_s = kv_save_interval_s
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

        self._last_tok_s: float | None = None
        self._last_tok_ms: float | None = None
        self._best_tok_ms: float | None = None
        self._steps = 0
        self._step_started: float | None = None
        self._ran = False  # the model has run since the last sensor sample
        self._last_tick = 0.0
        self._last_screen_t = 0.0
        self._last_think = 0.0
        self._last_notified = 0.0
        self._last_saved = time.monotonic()
        self._last_obs_summary = ""
        self._last_obs_at = 0.0  # when the screen last changed, on `clock`
        self._idle_s = 0.0  # seconds since the user's last input, as the newest observation reported it
        self._stall_told = True  # the model has had its turn about the current unchanged stretch
        self._on_screen: deque[tuple[float, str]] = deque(maxlen=60)  # recent observations: (time on `clock`, text)
        self._activity = ""
        self._notification: Notification | None = None
        self._running = False

    # ---- what the user sees and asks ----

    def notify(self, title: str, body: str, *, search_hint: str | None = None) -> Notification:
        """Emit a compact notification shown in the top-right TinyJarvis HUD pill."""
        self._notification = Notification(
            id=uuid.uuid4().hex[:8],
            title=title,
            body=body,
            ts=time.time(),
            search_hint=search_hint,
        )
        self.trace("notify", title=title, body=body, search_hint=search_hint)
        return self._notification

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
        has_vision = self.with_vision and getattr(self._model, "vision_tower", None) is not None
        if self.tools is not None:
            self.tools.vision_enabled = has_vision
        layout = load_prompt("memory_layout").partition("\n\n")[2]  # without its title
        prompt = load_prompt("agent").replace("{memory_layout}", layout)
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
        how = self._stream.restore(self.kv_path, tag=self.model_repo)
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

    def _check_stop(self) -> None:
        if self._must_unload:
            raise _Stop("unload")
        if self._questions and not self._boost:
            raise _Stop("question")  # the user comes before background work

    def _feed_inbox(self) -> bool:
        """Feed the waiting observations into the stream. False if it was stopped before the end."""
        self._in_turn, self._step_started = True, None
        try:
            while self._inbox:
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
                results = []
                for name, args in calls:
                    self.stats["tool_calls"] += 1
                    self._activity = f"{kind}: {name}"
                    result = self.tools.run(name, args)
                    self.trace("tool", name=name, args=args, result=result)
                    results.append(f"<tool_response>\n{result}\n</tool_response>")
                tool_images = self.tools.take_images()
                self._step_started = None  # the time the tools took is not the model's
                self._stream.feed("\n".join(results), images=tool_images or None)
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
        said, stopped = self._turn(self._tick_prompt(steps, news), "tick", images=images or None)
        line = said.splitlines()[0].strip()[:200] if said else ""
        if line and not stopped and not re.fullmatch(r"\W*idle\W*", line, re.IGNORECASE):
            self.memory.add_to_journal(line, self.clock())
            self.trace("journal", line=line)
        return not stopped

    def _tick_prompt(self, steps: str, news: str) -> str:
        """What opens a background turn: what is new, the notes as they stand, and what to do about it."""
        from core.prompts import load_prompt

        root, day = self.memory.root, self._stamp("%Y-%m-%d")

        def text(relative: str) -> str:
            path = root / relative
            return path.read_text(errors="replace").strip() if path.is_file() else ""

        now = text("now.md")
        journal = [line for line in text(f"journal/{day}.md").splitlines() if line.strip()][-3:]
        topics = sorted((root / "topics").glob("*.md"), key=lambda p: -p.stat().st_mtime)
        sent = self._sent_today()[-3:]
        values = {
            "time": self._stamp("%Y-%m-%d %H:%M"),
            "news": news,
            "now": now[:500] + (" ..." if len(now) > 500 else "") or "(empty)",
            "journal": "\n".join(line[:160] for line in journal) or "(nothing yet)",
            "topics": ", ".join(p.name for p in topics[:15]) + (f", and {len(topics) - 15} older" if len(topics) > 15 else "") or "(none yet)",
            "sent": "\n".join(f"- {at} {title}: {body[:160]}" for at, title, body in sent) or "(none)",
            "steps": load_prompt(steps),
        }
        return re.sub(r"\{(\w+)\}", lambda m: values.get(m[1], m[0]), load_prompt("tick"))

    def _notify_tool(self, title: str, body: str, search_hint: str | None = None, quote: str | None = None) -> str:
        """The model's `notify` tool. Recorded in the folder's `sent/`.

        Refused when it repeats one sent today, when it says something was found in memory without
        quoting a logged passage that `search` returned on this turn, and when one went out too recently.
        """
        if self._boost:
            return "Not sent: the user asked you directly and your reply is what they see. Answer in words."
        words = _words(f"{title} {body}")
        for at, old_title, old_body in self._sent_today():
            old = _words(f"{old_title} {old_body}")
            if words and old and len(words & old) >= SAME_NOTIFICATION * min(len(words), len(old)):
                return f"Not sent: you already told the user this at {at} ({old_title}). Do not send it again."
        if quote or _CLAIMS_A_FIND.search(f"{title}\n{body}"):
            seen, why = self._quoted_from(quote or "")
            if seen is None:
                return why
            body = f'{body}\nSeen in {seen}: "{" ".join(quote.split())}"'
        wait = self.notify_interval_s - (self.clock() - self._last_notified)
        if wait > 0 and self._last_notified:
            return f"Not sent: a notification went out {self.notify_interval_s - wait:.0f} s ago. Wait {wait:.0f} s."
        self._last_notified = self.clock()
        self.notify(title, body, search_hint=search_hint)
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

    def _stamp(self, form: str) -> str:
        return time.strftime(form, time.localtime(self.clock()))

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
        """Minimal, fixed schema consumed by `ui/TinyJarvisHUD` (5 key metrics + notification)."""
        m = snap.metrics
        spec = get_spec(snap.decision.strategy)
        return {
            "ts": round(m.ts, 3),
            "debug_mode": self.debug,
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
                "mem_bw_power_w": m.mem_bw_power_w,
                "gpu_active_pct": m.gpu_active_pct,
                "die_temp_c": m.die_temp_c,
                "fan_pct": m.fan_pct,
                "pcpu_active_pct": m.pcpu_active_pct,
                "on_battery": m.on_battery,
                "battery_pct": m.battery_pct,
                "agent_footprint_mb": m.agent_footprint_mb,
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
            },
            "pressure": snap.decision.pressure.to_dict(),
            "memory_root": str(self.memory.root) if self.memory is not None else None,
            "context": {
                "window_tokens": self._stream.context if self._stream is not None else 0,
                "budget_tokens": self.budget,
                "inbox_pending": len(self._inbox),
                "index_db": str(self.state_dir / "memory.index.db") if self.index is not None else None,
            },
            # While the agent is working this line says what it is doing; otherwise what it last saw.
            "last_context": self._activity or self._last_obs_summary,
            "notification": asdict(self._notification) if self._notification is not None else None,
        }

    def tick(self, *, force_screen: bool = False) -> EnvSnapshot:
        """Run one fast control tick (and a screen observation tick when due)."""
        now = time.monotonic()
        poll_interval = self.env.screen.budget.poll_interval_s if self.env.screen is not None else 3.0
        do_screen = self.env.enable_screen and (force_screen or (now - self._last_screen_t) >= poll_interval)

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
            model_footprint_gib=3.0 if self._model_loaded else 0.2,
            window_id=self.window_id,
        )
        self._last_tick = time.monotonic()
        if do_screen:
            self._last_screen_t = now
            obs = snap.observation
            if obs is not None:
                self._idle_s = obs.idle_seconds  # an unchanged screen still reports how long the user has been idle
            if obs is not None and not obs.is_deduped:
                self._last_obs_at, self._stall_told = self.clock(), False
                self._on_screen.append((self.clock(), f"{obs.window_title}\n{obs.text}"))
                self._last_obs_summary = f"{obs.app_name}: {obs.window_title[:60]}"
                if obs.image_path:
                    self.remember_screenshot(obs.image_path, self._last_obs_summary)
                self.trace(
                    "obs",
                    app=obs.app_name,
                    window=obs.window_title[:80],
                    chars=len(obs.text),
                    via=obs.extraction_method,
                    image=bool(obs.image_path),
                )
                if self.with_llm:
                    from core.env.formatter import format_for_stream

                    rel_img = (
                        self.memory.relative_path(obs.image_path)
                        if (obs.image_path and self.memory is not None)
                        else obs.image_path
                    )
                    self._inbox.append(
                        format_for_stream(obs, max_body_chars=1000, screenshot_display=rel_img)
                    )

        strategy = snap.decision.strategy if self.enforce_policy else Strategy.FULL_BURST
        if strategy != self._strategy:
            self.trace("strategy", was=self._strategy.short_code, now=strategy.short_code, reason=snap.decision.reason)
            self._strategy = strategy
            self._enact_runtime_strategy(strategy)

        ask_dir = self.state_dir / "ask"
        if ask_dir.is_dir():  # questions from `python -m core.agent --ask`
            for path in sorted(ask_dir.glob("*.question")):
                self._questions.append((path.stem, path.read_text(encoding="utf-8")))
                path.unlink()

        write_hud_state_atomic(self.hud_state_path, self.build_hud_payload(snap))
        return snap

    def work(self) -> None:
        """Let the model do what is due: answer a question, or take a background turn."""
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
            return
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
            if not self._background("tick_new", f"The last {unseen} [OBS] message{s} new.", tick_images):
                self._unseen += unseen  # cut short and taken back, so these still need their turn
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
        self._last_think = self.clock()

    def run(self, *, duration_s: float | None = None) -> None:
        """Run the loop until interrupted or `duration_s` elapses."""
        self._running = True
        start = time.monotonic()
        try:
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
