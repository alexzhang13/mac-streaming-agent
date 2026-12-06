"""Unified Agent <-> Environment interface for TinyJarvis.

Composes the two halves of the Mac environment into a single clean abstraction:
  1. Screen sensing (`core.env.MacEnvironment`) — native OCR / AX / app scrapers / SQLite history
  2. Hardware sensors (`core.monitor.SensorMonitor`) — zero-root power, memory, bandwidth, thermals

When it is given a `MemoryFolder`, the environment appends every new observation to the
folder's `log/`, so the agent's memory is fed whether or not a model is loaded.

The AdaptivePolicy inspects `SystemMetrics` and routes to one of the five discrete
`Strategy` levels, automatically scaling `MacEnvironment`'s `CaptureBudget` alongside the LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from core.agent.capture import AsyncScreenCapture
from core.control import AdaptivePolicy, PolicyDecision, Strategy, get_spec
from core.env import CaptureBudget, DEFAULT_DB_PATH, MacEnvironment, Observation
from core.memory import MemoryFolder
from core.monitor import HardwareProfile, SensorMonitor, SystemMetrics


@dataclass(frozen=True)
class EnvSnapshot:
    """One control tick plus completed screen observations, possibly none.

    `observation` is the latest completion for compatibility; `observations` is the
    bounded batch consumed by the live agent without waiting for the producer.
    """

    metrics: SystemMetrics
    decision: PolicyDecision
    observation: Observation | None = None
    observations: tuple[Observation, ...] = ()

    def format_for_agent(self, *, tok_s: float | None = None, max_body_chars: int = 1000) -> str:
        """Render both hardware state and screen observation for StreamingLLM."""
        lines = [self.metrics.format_for_agent(self.decision.strategy.short_code, tok_s=tok_s)]
        for obs in self.observations or ((self.observation,) if self.observation is not None else ()):
            if not obs.is_deduped:
                from core.env.formatter import format_for_stream
                lines.append(format_for_stream(obs, max_body_chars=max_body_chars))
        return "\n".join(lines)


class AgentEnvironment:
    """Sensor/control ticks consume a bounded background capture stream by default.

    Native screen/SQLite construction and capture stay on one worker. Explicitly
    injected screens retain synchronous behavior for deterministic replay/tests.
    """

    def __init__(
        self,
        *,
        db_path: str | Path = DEFAULT_DB_PATH,
        enable_screen: bool = True,
        persist_history: bool = True,
        save_images: bool = False,
        image_max_width: int = 768,
        max_screenshots: int = 200,
        policy: AdaptivePolicy | None = None,
        screen: MacEnvironment | None = None,
        sensors: SensorMonitor | None = None,
        memory: MemoryFolder | None = None,
        async_capture: bool | None = None,
        capture_factory: Callable[[], MacEnvironment] | None = None,
        capture_queue_size: int = 8,
        capture_profile: str | None = None,
    ) -> None:
        if screen is not None and (async_capture is True or capture_factory is not None):
            raise ValueError("use capture_factory for async sensing; do not move a live SQLite screen across threads")
        if capture_queue_size < 1:
            raise ValueError("capture queue capacity must be positive")
        self.memory = memory
        self.observe_failures = 0  # screen observations that failed and were skipped
        self.last_observe_error: str | None = None
        self.sensors = sensors or SensorMonitor()
        self.profile: HardwareProfile = self.sensors.profile
        self.policy = policy or AdaptivePolicy(self.profile)
        self.enable_screen = enable_screen
        self.save_images = save_images
        self.image_max_width = image_max_width
        screenshots_dir = (memory.root / "screenshots") if memory is not None else None
        self.screen: MacEnvironment | AsyncScreenCapture | None
        if screen is not None:
            self.screen = screen  # deterministic injected/replay screens remain synchronous
        elif enable_screen:
            initial_budget = CaptureBudget.preset(capture_profile or "balanced")
            if save_images:
                initial_budget = replace(initial_budget, save_images=True, image_max_width=image_max_width)
            factory = capture_factory or (lambda: MacEnvironment(
                db_path=db_path, budget=initial_budget, persist=persist_history,
                screenshots_dir=screenshots_dir, max_screenshots=max_screenshots,
            ))
            self.screen = (AsyncScreenCapture(factory, initial_budget, capacity=capture_queue_size)
                           if async_capture is not False else factory())
        else:
            self.screen = None
        self._applied_profile: str | None = None
        # --full-blast pins sensing to one profile: the strategy must not quietly coarsen dedup
        # or slow the poll underneath a mode whose whole point is to miss nothing.
        self.capture_profile = capture_profile

    def apply_strategy(self, strategy: Strategy) -> None:
        """Propagate the policy's chosen strategy to the screen-sensing CaptureBudget."""
        if self.screen is None:
            return
        spec = get_spec(strategy)
        wanted = self.capture_profile or spec.capture_profile
        profile_key = f"{wanted}:img={int(self.save_images)}"
        if profile_key != self._applied_profile:
            budget = CaptureBudget.preset(wanted)
            if self.save_images and wanted != "minimal":
                budget = replace(budget, save_images=True, image_max_width=self.image_max_width)
            self.screen.set_budget(budget)
            self._applied_profile = profile_key

    def step(
        self,
        *,
        observe_screen: bool = True,
        recent_token_ms: float | None = None,
        model_footprint_gib: float = 3.0,
        user_boost: bool = False,
        agent_pid: int | None = None,
        window_id: int | None = None,
        strategy_override: Strategy | None = None,
        force_ocr: bool = False,
    ) -> EnvSnapshot:
        """Sample sensors, route strategy, apply sensing budget, and optionally observe screen.

        `strategy_override` pins the sensing budget to a strategy the caller has chosen instead
        of the policy's. The decision itself is still computed and returned, so a caller running
        with the policy disabled can still see and log what it would have done.
        """
        metrics = self.sensors.sample(agent_pid=agent_pid)
        decision = self.policy.evaluate(
            metrics,
            recent_token_ms=recent_token_ms,
            model_footprint_gib=model_footprint_gib,
            user_boost=user_boost,
        )
        # Screen sensing has to follow the strategy the agent is actually running at. Keying it
        # off `decision` alone throttled OCR to `minimal` under pressure even when the caller had
        # pinned the LLM to S0, so the agent ran at full speed on starved observations.
        self.apply_strategy(strategy_override if strategy_override is not None else decision.strategy)

        observations: tuple[Observation, ...] = ()
        if isinstance(self.screen, AsyncScreenCapture):
            # Always drain completions, even on ticks when no new synchronous capture was due.
            observations = self.screen.poll(request=observe_screen, window_id=window_id, force_ocr=force_ocr)
            status = self.screen.status()
            self.observe_failures = status["observe_failures"]
            self.last_observe_error = status["last_error"]
        elif observe_screen and self.screen is not None:
            try:
                obs = self.screen.observe(window_id=window_id, **({"force_ocr": True} if force_ocr else {}))
                if obs is not None:
                    observations = (obs,)
                self.last_observe_error = None
            except Exception as exc:
                self.observe_failures += 1
                self.last_observe_error = f"{type(exc).__name__}: {exc}"
        # MemoryFolder/index/model access stays on the consumer thread. The worker owns
        # native SQLite history; memory-folder logs are written for every drained result.
        for obs in observations:
            if not obs.is_deduped and self.memory is not None:
                from core.env.formatter import format_for_stream
                rel_img = self.memory.relative_path(obs.image_path) if obs.image_path else None
                self.memory.log_observation(
                    format_for_stream(obs, max_body_chars=4000, screenshot_display=rel_img), obs.ts,
                )
        return EnvSnapshot(metrics=metrics, decision=decision,
                           observation=observations[-1] if observations else None, observations=observations)

    @property
    def capture_status(self) -> dict | None:
        return self.screen.status() if isinstance(self.screen, AsyncScreenCapture) else None

    def reset_capture(self) -> None:
        if isinstance(self.screen, AsyncScreenCapture):
            self.screen.invalidate()

    def start_capture(self, *, window_id: int | None = None) -> None:
        if self.enable_screen and isinstance(self.screen, AsyncScreenCapture):
            self.screen.poll(window_id=window_id, drain=False)

    def close(self) -> None:
        try:
            if self.screen is not None:
                self.screen.close()
        finally:
            self.sensors.close()

    def __enter__(self) -> "AgentEnvironment":
        if self.screen is not None and not isinstance(self.screen, AsyncScreenCapture):
            self.screen.observer.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
