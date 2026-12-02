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
from typing import Any

from core.control import AdaptivePolicy, PolicyDecision, Strategy, get_spec
from core.env import CaptureBudget, DEFAULT_DB_PATH, MacEnvironment, Observation
from core.memory import MemoryFolder
from core.monitor import HardwareProfile, SensorMonitor, SystemMetrics


@dataclass(frozen=True)
class EnvSnapshot:
    """One unified observation emitted by the Mac environment to the agent."""

    metrics: SystemMetrics
    decision: PolicyDecision
    observation: Observation | None = None

    def format_for_agent(self, *, tok_s: float | None = None, max_body_chars: int = 1000) -> str:
        """Render both hardware state and screen observation for StreamingLLM."""
        lines = [self.metrics.format_for_agent(self.decision.strategy.short_code, tok_s=tok_s)]
        if self.observation is not None and not self.observation.is_deduped:
            from core.env.formatter import format_for_stream

            lines.append(format_for_stream(self.observation, max_body_chars=max_body_chars))
        return "\n".join(lines)


class AgentEnvironment:
    """Single clean entrypoint uniting screen sensing, hardware sensors, and strategy policy."""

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
    ) -> None:
        self.memory = memory
        self.sensors = sensors or SensorMonitor()
        self.profile: HardwareProfile = self.sensors.profile
        self.policy = policy or AdaptivePolicy(self.profile)
        self.enable_screen = enable_screen
        self.save_images = save_images
        self.image_max_width = image_max_width
        screenshots_dir = (memory.root / "screenshots") if memory is not None else None
        if screen is not None:
            self.screen: MacEnvironment | None = screen
        elif enable_screen:
            initial_budget = CaptureBudget.preset("balanced")
            if save_images:
                initial_budget = replace(initial_budget, save_images=True, image_max_width=image_max_width)
            self.screen = MacEnvironment(
                db_path=db_path,
                budget=initial_budget,
                persist=persist_history,
                screenshots_dir=screenshots_dir,
                max_screenshots=max_screenshots,
            )
        else:
            self.screen = None
        self._applied_profile: str | None = None

    def apply_strategy(self, strategy: Strategy) -> None:
        """Propagate the policy's chosen strategy to the screen-sensing CaptureBudget."""
        if self.screen is None:
            return
        spec = get_spec(strategy)
        profile_key = f"{spec.capture_profile}:img={int(self.save_images)}"
        if profile_key != self._applied_profile:
            budget = CaptureBudget.preset(spec.capture_profile)
            if self.save_images and spec.capture_profile != "minimal":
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
    ) -> EnvSnapshot:
        """Sample sensors, route strategy, apply sensing budget, and optionally observe screen."""
        metrics = self.sensors.sample(agent_pid=agent_pid)
        decision = self.policy.evaluate(
            metrics,
            recent_token_ms=recent_token_ms,
            model_footprint_gib=model_footprint_gib,
            user_boost=user_boost,
        )
        self.apply_strategy(decision.strategy)

        obs: Observation | None = None
        if observe_screen and self.screen is not None:
            obs = self.screen.observe(window_id=window_id)  # the frontmost window unless one is named
            if obs is not None and not obs.is_deduped and self.memory is not None:
                from core.env.formatter import format_for_stream

                rel_img = self.memory.relative_path(obs.image_path) if obs.image_path else None
                self.memory.log_observation(
                    format_for_stream(obs, max_body_chars=4000, screenshot_display=rel_img),
                    obs.ts,
                )

        return EnvSnapshot(metrics=metrics, decision=decision, observation=obs)

    def close(self) -> None:
        self.sensors.close()
        if self.screen is not None:
            self.screen.close()

    def __enter__(self) -> "AgentEnvironment":
        if self.screen is not None:
            self.screen.observer.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
