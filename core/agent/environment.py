"""Unified Agent <-> Environment interface for MacJarvis.

Composes the two halves of the Mac environment into a single clean abstraction:
  1. Screen sensing (`core.env.MacEnvironment`) — native OCR / AX / app scrapers / SQLite history
  2. Hardware sensors (`core.monitor.SensorMonitor`) — zero-root power, memory, bandwidth, thermals

The AdaptivePolicy inspects `SystemMetrics` and routes to one of the five discrete
`Strategy` levels, automatically scaling `MacEnvironment`'s `CaptureBudget` alongside the LLM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.control import AdaptivePolicy, PolicyDecision, Strategy, get_spec
from core.env import CaptureBudget, DEFAULT_DB_PATH, MacEnvironment, Observation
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
        policy: AdaptivePolicy | None = None,
        screen: MacEnvironment | None = None,
        sensors: SensorMonitor | None = None,
    ) -> None:
        self.sensors = sensors or SensorMonitor()
        self.profile: HardwareProfile = self.sensors.profile
        self.policy = policy or AdaptivePolicy(self.profile)
        self.enable_screen = enable_screen
        self.screen: MacEnvironment | None = (
            screen
            if screen is not None
            else (MacEnvironment(db_path=db_path, persist=persist_history) if enable_screen else None)
        )
        self._applied_profile: str | None = None

    def apply_strategy(self, strategy: Strategy) -> None:
        """Propagate the policy's chosen strategy to the screen-sensing CaptureBudget."""
        if self.screen is None:
            return
        spec = get_spec(strategy)
        if spec.capture_profile != self._applied_profile:
            self.screen.set_budget(CaptureBudget.preset(spec.capture_profile))
            self._applied_profile = spec.capture_profile

    def step(
        self,
        *,
        observe_screen: bool = True,
        recent_token_ms: float | None = None,
        model_footprint_gib: float = 3.0,
        user_boost: bool = False,
        agent_pid: int | None = None,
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
            obs = self.screen.observe()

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
