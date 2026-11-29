"""Prototype always-on MacJarvis agent loop and atomic HUD state bridge.

Writes a compact JSON snapshot to `~/.macjarvis/hud_state.json` on every sensor tick
(~2 Hz) so the minimalist SwiftUI HUD (`ui/MacJarvisHUD`) displays:
  - Top-right: unobtrusive agent notification card (when active)
  - Top-left (`--debug`): "DEBUG MODE" overlay with only the 5 core live metrics

By default the prototype runs in `dry_run=True` mode (real screen observations, real
zero-root hardware telemetry, real strategy routing, zero LLM RAM loaded). Pass
`with_llm=True` explicitly when you want to load a real local StreamingLLM model.
"""

from __future__ import annotations

import gc
import json
import os
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core.agent.environment import AgentEnvironment, EnvSnapshot
from core.control import Strategy, get_spec

DEFAULT_HUD_STATE_PATH = Path.home() / ".macjarvis" / "hud_state.json"


@dataclass(frozen=True)
class Notification:
    id: str
    title: str
    body: str
    ts: float
    search_hint: str | None = None


def write_hud_state_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically replace hud_state.json so the Swift HUD never reads a partial write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


class MacJarvisAgent:
    """Clean prototype bridging AgentEnvironment, AdaptivePolicy, optional LLM, and HUD."""

    def __init__(
        self,
        env: AgentEnvironment,
        *,
        debug: bool = False,
        with_llm: bool = False,
        model_repo: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
        hud_state_path: Path = DEFAULT_HUD_STATE_PATH,
        sensor_interval_s: float = 0.5,
    ) -> None:
        self.env = env
        self.debug = debug
        self.with_llm = with_llm
        self.model_repo = model_repo
        self.hud_state_path = hud_state_path
        self.sensor_interval_s = sensor_interval_s

        self._stream: Any = None
        self._model_loaded = False
        self._last_tok_s: float | None = None
        self._last_tok_ms: float | None = None
        self._last_screen_t: float = 0.0
        self._last_obs_summary: str = ""
        self._notification: Notification | None = None
        self._running = False

    def notify(self, title: str, body: str, *, search_hint: str | None = None) -> Notification:
        """Emit a compact notification shown in the top-right MacJarvis HUD pill."""
        self._notification = Notification(
            id=uuid.uuid4().hex[:8],
            title=title,
            body=body,
            ts=time.time(),
            search_hint=search_hint,
        )
        return self._notification

    def clear_notification(self) -> None:
        self._notification = None

    def _ensure_llm_loaded(self) -> None:
        if not self.with_llm or self._model_loaded:
            return
        import mlx.core as mx
        from core.harness.streaming import StreamingLLM
        from core.prompts import load_prompt
        from core.runtime.loading import load_model

        model, tokenizer = load_model(self.model_repo)
        self._stream = StreamingLLM(model, tokenizer, load_prompt("chatbot"), budget=4096)
        mx.set_cache_limit(256 * 1024 * 1024)
        self._model_loaded = True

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
            for c in self._stream.windows:
                if c.size > spec.shrink_kv_to and c.offset > spec.shrink_kv_to:
                    c.size = spec.shrink_kv_to
                    c.evict_for_space(0)
            mx.eval([c.state for c in self._stream.cache])
            mx.clear_cache()

        if spec.unload_model and self._stream is not None:
            self._stream = None
            self._model_loaded = False
            self._last_tok_s = None
            self._last_tok_ms = None
            gc.collect()
            mx.clear_cache()

    def build_hud_payload(self, snap: EnvSnapshot) -> dict[str, Any]:
        """Minimal, fixed schema consumed by `ui/MacJarvisHUD` (5 key metrics + notification)."""
        m = snap.metrics
        spec = get_spec(snap.decision.strategy)
        return {
            "ts": round(m.ts, 3),
            "debug_mode": self.debug,
            "mode": "llm" if self._model_loaded else "dry_run",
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
                "tok_s": self._last_tok_s,
            },
            "pressure": snap.decision.pressure.to_dict(),
            "last_context": self._last_obs_summary,
            "notification": asdict(self._notification) if self._notification is not None else None,
        }

    def tick(self, *, force_screen: bool = False) -> EnvSnapshot:
        """Run one fast control tick (and a screen observation tick when due)."""
        now = time.monotonic()
        poll_interval = self.env.screen.budget.poll_interval_s if self.env.screen is not None else 3.0
        do_screen = self.env.enable_screen and (force_screen or (now - self._last_screen_t) >= poll_interval)

        snap = self.env.step(
            observe_screen=do_screen,
            recent_token_ms=self._last_tok_ms,
            model_footprint_gib=3.0 if self._model_loaded else 0.2,
        )
        if do_screen:
            self._last_screen_t = now
            if snap.observation is not None and not snap.observation.is_deduped:
                self._last_obs_summary = f"{snap.observation.app_name}: {snap.observation.window_title[:60]}"

        if snap.decision.changed:
            self._enact_runtime_strategy(snap.decision.strategy)
        elif self.with_llm and not self._model_loaded and snap.decision.strategy <= Strategy.ECO_CRUISE:
            self._ensure_llm_loaded()

        write_hud_state_atomic(self.hud_state_path, self.build_hud_payload(snap))
        return snap

    def run(self, *, duration_s: float | None = None) -> None:
        """Run the prototype loop until interrupted or `duration_s` elapses."""
        if self.with_llm:
            self._ensure_llm_loaded()
        self._running = True
        start = time.monotonic()
        try:
            while self._running:
                t0 = time.monotonic()
                if duration_s is not None and (t0 - start) >= duration_s:
                    break
                self.tick(force_screen=(t0 - start) < 0.01)
                sleep_for = max(0.0, self.sensor_interval_s - (time.monotonic() - t0))
                if duration_s is not None:
                    sleep_for = min(sleep_for, max(0.0, duration_s - (time.monotonic() - start)))
                if sleep_for > 0:
                    time.sleep(sleep_for)
        except KeyboardInterrupt:
            pass
        finally:
            self._running = False
            if self._model_loaded:
                self._enact_runtime_strategy(Strategy.EVICT_COLD)
