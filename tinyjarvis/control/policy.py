"""Mac-agnostic, self-calibrating policy router for discrete strategies."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Protocol

from tinyjarvis.control.strategies import Strategy
from tinyjarvis.monitor.sensors import HardwareProfile, SystemMetrics


@dataclass(frozen=True)
class NormalizedPressure:

    gpu: float = 0.0
    memory: float = 0.0
    thermal: float = 0.0
    cpu: float = 0.0

    @property
    def overall(self) -> float:
        return max(self.gpu, self.memory, self.thermal, self.cpu)

    def to_dict(self) -> dict[str, float]:
        d = {k: round(v, 3) for k, v in asdict(self).items()}
        d["overall"] = round(self.overall, 3)
        return d


@dataclass(frozen=True)
class PolicyDecision:
    strategy: Strategy
    reason: str
    pressure: NormalizedPressure
    changed: bool = False


class Policy(Protocol):
    def evaluate(
        self,
        metrics: SystemMetrics,
        *,
        recent_token_ms: float | None = None,
        model_footprint_gib: float = 3.0,
        user_boost: bool = False,
        now: float | None = None,
    ) -> PolicyDecision: ...


def _clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


class AdaptivePolicy:

    def __init__(
        self,
        profile: HardwareProfile,
        *,
        solo_token_ms: float = 15.0,
        quiet_ramp_s: float = 3.0,
        unload_dwell_s: float = 30.0,
        initial_strategy: Strategy = Strategy.FULL_BURST,
        use_gpu_clients: bool = True,
        ablate: frozenset[str] | set[str] = frozenset(),
        use_bw_rule: bool = False,
    ) -> None:
        self.profile = profile
        self.use_bw_rule = use_bw_rule
        self.ablate = frozenset(ablate)
        self.use_gpu_clients = use_gpu_clients
        self.solo_token_ms = max(1.0, solo_token_ms)
        self.quiet_ramp_s = quiet_ramp_s
        self.unload_dwell_s = unload_dwell_s

        self._strategy: Strategy = initial_strategy
        self._quiet_since: float | None = None
        self._unloaded_since: float | None = None
        self._severe_mem_streak: int = 0

    @property
    def strategy(self) -> Strategy:
        return self._strategy

    def calibrate_solo_token_ms(self, solo_token_ms: float) -> None:
        if solo_token_ms > 0.5:
            self.solo_token_ms = solo_token_ms

    def score(
        self,
        m: SystemMetrics,
        *,
        recent_token_ms: float | None = None,
        model_footprint_gib: float = 3.0,
    ) -> tuple[NormalizedPressure, list[str]]:
        reasons: list[str] = []

        gpu_score = 0.0
        agent_is_generating = self._strategy in (Strategy.FULL_BURST, Strategy.ECO_CRUISE)
        have_clients = self.use_gpu_clients and m.gpu_other_pct is not None
        if m.gpu_active_pct is not None and not have_clients:
            if not agent_is_generating:
                pstate_weight = min(1.0, m.gpu_pstate / 8.0) if m.gpu_pstate is not None else 1.0
                eff_gpu = m.gpu_active_pct * pstate_weight
                gpu_score = _clamp01((eff_gpu - 20.0) / 35.0)
                if eff_gpu >= 40.0:
                    reasons.append(f"ext_gpu={m.gpu_active_pct:.0f}%@P{m.gpu_pstate or 0:.0f}")
            elif recent_token_ms is not None:
                ratio = recent_token_ms / self.solo_token_ms
                if m.gpu_active_pct >= 75.0 and ratio >= 1.40:
                    gpu_score = _clamp01((ratio - 1.2) / 0.8)
                    reasons.append(f"gpu={m.gpu_active_pct:.0f}% tok={ratio:.2f}x")
            elif m.gpu_active_pct >= 85.0:
                gpu_score = _clamp01((m.gpu_active_pct - 40.0) / 45.0)
                reasons.append(f"gpu={m.gpu_active_pct:.0f}%")

        if self.use_gpu_clients and m.gpu_other_pct is not None:
            other_score = _clamp01((m.gpu_other_pct - 1.0) / 8.0)
            if other_score > gpu_score:
                gpu_score = other_score
            if m.gpu_other_pct >= 5.0:
                reasons.append(f"other_gpu={m.gpu_other_pct:.0f}%")

        mem_score = 0.0
        denom = max(1.5, model_footprint_gib)
        headroom_ratio = m.mem_headroom_gib / denom
        if m.pressure_level >= 4 or m.swapout_mbps >= 20.0:
            mem_score = 1.0
            reasons.append(f"critical_mem(p={m.pressure_level},swap={m.swapout_mbps:.0f}MB/s)")
        elif m.compress_mbps >= 250.0:
            mem_score = max(mem_score, _clamp01(0.65 + (m.compress_mbps - 250.0) / 1000.0))
            reasons.append(f"compress={m.compress_mbps:.0f}MB/s")
        elif headroom_ratio < 0.50:
            mem_score = max(mem_score, _clamp01((0.60 - headroom_ratio) / 0.50))
            reasons.append(f"low_headroom={m.mem_headroom_gib:.1f}GB")

        thermal_score = 0.0
        warm_c = 60.0 if not self.profile.has_fan else 68.0
        hot_c = 72.0 if not self.profile.has_fan else 78.0
        if m.die_temp_c is not None:
            thermal_score = max(thermal_score, _clamp01((m.die_temp_c - warm_c) / (hot_c - warm_c)))
            if m.die_temp_c >= hot_c - 3.0:
                reasons.append(f"temp={m.die_temp_c:.0f}C")
        if m.fan_pct is not None and m.fan_pct >= 12.0:
            fan_s = _clamp01((m.fan_pct - 8.0) / 30.0)
            thermal_score = max(thermal_score, fan_s)
            reasons.append(f"fan={m.fan_pct:.0f}%")

        cpu_score = 0.0
        if m.pcpu_active_pct is not None:
            cpu_score = _clamp01((m.pcpu_active_pct - 25.0) / 35.0)
            if m.pcpu_active_pct >= 38.0:
                reasons.append(f"pcpu={m.pcpu_active_pct:.0f}%")

        if self.use_bw_rule and m.mem_bw_gbps is not None and m.gpu_bw_gbps is not None:
            cpu_bw = m.mem_bw_gbps - m.gpu_bw_gbps
            bw_score = _clamp01((cpu_bw - 8.0) / 20.0)
            if bw_score > cpu_score:
                cpu_score = bw_score
            if cpu_bw >= 15.0:
                reasons.append(f"cpu_bw={cpu_bw:.0f}GB/s")

        if "thermal" in self.ablate:
            thermal_score = 0.0
        if "memory" in self.ablate:
            mem_score = 0.0
        return NormalizedPressure(gpu=gpu_score, memory=mem_score, thermal=thermal_score, cpu=cpu_score), reasons

    def evaluate(
        self,
        metrics: SystemMetrics,
        *,
        recent_token_ms: float | None = None,
        model_footprint_gib: float = 3.0,
        user_boost: bool = False,
        now: float | None = None,
    ) -> PolicyDecision:
        t = time.monotonic() if now is None else now
        pressure, reasons = self.score(
            metrics,
            recent_token_ms=recent_token_ms,
            model_footprint_gib=model_footprint_gib,
        )

        if pressure.memory >= 0.95:
            self._severe_mem_streak += 1
        else:
            self._severe_mem_streak = 0

        if self._severe_mem_streak >= 3 or (metrics.pressure_level >= 4 and "memory" not in self.ablate):
            target = Strategy.EVICT_COLD
        elif pressure.memory >= 0.65:
            target = Strategy.TRIM_MEMORY
        elif pressure.gpu >= 0.50 or pressure.thermal >= 0.85 or pressure.cpu >= 0.60:
            target = Strategy.PAUSE_WARM
        elif pressure.thermal >= 0.45 or pressure.cpu >= 0.35:
            target = Strategy.ECO_CRUISE
        else:
            if (metrics.on_battery or not self.profile.has_fan) and not user_boost:
                target = Strategy.ECO_CRUISE
            else:
                target = Strategy.FULL_BURST

        prev = self._strategy
        reason_str = ", ".join(reasons) if reasons else ("battery_eco" if target == Strategy.ECO_CRUISE else "quiet")

        if target > prev:
            self._strategy = target
            self._quiet_since = None
            if target == Strategy.EVICT_COLD:
                self._unloaded_since = t
            return PolicyDecision(self._strategy, reason_str, pressure, changed=True)

        if target < prev and "hysteresis" in self.ablate:
            self._strategy = target
            self._quiet_since = None
            return PolicyDecision(self._strategy, f"no_hysteresis({reason_str})", pressure, changed=True)
        if target < prev:
            if self._quiet_since is None:
                self._quiet_since = t
                return PolicyDecision(self._strategy, f"holding({reason_str})", pressure, changed=False)

            dwell_needed = self.unload_dwell_s if prev == Strategy.EVICT_COLD else self.quiet_ramp_s
            if (t - self._quiet_since) >= dwell_needed:
                next_s = Strategy(max(int(target), int(prev) - 1))
                if prev == Strategy.TRIM_MEMORY and target <= Strategy.ECO_CRUISE:
                    next_s = Strategy.ECO_CRUISE
                self._strategy = next_s
                self._quiet_since = t if next_s > target else None
                return PolicyDecision(self._strategy, f"ramp_up({reason_str})", pressure, changed=True)
            return PolicyDecision(self._strategy, f"hysteresis({t - self._quiet_since:.1f}s)", pressure, changed=False)

        self._quiet_since = None
        return PolicyDecision(self._strategy, reason_str, pressure, changed=False)
