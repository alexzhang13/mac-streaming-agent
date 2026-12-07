"""Mac-agnostic, self-calibrating policy router for discrete strategies.

Design principles (grounded in M4 Pro study + generalizable to any Apple Silicon Mac):
  1. Never hardcode Mac-specific power/RAM numbers. Convert every sensor into
     dimensionless 0..1 pressure scores using `HardwareProfile` + calibrated `solo_tok_ms`.
  2. DVFS-aware contention detection: while active, require BOTH high GPU occupancy and
     elevated per-token latency before declaring external GPU contention, so low-duty
     GPU downclocking never causes false pauses.
  3. Two timescales with AIMD hysteresis:
       - Down-shift immediately (1 sample, <30 ms) when contention spikes.
       - Up-shift smoothly (`PAUSE_WARM -> ECO_CRUISE -> FULL_BURST`) only after sustained
         quiet seconds, with a longer dwell time before reloading an evicted model.
  4. Graceful sensor degradation: if any undocumented channel reads `None`, fall back
     cleanly to the remaining available signals.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Protocol

from core.control.strategies import Strategy
from core.monitor.sensors import HardwareProfile, SystemMetrics


@dataclass(frozen=True)
class NormalizedPressure:
    """Universal 0.0 (idle) to 1.0 (saturated) pressure scores across any Mac."""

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
    """Default swappable strategy router with self-calibration and AIMD hysteresis."""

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
        # Memory-traffic rule (opt-in; E10, 2026-12-07): pause when CPU-side DRAM traffic (all memory-controller
        # traffic minus the GPU's) is high. The agent's own traffic is almost all GPU, so CPU-side traffic is the
        # user's. Measured on the M5: <=5.9 GB/s with the user idle (agent running or paused), 8-21 GB/s during a
        # compile, ~115 GB/s from the 4-thread memory-bound app (sess_v1, fact_v1). Off by default so earlier
        # results keep the policy they were measured with.
        self.use_bw_rule = use_bw_rule
        # Evaluation only: switch off individual rules ("thermal", "memory", "hysteresis") to measure what each buys.
        self.ablate = frozenset(ablate)
        # Read other processes' GPU time directly (IORegistry per-client accounting). With this off, the policy
        # infers GPU contention only from its own token slowdown, which an evaluation showed is too weak: the
        # agent wins GPU arbitration, so a 60 Hz renderer starved while the agent slowed by only ~1.2x.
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
        """Update the model's measured uncontended ms/token on this specific Mac."""
        if solo_token_ms > 0.5:
            self.solo_token_ms = solo_token_ms

    def score(
        self,
        m: SystemMetrics,
        *,
        recent_token_ms: float | None = None,
        model_footprint_gib: float = 3.0,
    ) -> tuple[NormalizedPressure, list[str]]:
        """Normalize raw host metrics into dimensionless 0..1 pressure scores."""
        reasons: list[str] = []

        # 1. GPU / Memory-Bandwidth contention (DVFS & P-state aware!)
        gpu_score = 0.0
        agent_is_generating = self._strategy in (Strategy.FULL_BURST, Strategy.ECO_CRUISE)
        # With per-process GPU accounting, other apps' GPU time (below) is the GPU signal. The whole-GPU heuristics
        # here are only a fallback without it: they cannot tell the agent's own queued work from the user's, and
        # in a question-answering workload (E10, e10_v1, 2026-12-07) they paused the agent on its own prefill on
        # 6% of ticks, so it answered 9 of 70 questions. In the note-writing runs they fired on <=0.5% of ticks.
        have_clients = self.use_gpu_clients and m.gpu_other_pct is not None
        if m.gpu_active_pct is not None and not have_clients:
            if not agent_is_generating:
                # While paused/unloaded, weight GPU residency by P-state so low-clock 60/120Hz
                # WindowServer compositing (P-state ~1-2, ~2-3W) never blocks recovery.
                pstate_weight = min(1.0, m.gpu_pstate / 8.0) if m.gpu_pstate is not None else 1.0
                eff_gpu = m.gpu_active_pct * pstate_weight
                gpu_score = _clamp01((eff_gpu - 20.0) / 35.0)
                if eff_gpu >= 40.0:
                    reasons.append(f"ext_gpu={m.gpu_active_pct:.0f}%@P{m.gpu_pstate or 0:.0f}")
            elif recent_token_ms is not None:
                ratio = recent_token_ms / self.solo_token_ms
                # Require BOTH high GPU active AND token slowdown so low-duty DVFS never trips.
                if m.gpu_active_pct >= 75.0 and ratio >= 1.40:
                    gpu_score = _clamp01((ratio - 1.2) / 0.8)
                    reasons.append(f"gpu={m.gpu_active_pct:.0f}% tok={ratio:.2f}x")
            elif m.gpu_active_pct >= 85.0:
                # Dry-run mode (no live LLM generating): high GPU is external.
                gpu_score = _clamp01((m.gpu_active_pct - 40.0) / 45.0)
                reasons.append(f"gpu={m.gpu_active_pct:.0f}%")

        if self.use_gpu_clients and m.gpu_other_pct is not None:
            # Another process is using the GPU; 5% of the GPU's time scores 0.5 (pause). The threshold must be
            # low because an app the agent is starving *looks* small: on an M5 a 60 Hz renderer that needs ~50%
            # of the GPU alone got only 8-24% (median 12%) while the agent ran at full speed, whereas the idle
            # desktop's other processes never exceeded 0.9% with the agent running and 1-2% with it paused.
            # A first version paused at 25% and missed the renderer for 35 s (fact_v0_pilot, 2026-12-06).
            other_score = _clamp01((m.gpu_other_pct - 1.0) / 8.0)
            if other_score > gpu_score:
                gpu_score = other_score
            if m.gpu_other_pct >= 5.0:
                reasons.append(f"other_gpu={m.gpu_other_pct:.0f}%")

        # 2. Memory capacity & compression/swap pressure (scales across 16..128 GB Macs)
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

        # 3. Thermal & acoustic pressure (works on both fanless Air and fanned Pro)
        thermal_score = 0.0
        # Fanless Macs have tighter thermal headroom before chassis discomfort/throttling.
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

        # 4. CPU foreground activity (P-cores matter most; E-cores run OS background tasks)
        cpu_score = 0.0
        if m.pcpu_active_pct is not None:
            cpu_score = _clamp01((m.pcpu_active_pct - 25.0) / 35.0)
            if m.pcpu_active_pct >= 38.0:
                reasons.append(f"pcpu={m.pcpu_active_pct:.0f}%")

        if self.use_bw_rule and m.mem_bw_gbps is not None and m.gpu_bw_gbps is not None:
            cpu_bw = m.mem_bw_gbps - m.gpu_bw_gbps  # GB/s; may read negative while the GPU hits in cache
            bw_score = _clamp01((cpu_bw - 8.0) / 20.0)  # 15 GB/s -> 0.35 (run 20%), 20 GB/s -> 0.6 (pause)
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
        """Route to the best discrete Strategy with immediate yield & smooth ramp-up."""
        t = time.monotonic() if now is None else now
        pressure, reasons = self.score(
            metrics,
            recent_token_ms=recent_token_ms,
            model_footprint_gib=model_footprint_gib,
        )

        # Severe memory persistence check -> EVICT_COLD (never thrash on 1-tick spikes)
        if pressure.memory >= 0.95:
            self._severe_mem_streak += 1
        else:
            self._severe_mem_streak = 0

        # Determine desired target strategy purely from current pressure & power ceiling
        if self._severe_mem_streak >= 3 or (metrics.pressure_level >= 4 and "memory" not in self.ablate):
            target = Strategy.EVICT_COLD
        elif pressure.memory >= 0.65:
            target = Strategy.TRIM_MEMORY
        elif pressure.gpu >= 0.50 or pressure.thermal >= 0.85 or pressure.cpu >= 0.60:
            target = Strategy.PAUSE_WARM
        elif pressure.thermal >= 0.45 or pressure.cpu >= 0.35:
            target = Strategy.ECO_CRUISE
        else:
            # Quiet system: honor battery / fanless ceiling unless user requested boost
            if (metrics.on_battery or not self.profile.has_fan) and not user_boost:
                target = Strategy.ECO_CRUISE
            else:
                target = Strategy.FULL_BURST

        prev = self._strategy
        reason_str = ", ".join(reasons) if reasons else ("battery_eco" if target == Strategy.ECO_CRUISE else "quiet")

        # 1. Down-shift (higher Strategy int = more conservative) happens IMMEDIATELY
        if target > prev:
            self._strategy = target
            self._quiet_since = None
            if target == Strategy.EVICT_COLD:
                self._unloaded_since = t
            return PolicyDecision(self._strategy, reason_str, pressure, changed=True)

        # 2. Up-shift (lower Strategy int = more compute) requires quiet hysteresis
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
                # Step smoothly one level at a time (e.g. PAUSE_WARM -> ECO_CRUISE -> FULL_BURST)
                next_s = Strategy(max(int(target), int(prev) - 1))
                # If recovering from TRIM_MEMORY directly into quiet, skip redundant PAUSE_WARM wait
                if prev == Strategy.TRIM_MEMORY and target <= Strategy.ECO_CRUISE:
                    next_s = Strategy.ECO_CRUISE
                self._strategy = next_s
                self._quiet_since = t if next_s > target else None
                return PolicyDecision(self._strategy, f"ramp_up({reason_str})", pressure, changed=True)
            return PolicyDecision(self._strategy, f"hysteresis({t - self._quiet_since:.1f}s)", pressure, changed=False)

        # 3. Steady state
        self._quiet_since = None
        return PolicyDecision(self._strategy, reason_str, pressure, changed=False)
