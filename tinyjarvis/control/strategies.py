"""Discrete operating strategies for the adaptive TinyJarvis runtime."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Strategy(IntEnum):

    FULL_BURST = 0
    ECO_CRUISE = 1
    PAUSE_WARM = 2
    TRIM_MEMORY = 3
    EVICT_COLD = 4

    @property
    def short_code(self) -> str:
        return f"S{int(self)} {self.name}"


@dataclass(frozen=True)
class StrategySpec:

    strategy: Strategy
    label: str
    duty_cycle: float
    mlx_cache_limit_mb: int
    capture_profile: str
    max_subagent_parallel: int = 1
    clear_mlx_cache: bool = False
    shrink_kv_to: int | None = None
    unload_model: bool = False
    description: str = ""


STRATEGIES: dict[Strategy, StrategySpec] = {
    Strategy.FULL_BURST: StrategySpec(
        strategy=Strategy.FULL_BURST,
        label="Full Burst",
        duty_cycle=1.0,
        mlx_cache_limit_mb=256,
        capture_profile="balanced",
        max_subagent_parallel=4,
        description="Peak TPS in short bursts (race-to-idle) when the Mac is cool and idle.",
    ),
    Strategy.ECO_CRUISE: StrategySpec(
        strategy=Strategy.ECO_CRUISE,
        label="Eco Cruise",
        duty_cycle=0.20,
        mlx_cache_limit_mb=128,
        capture_profile="low_power",
        max_subagent_parallel=2,
        description="Paced below the GPU DVFS knee (~85-97% lower GPU watts, near-zero lag).",
    ),
    Strategy.PAUSE_WARM: StrategySpec(
        strategy=Strategy.PAUSE_WARM,
        label="Paused (Warm)",
        duty_cycle=0.0,
        mlx_cache_limit_mb=128,
        capture_profile="low_power",
        max_subagent_parallel=0,
        description="Immediate token yield (~11 ms) for GPU/MemBW/CPU contention; weights stay hot.",
    ),
    Strategy.TRIM_MEMORY: StrategySpec(
        strategy=Strategy.TRIM_MEMORY,
        label="Trim Memory",
        duty_cycle=0.0,
        mlx_cache_limit_mb=64,
        capture_profile="minimal",
        max_subagent_parallel=0,
        clear_mlx_cache=True,
        shrink_kv_to=2048,
        description="Flush MLX dead buffer cache (~1.6 GB in 29 ms) and recycle Vision OCR daemon.",
    ),
    Strategy.EVICT_COLD: StrategySpec(
        strategy=Strategy.EVICT_COLD,
        label="Unloaded (Cold)",
        duty_cycle=0.0,
        mlx_cache_limit_mb=64,
        capture_profile="minimal",
        max_subagent_parallel=0,
        clear_mlx_cache=True,
        unload_model=True,
        description="Unload model weights (~69 ms) under severe RAM/swap pressure; warm reload later.",
    ),
}


def get_spec(strategy: Strategy) -> StrategySpec:
    return STRATEGIES[strategy]
