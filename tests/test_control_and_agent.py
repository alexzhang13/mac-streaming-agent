"""Tests for zero-root hardware sensors, Mac-agnostic strategy policy, and Agent <-> Environment bridge."""

from __future__ import annotations

import json
import time
from pathlib import Path

from core.agent import AgentEnvironment, TinyJarvisAgent
from core.control import AdaptivePolicy, Strategy, get_spec
from core.env import CaptureBudget
from core.monitor import HardwareProfile, SensorMonitor, SystemMetrics


def _m4_pro() -> HardwareProfile:
    return HardwareProfile(
        chip="Apple M4 Pro",
        total_ram_gib=24.0,
        p_cores=10,
        e_cores=4,
        has_fan=True,
        fan_min_rpm=1350.0,
        fan_max_rpm=5777.0,
    )


def _m2_air_fanless() -> HardwareProfile:
    return HardwareProfile(
        chip="Apple M2",
        total_ram_gib=16.0,
        p_cores=4,
        e_cores=4,
        has_fan=False,
        fan_min_rpm=0.0,
        fan_max_rpm=0.0,
    )


def _m4_max_128() -> HardwareProfile:
    return HardwareProfile(
        chip="Apple M4 Max",
        total_ram_gib=128.0,
        p_cores=12,
        e_cores=4,
        has_fan=True,
        fan_min_rpm=1350.0,
        fan_max_rpm=5800.0,
    )


def _metrics(**kw) -> SystemMetrics:
    base = dict(
        ts=time.time(),
        system_power_w=14.0,
        gpu_power_w=0.4,
        cpu_power_w=1.2,
        mem_used_gib=14.0,
        mem_total_gib=24.0,
        compress_mbps=0.0,
        swapout_mbps=0.0,
        swap_used_gib=1.0,
        pressure_level=1,
        agent_footprint_mb=3000.0,
        mem_bw_power_w=2.0,
        gpu_active_pct=15.0,
        gpu_pstate=1.0,
        die_temp_c=45.0,
        fan_rpm=1350.0,
        fan_pct=0.0,
        pcpu_active_pct=10.0,
        ecpu_active_pct=20.0,
        on_battery=False,
        battery_pct=95,
    )
    base.update(kw)
    return SystemMetrics(**base)


def test_live_sensor_monitor_self_calibrates():
    with SensorMonitor() as mon:
        assert mon.profile.total_ram_gib >= 8.0
        assert mon.profile.p_cores >= 1
        time.sleep(0.08)
        m = mon.sample()
        assert m.mem_used_gib > 0.5
        assert m.mem_total_gib == mon.profile.total_ram_gib
        assert m.agent_footprint_mb > 1.0
        line = m.format_for_agent("S0 FULL_BURST", tok_s=65.0)
        assert line.startswith("[SYS ") and "strategy=S0 FULL_BURST" in line


def test_dvfs_aware_contention_and_hysteresis():
    policy = AdaptivePolicy(_m4_pro(), solo_token_ms=14.0, quiet_ramp_s=2.0)

    # Low-duty DVFS slowdown (27 ms/tok while GPU active is only 30%) must NOT false-trigger pause!
    d = policy.evaluate(_metrics(gpu_active_pct=30.0), recent_token_ms=27.0, now=0.0)
    assert d.strategy == Strategy.FULL_BURST

    # True external GPU contention (GPU 98% + tok_ms 28ms = 2.0x solo) -> IMMEDIATE pause
    d = policy.evaluate(_metrics(gpu_active_pct=98.0, gpu_pstate=15.0), recent_token_ms=28.0, now=1.0)
    assert d.strategy == Strategy.PAUSE_WARM and d.changed is True

    # Low-clock 60Hz WindowServer compositing (65% active at P-state 1.5) must NOT block recovery!
    d_hold = policy.evaluate(_metrics(gpu_active_pct=65.0, gpu_pstate=1.5), now=2.0)
    assert d_hold.strategy == Strategy.PAUSE_WARM and d_hold.changed is False

    d_eco = policy.evaluate(_metrics(gpu_active_pct=65.0, gpu_pstate=1.5), now=4.1)
    assert d_eco.strategy == Strategy.ECO_CRUISE and d_eco.changed is True

    d_full = policy.evaluate(_metrics(gpu_active_pct=15.0, gpu_pstate=1.0), now=6.2)
    assert d_full.strategy == Strategy.FULL_BURST and d_full.changed is True


def test_other_process_gpu_share_pauses_even_when_agent_barely_slows():
    # A 60 Hz renderer uses ~50-65% of the GPU, but the agent wins arbitration and slows only ~1.2x,
    # so the token-slowdown rule alone does not fire (measured on an M5, 2026-12-06).
    m = _metrics(gpu_active_pct=97.0, gpu_pstate=12.0, gpu_other_pct=9.0, gpu_self_pct=86.0)  # starved renderer
    d = AdaptivePolicy(_m4_pro(), solo_token_ms=26.0).evaluate(m, recent_token_ms=31.0, now=0.0)
    assert d.strategy == Strategy.PAUSE_WARM and "other_gpu" in d.reason
    d_v1 = AdaptivePolicy(_m4_pro(), solo_token_ms=26.0, use_gpu_clients=False).evaluate(m, recent_token_ms=31.0, now=0.0)
    assert d_v1.strategy == Strategy.FULL_BURST
    # The idle desktop's own compositing (~1-2%) never pauses the agent.
    d_idle = AdaptivePolicy(_m4_pro(), solo_token_ms=26.0).evaluate(
        _metrics(gpu_active_pct=95.0, gpu_other_pct=0.9, gpu_self_pct=93.0), recent_token_ms=26.0, now=0.0)
    assert d_idle.strategy == Strategy.FULL_BURST



def test_memory_traffic_rule_is_opt_in_and_reads_cpu_side_traffic():
    # E10: a one-thread memory-bound app keeps few P-cores busy, so only DRAM traffic reveals it. CPU-side traffic is
    # all memory-controller traffic minus the GPU's (the agent's own traffic is almost all GPU).
    busy = _metrics(gpu_active_pct=95.0, gpu_other_pct=0.5, gpu_self_pct=93.0, mem_bw_gbps=75.0, gpu_bw_gbps=35.0)
    idle = _metrics(gpu_active_pct=95.0, gpu_other_pct=0.5, gpu_self_pct=93.0, mem_bw_gbps=40.0, gpu_bw_gbps=36.0)
    on = lambda: AdaptivePolicy(_m4_pro(), solo_token_ms=26.0, use_bw_rule=True)  # noqa: E731
    d = on().evaluate(busy, recent_token_ms=27.0, now=0.0)
    assert d.strategy == Strategy.PAUSE_WARM and "cpu_bw" in d.reason
    assert on().evaluate(idle, recent_token_ms=27.0, now=0.0).strategy == Strategy.FULL_BURST
    # Off by default: earlier experiments keep the policy they were measured with.
    assert AdaptivePolicy(_m4_pro(), solo_token_ms=26.0).evaluate(busy, recent_token_ms=27.0, now=0.0).strategy == Strategy.FULL_BURST


def test_own_queued_work_between_steps_does_not_pause_when_clients_are_known():
    # E10 (e10_v1, M5, 2026-12-07): between questions the GPU still runs the agent's own prefill and no token timing
    # is available. Whole-GPU heuristics read that as external load; per-process accounting shows 0.2% other.
    m = _metrics(gpu_active_pct=92.0, gpu_pstate=12.0, gpu_other_pct=0.2, gpu_self_pct=91.0)
    d = AdaptivePolicy(_m4_pro(), solo_token_ms=22.0).evaluate(m, recent_token_ms=None, now=0.0)
    assert d.strategy == Strategy.FULL_BURST
    # Without per-process accounting the fallback still treats it as external (the old behaviour).
    d_v1 = AdaptivePolicy(_m4_pro(), solo_token_ms=22.0, use_gpu_clients=False).evaluate(m, recent_token_ms=None, now=0.0)
    assert d_v1.strategy == Strategy.PAUSE_WARM

def test_generalization_across_fanless_air_and_128gb_max():
    # Fanless 16 GB MacBook Air defaults to ECO_CRUISE when quiet (unless user_boost=True)
    air_policy = AdaptivePolicy(_m2_air_fanless(), quiet_ramp_s=1.0)
    d_air = air_policy.evaluate(_metrics(mem_used_gib=9.0, mem_total_gib=16.0, die_temp_c=48.0, fan_pct=None), now=0.0)
    assert d_air.strategy == Strategy.ECO_CRUISE

    # User boost overrides fanless eco ceiling after quiet ramp
    air_policy.evaluate(_metrics(mem_used_gib=9.0, mem_total_gib=16.0, die_temp_c=48.0, fan_pct=None), user_boost=True, now=1.0)
    d_boost = air_policy.evaluate(
        _metrics(mem_used_gib=9.0, mem_total_gib=16.0, die_temp_c=48.0, fan_pct=None), user_boost=True, now=2.5
    )
    assert d_boost.strategy == Strategy.FULL_BURST

    # Fanless Air has tighter thermal ceiling (72C -> PAUSE_WARM)
    d_hot = air_policy.evaluate(_metrics(mem_used_gib=9.0, mem_total_gib=16.0, die_temp_c=73.0, fan_pct=None), now=3.0)
    assert d_hot.strategy == Strategy.PAUSE_WARM

    # 128 GB M4 Max with 60 GB used still has 68 GB headroom -> FULL_BURST (never hardcoded to 20 GB!)
    max_policy = AdaptivePolicy(_m4_max_128())
    d_max = max_policy.evaluate(_metrics(mem_used_gib=60.0, mem_total_gib=128.0), now=0.0)
    assert d_max.strategy == Strategy.FULL_BURST


def test_memory_escalation_and_graceful_sensor_degradation():
    policy = AdaptivePolicy(_m4_pro(), unload_dwell_s=20.0)

    # All undocumented sensors unavailable (None) -> still detects compression & swap safely
    m_comp = _metrics(
        system_power_w=None,
        gpu_power_w=None,
        mem_bw_power_w=None,
        gpu_active_pct=None,
        die_temp_c=None,
        fan_pct=None,
        pcpu_active_pct=None,
        compress_mbps=400.0,
    )
    d1 = policy.evaluate(m_comp, now=0.0)
    assert d1.strategy == Strategy.TRIM_MEMORY

    # Critical pressure -> EVICT_COLD immediately
    m_crit = _metrics(pressure_level=4, swapout_mbps=50.0)
    d2 = policy.evaluate(m_crit, now=1.0)
    assert d2.strategy == Strategy.EVICT_COLD

    # Stays evicted during unload_dwell_s even if quiet returns briefly
    assert policy.evaluate(_metrics(), now=5.0).strategy == Strategy.EVICT_COLD
    assert policy.evaluate(_metrics(), now=26.0).strategy < Strategy.EVICT_COLD


def test_agent_environment_and_hud_state_bridge(tmp_path: Path):
    hud_path = tmp_path / "hud_state.json"
    db_path = tmp_path / "history.db"

    with AgentEnvironment(db_path=db_path, enable_screen=False, persist_history=False) as env:
        agent = TinyJarvisAgent(env, debug=True, with_llm=False, hud_state_path=hud_path)
        note = agent.notify(
            "TinyJarvis",
            "You've revisited StreamingLLM KV eviction 3 times — want a summary?",
            search_hint="StreamingLLM RoPE cache position shifting",
        )
        time.sleep(0.06)
        snap = agent.tick(force_screen=False)

        assert hud_path.exists()
        payload = json.loads(hud_path.read_text(encoding="utf-8"))
        assert payload["debug_mode"] is True
        assert payload["mode"] == "dry_run"
        assert payload["strategy"]["code"] == snap.decision.strategy.short_code
        assert payload["notification"]["id"] == note.id
        assert payload["notification"]["search_hint"] == "StreamingLLM RoPE cache position shifting"
        assert "cpu_power_w" in payload["metrics"]
        assert payload["metrics"]["mem_total_gib"] == env.profile.total_ram_gib

        # Verify every Strategy maps cleanly to a valid core.env.CaptureBudget preset
        for s in Strategy:
            spec = get_spec(s)
            b = CaptureBudget.preset(spec.capture_profile)
            assert b.profile == spec.capture_profile
