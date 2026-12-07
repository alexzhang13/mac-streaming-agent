"""HUD counter semantics without loading a model or sampling the machine."""
from types import SimpleNamespace
from unittest.mock import patch

from tinyjarvis.agent.loop import TinyJarvisAgent
from tinyjarvis.control import Strategy
from tinyjarvis.control.policy import NormalizedPressure, PolicyDecision
from tinyjarvis.monitor.sensors import SystemMetrics


def test_hud_reports_process_cpu_and_live_cache_separately_from_system_power(tmp_path):
    agent = TinyJarvisAgent.__new__(TinyJarvisAgent)
    agent._hud_cpu_sample = (10.0, 2.0)
    agent.env = SimpleNamespace(profile=SimpleNamespace(chip="test", has_fan=False))
    agent.debug = True
    agent._model_loaded = True
    agent._strategy = Strategy.FULL_BURST
    agent.enforce_policy = True
    agent.with_vision = False
    agent.vision_latest = 0
    agent._last_tok_s = 12.0
    agent._in_turn = True
    agent.memory = None
    agent._stream = SimpleNamespace(context=512, cache_bytes=4096)
    agent.budget = 16384
    agent._inbox = []
    agent.index = None
    agent.state_dir = tmp_path
    agent._activity = "writing"
    agent._last_obs_summary = ""
    agent._last_sensing_error = None
    agent._notification = None
    agent._context_reset_id = None
    agent._context_reset_error = None
    snap = SimpleNamespace(
        metrics=SystemMetrics(ts=0, system_power_w=30, agent_footprint_mb=128, swap_used_gib=2.5, pressure_level=2, fan_rpm=1500, ecpu_active_pct=35, gpu_pstate=4.2),
        decision=PolicyDecision(Strategy.FULL_BURST, "test", NormalizedPressure()),
    )
    with patch("tinyjarvis.agent.loop.time.monotonic", return_value=12.0), patch(
        "tinyjarvis.agent.loop.time.process_time", return_value=3.0
    ):
        payload = agent.build_hud_payload(snap)
    assert payload["metrics"]["agent_cpu_pct"] == 50.0
    assert payload["metrics"]["agent_power_w"] is None
    assert payload["metrics"]["system_power_w"] == 30
    assert payload["metrics"]["agent_footprint_mb"] == 128
    assert payload["metrics"]["swap_used_gib"] == 2.5
    assert payload["metrics"]["pressure_level"] == 2
    assert payload["metrics"]["fan_rpm"] == 1500
    assert payload["metrics"]["ecpu_active_pct"] == 35
    assert payload["metrics"]["gpu_pstate"] == 4.2
    assert payload["context"]["window_tokens"] == 512
    assert payload["context"]["cache_bytes"] == 4096

    agent._stream = None
    with patch("tinyjarvis.agent.loop.time.monotonic", return_value=14.0), patch(
        "tinyjarvis.agent.loop.time.process_time", return_value=3.5
    ):
        payload = agent.build_hud_payload(snap)
    assert payload["metrics"]["agent_cpu_pct"] == 25.0
    assert payload["context"]["window_tokens"] == 0
    assert payload["context"]["cache_bytes"] == 0

    agent.enforce_policy = False
    snap.decision = PolicyDecision(Strategy.EVICT_COLD, "memory pressure", NormalizedPressure())
    with patch("tinyjarvis.agent.loop.time.monotonic", return_value=16.0), patch(
        "tinyjarvis.agent.loop.time.process_time", return_value=3.5
    ):
        payload = agent.build_hud_payload(snap)
    assert payload["strategy"]["code"] == "S4 EVICT_COLD"
    assert payload["strategy"]["running"] == "S0 FULL_BURST"
    assert payload["strategy"]["enforced"] is False
    assert payload["strategy"]["duty_cycle"] == 1.0
    assert payload["strategy"]["capture_profile"] == "balanced"
