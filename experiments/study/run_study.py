"""Comprehensive paper-style experimental suite on Apple M4 Pro with real StreamingLLM.

Usage:
    uv run python experiments/study/run_study.py --exp 1
    uv run python experiments/study/run_study.py --exp 2
    ...
    uv run python experiments/study/run_study.py --exp 6

Each experiment runs in a clean process, enforces SafetyGuard on every sample,
and writes raw telemetry CSV + structured summary JSON to:
    experiments/study/results/exp<N>_<name>/
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent
RESULTS_ROOT = STUDY_DIR / "results"
WORKLOADS_PY = STUDY_DIR / "workloads.py"

sys.path.insert(0, str(STUDY_DIR))

from agent_engine import (
    QOS_BACKGROUND,
    QOS_USER_INTERACTIVE,
    QOS_UTILITY,
    BackgroundAgent,
)
from telemetry import (
    SafetyGuard,
    SafetyLimits,
    SystemMonitor,
    TelemetrySample,
    thermal_warning_text,
    write_csv,
)


class ForegroundProc:
    """Manages an external foreground workload subprocess and collects its JSON metrics."""

    def __init__(self, name: str, duration: float, extra_args: list[str] | None = None) -> None:
        self.name = name
        self.duration = duration
        self.extra_args = extra_args or []
        self.proc: subprocess.Popen | None = None
        self.records: list[dict] = []
        self._lock = threading.Lock()
        self._reader: threading.Thread | None = None

    def start(self) -> None:
        cmd = [sys.executable, str(WORKLOADS_PY), self.name, "--duration", str(self.duration)] + self.extra_args
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                rec["wall_t"] = time.perf_counter()
                with self._lock:
                    self.records.append(rec)
            except json.JSONDecodeError:
                pass

    def latest_metric(self, key: str, window_s: float = 0.6) -> float:
        now = time.perf_counter()
        with self._lock:
            vals = [r[key] for r in self.records if key in r and (now - r["wall_t"]) <= window_s]
        return statistics.fmean(vals) if vals else 0.0

    def all_values(self, key: str, skip_first: int = 2) -> list[float]:
        with self._lock:
            vals = [r[key] for r in self.records if key in r]
        return vals[skip_first:] if len(vals) > skip_first else vals

    def stop(self) -> None:
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.send_signal(signal.SIGTERM)
                try:
                    self.proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
            self.proc = None
        if self._reader is not None:
            self._reader.join(timeout=1.0)
            self._reader = None


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[idx]


def summarize_phase(samples: list[TelemetrySample], phase: str) -> dict:
    grp = [s for s in samples if s.phase == phase]
    if not grp:
        return {}

    def avg(attr: str) -> float | None:
        vs = [getattr(s, attr) for s in grp if getattr(s, attr) is not None]
        return round(statistics.fmean(vs), 3) if vs else None

    def mxv(attr: str) -> float | None:
        vs = [getattr(s, attr) for s in grp if getattr(s, attr) is not None]
        return round(max(vs), 3) if vs else None

    return {
        "n": len(grp),
        "die_temp_mean_c": avg("die_temp_mean_c"),
        "die_temp_max_c": mxv("die_temp_max_c"),
        "fan0_rpm_max": mxv("fan0_rpm"),
        "system_power_w": avg("system_power_w"),
        "gpu_power_w": avg("gpu_power_w"),
        "cpu_power_w": avg("cpu_power_w"),
        "dram_power_w": avg("dram_power_w"),
        "mem_ctrl_power_w": avg("mem_ctrl_power_w"),
        "gpu_active_pct": avg("gpu_active_pct"),
        "gpu_pstate_weighted": avg("gpu_pstate_weighted"),
        "pcpu_active_pct": avg("pcpu_active_pct"),
        "ecpu_active_pct": avg("ecpu_active_pct"),
        "mem_used_gib": avg("mem_used_gib"),
        "compress_mbps_max": mxv("compress_mbps"),
        "swapout_mbps_max": mxv("swapout_mbps"),
        "swap_used_gib_max": mxv("swap_used_gib"),
        "pressure_max": max(s.pressure for s in grp),
        "agent_footprint_mb": avg("agent_footprint_mb"),
        "mlx_active_mb": avg("mlx_active_mb"),
        "mlx_cache_mb": avg("mlx_cache_mb"),
        "agent_tok_s": avg("agent_tok_s"),
    }


def poll_loop(
    duration: float,
    phase: str,
    mon: SystemMonitor,
    guard: SafetyGuard,
    samples: list[TelemetrySample],
    agent: BackgroundAgent | None = None,
    fg: ForegroundProc | None = None,
    fg_key: str = "",
    interval: float = 0.25,
) -> str | None:
    deadline = time.perf_counter() + duration
    while time.perf_counter() < deadline:
        active_mb, cache_mb = agent.mlx_mem_mb() if agent is not None else (0.0, 0.0)
        toks = agent.tok_s() if agent is not None else 0.0
        fg_val = fg.latest_metric(fg_key) if (fg is not None and fg_key) else 0.0
        s = mon.sample(
            phase,
            mlx_active_mb=active_mb,
            mlx_cache_mb=cache_mb,
            agent_tok_s=toks,
            fg_metric=fg_val,
        )
        samples.append(s)
        trip = guard.check(s)
        if trip:
            s.note = trip
            return trip
        rem = deadline - time.perf_counter()
        if rem > 0.02:
            time.sleep(min(interval, rem))
    return None


# ==============================================================================
# EXP 1: Reference Baseline Profile of Real Loaded Qwen3.5-4B StreamingLLM
# ==============================================================================
def run_exp1() -> None:
    out = RESULTS_ROOT / "exp1_llm_baseline"
    out.mkdir(parents=True, exist_ok=True)
    mon = SystemMonitor()
    guard = SafetyGuard()
    samples: list[TelemetrySample] = []
    agent = BackgroundAgent(budget=8192, cache_limit_mb=256)
    meta: dict = {"exp": "exp1_llm_baseline", "thermal_before": thermal_warning_text()}
    trip = None

    try:
        print("[exp1] Phase 1: Idle baseline (8s)...")
        trip = poll_loop(8.0, "idle", mon, guard, samples)
        if not trip:
            print("[exp1] Phase 2: Loading Qwen3.5-4B-MLX-4bit & prefilling 2048 tokens...")
            load_s = agent.load(cache_limit_mb=256)
            active_mb, cache_mb = agent.mlx_mem_mb()
            samples.append(mon.sample("load", mlx_active_mb=active_mb, mlx_cache_mb=cache_mb, note=f"load={load_s:.2f}s"))
            prefill_s, ctx = agent.prefill_tokens(2048)
            active_mb, cache_mb = agent.mlx_mem_mb()
            samples.append(mon.sample("prefill", mlx_active_mb=active_mb, mlx_cache_mb=cache_mb, note=f"prefill={prefill_s:.2f}s ctx={ctx}"))
            meta["load_s"] = round(load_s, 3)
            meta["prefill_s"] = round(prefill_s, 3)
            meta["prefill_ctx"] = ctx

            print("[exp1] Phase 3: Continuous unthrottled decode (35s)...")
            agent.start_decoding(duty_cycle=1.0, qos=QOS_UTILITY)
            trip = poll_loop(35.0, "decode_full", mon, guard, samples, agent=agent)

        if not trip:
            print("[exp1] Phase 4: Instant pause & thermal cooldown (18s)...")
            pause_ms = agent.set_duty_cycle(0.0) * 1e3
            meta["pause_latency_ms"] = round(pause_ms, 2)
            trip = poll_loop(18.0, "paused_cooldown", mon, guard, samples, agent=agent)

        print("[exp1] Phase 5: Unload model & settle (5s)...")
        unload_ms = agent.unload() * 1e3
        meta["unload_latency_ms"] = round(unload_ms, 2)
        poll_loop(5.0, "unloaded", mon, guard, samples, agent=agent)
    finally:
        agent.unload()
        meta["trip"] = trip
        meta["thermal_after"] = thermal_warning_text()
        meta["total_tokens"] = agent.total_tokens
        meta["phases"] = {
            p: summarize_phase(samples, p)
            for p in ["idle", "decode_full", "paused_cooldown", "unloaded"]
        }
        write_csv(samples, out / "samples.csv")
        (out / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
        mon.close()
        print("[exp1] Done:", json.dumps(meta["phases"], indent=2))


# ==============================================================================
# EXP 2: Foreground Interference Matrix + QoS-on-GPU Check
# ==============================================================================
def run_exp2() -> None:
    out = RESULTS_ROOT / "exp2_interference"
    out.mkdir(parents=True, exist_ok=True)
    mon = SystemMonitor()
    guard = SafetyGuard()
    samples: list[TelemetrySample] = []
    agent = BackgroundAgent(budget=8192, cache_limit_mb=256)
    fg_stats: dict[str, dict] = {}
    meta: dict = {"exp": "exp2_interference", "thermal_before": thermal_warning_text()}
    trip = None

    def run_fg_phase(phase: str, wl: str, key: str, duration: float, use_agent: bool) -> str | None:
        fg = ForegroundProc(wl, duration + 2.0)
        fg.start()
        # Let subprocess start up for 0.8s before sampling
        time.sleep(0.8)
        t = poll_loop(duration, phase, mon, guard, samples, agent=agent if use_agent else None, fg=fg, fg_key=key)
        fg.stop()
        vals = fg.all_values(key)
        fg_stats[phase] = {
            "workload": wl,
            "metric": key,
            "n": len(vals),
            "mean": round(statistics.fmean(vals), 3) if vals else 0.0,
            "p50": round(pct(vals, 0.50), 3),
            "p95": round(pct(vals, 0.95), 3),
            "p99": round(pct(vals, 0.99), 3),
        }
        return t

    try:
        print("[exp2] Solo baselines (no LLM loaded)...")
        for wl, key in [("fg_gpu", "frame_ms"), ("fg_membw", "batch_ms"), ("fg_cpu_ui", "ui_frame_ms")]:
            trip = run_fg_phase(f"solo_{wl}", wl, key, 10.0, use_agent=False)
            if trip:
                break
            time.sleep(2.0)

        if not trip:
            print("[exp2] Loading Qwen3.5-4B-MLX-4bit & measuring solo LLM...")
            agent.load(cache_limit_mb=256)
            agent.prefill_tokens(1024)
            agent.start_decoding(duty_cycle=1.0, qos=QOS_UTILITY)
            trip = poll_loop(8.0, "solo_llm", mon, guard, samples, agent=agent)

        if not trip:
            for wl, key in [("fg_gpu", "frame_ms"), ("fg_membw", "batch_ms"), ("fg_cpu_ui", "ui_frame_ms")]:
                print(f"[exp2] Concurrent LLM + {wl}...")
                trip = run_fg_phase(f"both_{wl}", wl, key, 12.0, use_agent=True)
                if trip:
                    break
                poll_loop(3.0, f"gap_{wl}", mon, guard, samples, agent=agent)

        if not trip:
            print("[exp2] Testing QoS on MLX GPU decode during fg_gpu...")
            for qname, qval in [
                ("qos_bg", QOS_BACKGROUND),
                ("qos_util", QOS_UTILITY),
                ("qos_inter", QOS_USER_INTERACTIVE),
            ]:
                agent.set_qos(qval)
                trip = run_fg_phase(f"{qname}_fg_gpu", "fg_gpu", "frame_ms", 8.0, use_agent=True)
                if trip:
                    break
    finally:
        agent.unload()
        meta["trip"] = trip
        meta["thermal_after"] = thermal_warning_text()
        meta["fg_stats"] = fg_stats
        meta["phases"] = {p: summarize_phase(samples, p) for p in dict.fromkeys(s.phase for s in samples)}
        write_csv(samples, out / "samples.csv")
        (out / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
        mon.close()
        print("[exp2] Done. FG stats:", json.dumps(fg_stats, indent=2))


# ==============================================================================
# EXP 3: Token Pacing & Duty-Cycle Pareto Sweep
# ==============================================================================
def run_exp3() -> None:
    out = RESULTS_ROOT / "exp3_pacing_sweep"
    out.mkdir(parents=True, exist_ok=True)
    mon = SystemMonitor()
    guard = SafetyGuard()
    samples: list[TelemetrySample] = []
    agent = BackgroundAgent(budget=8192, cache_limit_mb=256)
    fg_stats: dict[str, dict] = {}
    meta: dict = {"exp": "exp3_pacing_sweep", "thermal_before": thermal_warning_text()}
    trip = None

    duties = [1.0, 0.50, 0.25, 0.10, 0.0]

    try:
        print("[exp3] Loading Qwen3.5-4B-MLX-4bit...")
        agent.load(cache_limit_mb=256)
        agent.prefill_tokens(1024)
        agent.start_decoding(duty_cycle=1.0, qos=QOS_UTILITY)

        print("[exp3] Part A: Solo LLM pacing sweep (power / GPU / tok_s)...")
        for dc in duties:
            phase = f"solo_dc_{int(dc*100)}"
            agent.set_duty_cycle(dc)
            time.sleep(1.5)
            trip = poll_loop(8.0, phase, mon, guard, samples, agent=agent)
            if trip:
                break

        if not trip:
            print("[exp3] Part B: Concurrent FG-GPU + LLM pacing sweep (Pareto frontier)...")
            for dc in duties:
                phase = f"conc_dc_{int(dc*100)}"
                agent.set_duty_cycle(dc)
                fg = ForegroundProc("fg_gpu", 14.0)
                fg.start()
                time.sleep(1.0)
                trip = poll_loop(10.0, phase, mon, guard, samples, agent=agent, fg=fg, fg_key="frame_ms")
                fg.stop()
                vals = fg.all_values("frame_ms")
                fg_stats[phase] = {
                    "duty_cycle": dc,
                    "n": len(vals),
                    "frame_ms_mean": round(statistics.fmean(vals), 3) if vals else 0.0,
                    "frame_ms_p50": round(pct(vals, 0.50), 3),
                    "frame_ms_p95": round(pct(vals, 0.95), 3),
                    "frame_ms_p99": round(pct(vals, 0.99), 3),
                }
                if trip:
                    break
                time.sleep(1.5)
    finally:
        agent.unload()
        meta["trip"] = trip
        meta["thermal_after"] = thermal_warning_text()
        meta["fg_stats"] = fg_stats
        meta["phases"] = {p: summarize_phase(samples, p) for p in dict.fromkeys(s.phase for s in samples)}
        write_csv(samples, out / "samples.csv")
        (out / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
        mon.close()
        print("[exp3] Done. Concurrent FG-GPU stats:", json.dumps(fg_stats, indent=2))


# ==============================================================================
# EXP 4: Live Unified Memory & Cache Mitigation Waterfall (8K Context)
# ==============================================================================
def run_exp4() -> None:
    out = RESULTS_ROOT / "exp4_memory_mitigations"
    out.mkdir(parents=True, exist_ok=True)
    mon = SystemMonitor()
    guard = SafetyGuard(SafetyLimits(max_agent_footprint_mb=6500.0))
    samples: list[TelemetrySample] = []
    # Start with a looser 1.5 GB MLX cache limit so buffer cache visibly accumulates (safe on 24 GB)
    agent = BackgroundAgent(budget=8192, cache_limit_mb=1536)
    steps: list[dict] = []
    meta: dict = {"exp": "exp4_memory_mitigations", "thermal_before": thermal_warning_text()}
    trip = None

    def record_step(name: str, latency_ms: float, note: str = "") -> None:
        # Wait 1.5s and take settled samples so OS footprint & VM counters settle
        poll_loop(1.5, name, mon, guard, samples, agent=agent)
        s = samples[-1]
        steps.append(
            {
                "step": name,
                "action_latency_ms": round(latency_ms, 2),
                "context_tokens": agent.context_tokens(),
                "kv_mb": round(agent.kv_mb(), 2),
                "mlx_active_mb": round(s.mlx_active_mb, 2),
                "mlx_cache_mb": round(s.mlx_cache_mb, 2),
                "agent_footprint_mb": round(s.agent_footprint_mb, 2),
                "mem_used_gib": round(s.mem_used_gib, 3),
                "swap_used_gib": round(s.swap_used_gib, 3),
                "pressure": s.pressure,
                "note": note,
            }
        )
        print(f"[exp4] {name:24s} | lat={latency_ms:7.2f} ms | fp={s.agent_footprint_mb:6.1f} MB | active={s.mlx_active_mb:6.1f} | cache={s.mlx_cache_mb:6.1f} | kv={agent.kv_mb():5.1f} MB | ctx={agent.context_tokens()}")

    try:
        poll_loop(2.0, "0_before_load", mon, guard, samples)
        record_step("0_before_load", 0.0)

        t_load = agent.load(cache_limit_mb=1536)
        record_step("1_loaded_loose_cap", t_load * 1e3)

        # Prefill to 8192 and decode ~150 tokens to build full 8K KV + MLX buffer cache bloat
        t_pre, ctx = agent.prefill_tokens(8192)
        agent.start_decoding(duty_cycle=1.0, qos=QOS_UTILITY)
        trip = poll_loop(4.0, "2_full_8k_active", mon, guard, samples, agent=agent)
        agent.stop_decoding()
        record_step("2_full_8k_loose_cache", t_pre * 1e3, note=f"ctx={ctx}")

        if not trip:
            # Action A: clear_cache + tighten limit to 64 MB
            lat_a = agent.clear_cache(new_limit_mb=64) * 1e3
            record_step("3_clear_cache_cap64", lat_a)

            # Action B: live shrink KV 8192 -> 2048
            lat_b, old_c, new_c = agent.shrink_kv(2048)
            record_step("4_shrink_kv_2048", lat_b * 1e3, note=f"{old_c}->{new_c}")

            # Verify live generation still works after KV shrink!
            agent.start_decoding(duty_cycle=1.0, qos=QOS_UTILITY)
            poll_loop(2.0, "4b_verify_decode_2048", mon, guard, samples, agent=agent)
            toks_after_shrink = agent.tok_s()
            agent.stop_decoding()
            meta["tok_s_after_kv_shrink_2048"] = round(toks_after_shrink, 1)

            # Action C: live shrink KV 2048 -> 512
            lat_c, old_c2, new_c2 = agent.shrink_kv(512)
            record_step("5_shrink_kv_512", lat_c * 1e3, note=f"{old_c2}->{new_c2}")

            # Action D: full model unload
            lat_d = agent.unload() * 1e3
            record_step("6_model_unloaded", lat_d)
            poll_loop(2.5, "6b_unloaded_settled", mon, guard, samples, agent=agent)
            record_step("6b_unloaded_settled", 0.0)

            # Action E: warm reload back to first token
            t_reload = agent.load(cache_limit_mb=256)
            agent.prefill_tokens(512)
            record_step("7_warm_reloaded", t_reload * 1e3)
            meta["warm_reload_s"] = round(t_reload, 3)
    finally:
        agent.unload()
        meta["trip"] = trip
        meta["thermal_after"] = thermal_warning_text()
        meta["steps"] = steps
        write_csv(samples, out / "samples.csv")
        (out / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
        mon.close()


# ==============================================================================
# EXP 5: Thermal Ramp & Immediate Mitigation While User Keeps Working
# ==============================================================================
def run_exp5() -> None:
    out = RESULTS_ROOT / "exp5_thermal_mitigation"
    out.mkdir(parents=True, exist_ok=True)
    mon = SystemMonitor()
    guard = SafetyGuard(SafetyLimits(max_die_temp_c=92.0))
    samples: list[TelemetrySample] = []
    agent = BackgroundAgent(budget=8192, cache_limit_mb=256)
    meta: dict = {"exp": "exp5_thermal_mitigation", "thermal_before": thermal_warning_text()}
    trip = None
    fg_gpu = ForegroundProc("fg_gpu", 100.0)
    fg_cpu = ForegroundProc("fg_cpu_ui", 100.0, extra_args=["--workers", "6"])

    try:
        print("[exp5] Phase 1: Cool idle baseline (8s)...")
        trip = poll_loop(8.0, "1_idle_cool", mon, guard, samples)

        if not trip:
            print("[exp5] Loading Qwen3.5-4B-MLX-4bit...")
            agent.load(cache_limit_mb=256)
            agent.prefill_tokens(1024)

            print("[exp5] Phase 2: Sustained Heat-Up — User FG-GPU + FG-CPU + Unthrottled Background LLM (55s)...")
            agent.start_decoding(duty_cycle=1.0, qos=QOS_UTILITY)
            fg_gpu.start()
            fg_cpu.start()
            time.sleep(0.8)
            trip = poll_loop(55.0, "2_sustained_heat", mon, guard, samples, agent=agent, fg=fg_gpu, fg_key="frame_ms")

        # Even if thermal failsafe tripped early, IMMEDIATELY execute Mitigation A to measure cooling!
        print(f"[exp5] Phase 3: Immediate Mitigation — Pause Background LLM + clear_cache while User FG keeps running (25s)... (prev trip={trip})")
        mit_t = time.perf_counter()
        pause_ms = agent.set_duty_cycle(0.0) * 1e3
        clear_ms = agent.clear_cache(new_limit_mb=64) * 1e3
        meta["mitigation_pause_ms"] = round(pause_ms, 2)
        meta["mitigation_clear_ms"] = round(clear_ms, 2)
        meta["mitigation_trigger_trip"] = trip
        trip = None
        poll_loop(25.0, "3_mitigated_user_active", mon, guard, samples, agent=agent, fg=fg_gpu, fg_key="frame_ms")

        print("[exp5] Phase 4: User finishes too -> full cooldown (22s)...")
        fg_gpu.stop()
        fg_cpu.stop()
        agent.unload()
        poll_loop(22.0, "4_full_cooldown", mon, guard, samples, agent=agent)
    finally:
        fg_gpu.stop()
        fg_cpu.stop()
        agent.unload()
        # Split FG-GPU frame times before vs after mitigation
        heat_frames = [s.fg_metric for s in samples if s.phase == "2_sustained_heat" and s.fg_metric > 0]
        mit_frames = [s.fg_metric for s in samples if s.phase == "3_mitigated_user_active" and s.fg_metric > 0]
        meta["fg_gpu_frame_ms_during_heat"] = round(statistics.fmean(heat_frames), 2) if heat_frames else 0.0
        meta["fg_gpu_frame_ms_after_mitigation"] = round(statistics.fmean(mit_frames), 2) if mit_frames else 0.0
        meta["thermal_after"] = thermal_warning_text()
        meta["phases"] = {p: summarize_phase(samples, p) for p in dict.fromkeys(s.phase for s in samples)}
        write_csv(samples, out / "samples.csv")
        (out / "summary.json").write_text(json.dumps(meta, indent=2) + "\n")
        mon.close()
        print("[exp5] Done. Summary:", json.dumps(meta["phases"], indent=2))


# ==============================================================================
# EXP 6: Closed-Loop Adaptive Failsafe Controller vs Static Unthrottled Agent
# ==============================================================================
def _run_exp6_mode(mode: str) -> dict:
    assert mode in ("static", "adaptive")
    out = RESULTS_ROOT / f"exp6_closed_loop_{mode}"
    out.mkdir(parents=True, exist_ok=True)
    mon = SystemMonitor()
    guard = SafetyGuard(SafetyLimits(max_die_temp_c=92.0, max_agent_footprint_mb=6500.0))
    samples: list[TelemetrySample] = []
    agent = BackgroundAgent(budget=8192, cache_limit_mb=256)

    print(f"[exp6:{mode}] Loading Qwen3.5-4B-MLX-4bit & establishing solo tok/s baseline...")
    agent.load(cache_limit_mb=256)
    agent.prefill_tokens(2048)
    agent.start_decoding(duty_cycle=1.0, qos=QOS_UTILITY)

    # 3s warmup to measure solo decode baseline (both tok/s and active per-token ms)
    time.sleep(2.5)
    solo_tok_samples = []
    solo_ms_samples = []
    for _ in range(8):
        solo_tok_samples.append(agent.tok_s())
        solo_ms_samples.append(agent.recent_token_ms())
        time.sleep(0.2)
    solo_tok_s = max(20.0, statistics.median(solo_tok_samples))
    solo_tok_ms = max(8.0, statistics.median([x for x in solo_ms_samples if x > 0] or [15.0]))
    print(f"[exp6:{mode}] Measured solo baseline: {solo_tok_s:.1f} tok/s ({solo_tok_ms:.2f} ms/tok)")

    # Record post-load memory baseline for relative memory-pressure detection
    s_base = mon.sample("0_base")
    mem0_gib = s_base.mem_used_gib
    mon.reset_clock()
    t0 = time.perf_counter()

    # Scripted 52s user scenario:
    #   0-10s : User idle
    #  10-24s : User runs heavy FG-GPU (Metal rendering / ML)
    #  24-36s : User runs FG-CPU-UI + FG-MemBurst (1024 MB app launch)
    #  36-52s : User idle again (controller recovery!)
    fg_gpu = ForegroundProc("fg_gpu", 16.0)
    fg_cpu = ForegroundProc("fg_cpu_ui", 14.0, extra_args=["--workers", "6"])
    fg_mem = ForegroundProc("fg_mem_burst", 14.0, extra_args=["--target-mb", "1024"])

    gpu_started = gpu_stopped = False
    cpu_started = cpu_stopped = False
    actions_log: list[dict] = []

    # Controller state (only active when mode == "adaptive")
    ctrl_state = "full"  # full | paced | paused | unloaded
    quiet_streak = 0
    contention_streak = 0
    mem_trip_done = False

    trip = None
    try:
        while True:
            elapsed = time.perf_counter() - t0
            if elapsed >= 52.0:
                break

            # Drive scripted user scenario
            if elapsed < 10.0:
                phase = "1_user_idle"
            elif elapsed < 24.0:
                phase = "2_user_gpu_app"
                if not gpu_started:
                    fg_gpu.start()
                    gpu_started = True
            elif elapsed < 36.0:
                phase = "3_user_cpu_mem_app"
                if not gpu_stopped:
                    fg_gpu.stop()
                    gpu_stopped = True
                if not cpu_started:
                    fg_cpu.start()
                    fg_mem.start()
                    cpu_started = True
            else:
                phase = "4_user_idle_recover"
                if not cpu_stopped:
                    fg_cpu.stop()
                    fg_mem.stop()
                    cpu_stopped = True

            active_mb, cache_mb = agent.mlx_mem_mb()
            toks = agent.tok_s()
            if phase == "2_user_gpu_app":
                fg_val = fg_gpu.latest_metric("frame_ms")
            elif phase == "3_user_cpu_mem_app":
                fg_val = fg_cpu.latest_metric("ui_frame_ms")
            else:
                fg_val = 0.0

            s = mon.sample(
                phase,
                mlx_active_mb=active_mb,
                mlx_cache_mb=cache_mb,
                agent_tok_s=toks,
                fg_metric=fg_val,
                note=ctrl_state,
            )
            samples.append(s)

            # Hard safety failsafe applies in BOTH modes so we never fry/freeze the Mac
            trip = guard.check(s)
            if trip:
                s.note = f"{ctrl_state} | {trip}"
                print(f"[exp6:{mode}] HARD FAILSAFE TRIPPED at t={elapsed:.1f}s: {trip}")
                agent.set_duty_cycle(0.0)
                agent.clear_cache(new_limit_mb=64)
                break

            # Adaptive closed-loop controller logic (self-interference-free!)
            if mode == "adaptive":
                comp = s.compress_mbps or 0.0
                swapo = s.swapout_mbps or 0.0
                gpu_u = s.gpu_active_pct or 0.0
                pcpu_u = s.pcpu_active_pct or 0.0
                dtemp = s.die_temp_max_c or 0.0
                fan_rpm = s.fan0_rpm or 0.0
                tok_ms = agent.recent_token_ms()

                # 1. External GPU/bandwidth contention (DVFS-aware!):
                #    - While running/paced: GPU is actually saturated (>=75%) AND active token latency >1.40x solo
                #      (prevents DVFS clock-down during pacing from false-triggering when GPU is only ~30%)
                #    - While paused (agent submits 0 GPU work): external GPU active >= 40%
                gpu_contended = (
                    (ctrl_state in ("full", "paced") and gpu_u >= 75.0 and tok_ms > 1.40 * solo_tok_ms)
                    or (ctrl_state == "paused" and gpu_u >= 40.0)
                )
                # 2. Foreground CPU load (P-cores active >= 35%)
                cpu_contended = pcpu_u >= 35.0
                # 3. Memory pressure / compression burst (ignore first 2s load transient)
                mem_stress = (elapsed >= 2.0) and (
                    (comp >= 120.0)
                    or (swapo >= 15.0)
                    or (s.mem_used_gib - mem0_gib >= 0.70)
                    or (s.pressure >= 4)
                )
                # 4. Thermal stress (die temp >= 72C or fans roaring >= 2400 RPM)
                therm_stress = (dtemp >= 72.0) or (fan_rpm >= 2400.0)

                if mem_stress and not mem_trip_done:
                    lat_p = agent.set_duty_cycle(0.0) * 1e3
                    lat_c = agent.clear_cache(new_limit_mb=64) * 1e3
                    lat_k, oc, nc = agent.shrink_kv(512)
                    ctrl_state = "paused"
                    mem_trip_done = True
                    quiet_streak = 0
                    actions_log.append({
                        "t": round(elapsed, 2),
                        "action": "pause+clear_cache+shrink_kv512",
                        "reason": f"mem_stress(comp={comp:.0f}, dMem=+{s.mem_used_gib - mem0_gib:.2f}GiB)",
                        "latency_ms": round(lat_p + lat_c + lat_k * 1e3, 2),
                        "kv": f"{oc}->{nc}",
                    })
                elif gpu_contended or therm_stress:
                    contention_streak += 1
                    quiet_streak = 0
                    if ctrl_state != "paused" and contention_streak >= 1:
                        lat_p = agent.set_duty_cycle(0.0) * 1e3
                        ctrl_state = "paused"
                        actions_log.append({
                            "t": round(elapsed, 2),
                            "action": "pause_immediate",
                            "reason": f"gpu={gpu_u:.0f}% tok_ms={tok_ms:.1f}/{solo_tok_ms:.1f} temp={dtemp:.1f}C",
                            "latency_ms": round(lat_p, 2),
                        })
                elif cpu_contended:
                    quiet_streak = 0
                    if ctrl_state == "full":
                        agent.set_qos(QOS_BACKGROUND)
                        lat_p = agent.set_duty_cycle(0.15) * 1e3
                        ctrl_state = "paced"
                        actions_log.append({
                            "t": round(elapsed, 2),
                            "action": "qos_bg+pace_15pct",
                            "reason": f"pcpu={pcpu_u:.0f}%",
                            "latency_ms": round(lat_p, 2),
                        })
                else:
                    contention_streak = 0
                    if ctrl_state != "full":
                        quiet_streak += 1
                        # Hysteresis: 8 quiet samples (~2.0s) before ramping back up
                        if quiet_streak >= 8:
                            if ctrl_state == "paused":
                                agent.set_qos(QOS_UTILITY)
                                agent.set_duty_cycle(0.35)
                                ctrl_state = "paced"
                                quiet_streak = 0
                                actions_log.append({"t": round(elapsed, 2), "action": "ramp_to_35pct", "reason": "quiet_hysteresis"})
                            elif ctrl_state == "paced":
                                agent.set_duty_cycle(1.0)
                                ctrl_state = "full"
                                quiet_streak = 0
                                actions_log.append({"t": round(elapsed, 2), "action": "ramp_to_100pct", "reason": "quiet_hysteresis"})

            time.sleep(0.25)
    finally:
        fg_gpu.stop()
        fg_cpu.stop()
        fg_mem.stop()
        total_tokens = agent.total_tokens
        agent.unload()
        mon.close()

    gpu_frames = fg_gpu.all_values("frame_ms")
    ui_frames = fg_cpu.all_values("ui_frame_ms")
    # Integrate total system energy (Joules) over the 52s run
    energy_j = 0.0
    for i in range(1, len(samples)):
        dt = samples[i].t - samples[i - 1].t
        pw = samples[i].system_power_w
        if pw is not None and 0 < dt < 2.0:
            energy_j += pw * dt

    summary = {
        "mode": mode,
        "solo_tok_s": round(solo_tok_s, 1),
        "total_tokens": total_tokens,
        "total_energy_j": round(energy_j, 1),
        "peak_die_temp_c": round(max((s.die_temp_max_c or 0.0) for s in samples), 2),
        "mean_system_power_w": round(statistics.fmean([s.system_power_w for s in samples if s.system_power_w is not None]), 2),
        "peak_compress_mbps": round(max((s.compress_mbps or 0.0) for s in samples), 1),
        "peak_mem_used_gib": round(max(s.mem_used_gib for s in samples), 3),
        "fg_gpu_frame_ms_mean": round(statistics.fmean(gpu_frames), 2) if gpu_frames else 0.0,
        "fg_gpu_frame_ms_p95": round(pct(gpu_frames, 0.95), 2),
        "fg_ui_frame_ms_mean": round(statistics.fmean(ui_frames), 2) if ui_frames else 0.0,
        "fg_ui_frame_ms_p95": round(pct(ui_frames, 0.95), 2),
        "fg_ui_frame_ms_p99": round(pct(ui_frames, 0.99), 2),
        "actions_log": actions_log,
        "trip": trip,
        "phases": {p: summarize_phase(samples, p) for p in dict.fromkeys(s.phase for s in samples)},
    }
    write_csv(samples, out / "samples.csv")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[exp6:{mode}] Done:", json.dumps({k: v for k, v in summary.items() if k != "phases"}, indent=2))
    return summary


def run_exp6(which: str = "both") -> None:
    if which in ("static", "both"):
        _run_exp6_mode("static")
    if which == "both":
        print("[exp6] Cooling down 12s before adaptive run...")
        time.sleep(12.0)
    if which in ("adaptive", "both"):
        _run_exp6_mode("adaptive")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--exp", type=int, required=True, choices=[1, 2, 3, 4, 5, 6])
    p.add_argument("--mode", choices=["static", "adaptive", "both"], default="both")
    args = p.parse_args()

    if args.exp == 1:
        run_exp1()
    elif args.exp == 2:
        run_exp2()
    elif args.exp == 3:
        run_exp3()
    elif args.exp == 4:
        run_exp4()
    elif args.exp == 5:
        run_exp5()
    elif args.exp == 6:
        run_exp6(args.mode)


if __name__ == "__main__":
    main()
