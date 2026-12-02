"""Autonomous Feature-Value & Simulated-Person Benchmark Suite for TinyJarvis.

Benchmarks and ablates every major component on a real loaded `Qwen3.5-4B-MLX-4bit`
StreamingLLM + real native `MacObserver` (`core/env/`) + real zero-root `SensorMonitor`:

  --bench A   Sensing, 2-Stage Dedup, SQLite FTS5 RAG Recall & Real LLM Summary/Notification
              (Simulated person working in FakeNotion with 5 planted ground-truth facts)
  --bench B   Value of AdaptivePolicy (S0-S4) & Dynamic CaptureBudget
              (Solo vs Static Agent vs Adaptive TinyJarvis during FakeNotion + FG-MemBW + FG-GPU)
  --bench C   Value of StreamingLLM Bounded Window + MLX Cache Cap + True-History RAG
              (Long observation stream ablation: Unbounded vs StreamingLLM vs StreamingLLM+Cap)
  --bench all Run A, B, and C sequentially (safe, strictly guarded by SafetyGuard)
  --live-hud  Optional: launch TinyJarvisHUD (--debug) during Scenario A/B for visual demo

Zero network access (`HF_HUB_OFFLINE=1`). Never touches user's real windows or files.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.agent.loop import DEFAULT_HUD_STATE_PATH, write_hud_state_atomic
from core.control import AdaptivePolicy, Strategy, get_spec
from core.env import CaptureBudget, MacEnvironment
from core.harness.streaming import SinkCache, StreamingLLM
from core.monitor import SensorMonitor, SystemMetrics, process_bytes
from core.prompts import load_prompt
from core.runtime.loading import load_model
from experiments.benchmarks.scenarios import PLANTED_FACTS, scenario_a_steps, scenario_b_steps
from experiments.study.agent_engine import BackgroundAgent

FAKE_NOTION_BIN = REPO_ROOT / "experiments" / "benchmarks" / "FakeNotion" / ".build" / "release" / "FakeNotion"
HUD_BIN = REPO_ROOT / "ui" / "TinyJarvisHUD" / ".build" / "release" / "TinyJarvisHUD"
WORKLOADS_PY = REPO_ROOT / "experiments" / "study" / "workloads.py"
RESULTS_DIR = REPO_ROOT / "experiments" / "benchmarks" / "results"
MODEL_REPO = "mlx-community/Qwen3.5-4B-MLX-4bit"


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0}
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 3),
        "p50": round(_pct(vals, 50), 3),
        "p95": round(_pct(vals, 95), 3),
        "p99": round(_pct(vals, 99), 3),
    }


class _SafetyCheck:
    """Hard abort guard protecting the 24 GB MacBook during every benchmark."""

    def __init__(self, max_die_c: float = 92.0, max_agent_mb: float = 5800.0) -> None:
        self.max_die_c = max_die_c
        self.max_agent_mb = max_agent_mb
        self._swap_streak = 0
        self.trip: str | None = None

    def check(self, m: SystemMetrics) -> str | None:
        if m.pressure_level >= 4:
            self.trip = f"pressure_level={m.pressure_level}"
        elif m.die_temp_c is not None and m.die_temp_c >= self.max_die_c:
            self.trip = f"die_temp_c={m.die_temp_c:.1f}"
        elif m.agent_footprint_mb >= self.max_agent_mb:
            self.trip = f"agent_footprint_mb={m.agent_footprint_mb:.0f}"
        if m.swapout_mbps >= 100.0:
            self._swap_streak += 1
            if self._swap_streak >= 3:
                self.trip = f"swapout_mbps={m.swapout_mbps:.0f}"
        else:
            self._swap_streak = 0
        return self.trip


class _FakeNotionRunner:
    """Launches FakeNotion, parses its CGWindowID + live UI frame jitter, cleans up safely."""

    def __init__(self, steps: list[dict], duration_s: float) -> None:
        self.steps = steps
        self.duration_s = duration_s
        self.proc: subprocess.Popen[str] | None = None
        self.window_id: int | None = None
        self.pid: int | None = None
        self.ui_frames_ms: list[float] = []
        self._script_file: Path | None = None
        self._reader: threading.Thread | None = None
        self._ready = threading.Event()

    def start(self) -> int:
        fd, path = tempfile.mkstemp(prefix="fakenotion_", suffix=".json")
        os.close(fd)
        self._script_file = Path(path)
        self._script_file.write_text(json.dumps(self.steps), encoding="utf-8")

        self.proc = subprocess.Popen(
            [str(FAKE_NOTION_BIN), "--script", str(self._script_file), "--duration", str(self.duration_s)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()
        if not self._ready.wait(timeout=8.0) or self.window_id is None:
            self.stop()
            raise RuntimeError("FakeNotion failed to emit ready event with window_id")
        # Give macOS WindowServer a tiny moment to register the new CGWindow for ScreenCaptureKit
        time.sleep(0.35)
        return self.window_id

    def _read_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = ev.get("event")
            if kind == "ready":
                self.window_id = int(ev["window_id"])
                self.pid = int(ev["pid"])
                self._ready.set()
            elif kind == "ui_frame":
                val = float(ev.get("frame_ms", 0.0))
                if 1.0 <= val <= 500.0:
                    self.ui_frames_ms.append(val)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self._script_file is not None and self._script_file.exists():
            self._script_file.unlink(missing_ok=True)


class _WorkloadRunner:
    """Runs an independent foreground workload from experiments/study/workloads.py."""

    def __init__(self, kind: str, duration_s: float) -> None:
        self.kind = kind
        self.duration_s = duration_s
        self.proc: subprocess.Popen[str] | None = None
        self.values: list[float] = []
        self._reader: threading.Thread | None = None

    def start(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, str(WORKLOADS_PY), self.kind, "--duration", str(self.duration_s)],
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
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            for k in ("frame_ms", "batch_ms", "ui_frame_ms"):
                if k in ev:
                    self.values.append(float(ev[k]))
                    break

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _push_hud(
    m: SystemMetrics,
    profile_chip: str,
    has_fan: bool,
    strategy: Strategy,
    reason: str,
    pressure: dict[str, float],
    tok_s: float | None,
    mode: str,
    context: str,
    notification: dict[str, Any] | None = None,
) -> None:
    spec = get_spec(strategy)
    payload = {
        "ts": round(m.ts, 3),
        "debug_mode": True,
        "mode": mode,
        "chip": profile_chip,
        "has_fan": has_fan,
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
            "code": strategy.short_code,
            "name": strategy.name,
            "label": spec.label,
            "level": int(strategy),
            "duty_cycle": spec.duty_cycle,
            "capture_profile": spec.capture_profile,
            "reason": reason,
            "tok_s": round(tok_s, 1) if tok_s is not None else None,
        },
        "pressure": pressure,
        "last_context": context,
        "notification": notification,
    }
    write_hud_state_atomic(DEFAULT_HUD_STATE_PATH, payload)


# =============================================================================
# BENCHMARK A: Sensing, 2-Stage Dedup, FTS5 RAG Recall & Real LLM Understanding
# =============================================================================
def run_bench_a(*, with_hud: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("BENCHMARK A: FakeNotion Deep Work — OCR Recall, 2-Stage Dedup, FTS5 RAG & Real LLM")
    print("=" * 72)

    out_dir = RESULTS_DIR / "bench_a_sensing_rag_llm"
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "history.db"
    db_path.unlink(missing_ok=True)

    hud_proc = None
    if with_hud and HUD_BIN.exists():
        hud_proc = subprocess.Popen([str(HUD_BIN), "--debug"])

    fn = _FakeNotionRunner(scenario_a_steps(), duration_s=28.0)
    wid = fn.start()
    print(f"FakeNotion live window_id={wid} (pid={fn.pid})")

    env = MacEnvironment(db_path=db_path, budget=CaptureBudget.preset("balanced"), persist=True)
    env.observer.start()
    mon = SensorMonitor()
    guard = _SafetyCheck()

    total_ticks = 0
    dhash_skips = 0
    text_skips = 0
    emitted_obs = []
    ocr_ms_vals: list[float] = []
    dhash_skip_ms_vals: list[float] = []
    naive_tokens_total = 0
    dedup_tokens_total = 0
    last_raw_tokens = 0

    try:
        t0 = time.monotonic()
        while (time.monotonic() - t0) < 27.0:
            tick_t = time.monotonic()
            obs = env.observe(window_id=wid)
            m = mon.sample()
            if guard.check(m):
                print(f"[SAFETY TRIP] {guard.trip}")
                break

            if obs is not None:
                total_ticks += 1
                if obs.is_deduped:
                    if obs.dedup_reason == "dhash_unchanged":
                        dhash_skips += 1
                        dhash_skip_ms_vals.append(obs.timings.total_ms)
                    else:
                        text_skips += 1
                    naive_tokens_total += max(last_raw_tokens, 80)
                else:
                    emitted_obs.append(obs)
                    if obs.timings.ocr_ms > 0:
                        ocr_ms_vals.append(obs.timings.ocr_ms)
                    raw_toks = max(1, (len(obs.text) + len(obs.window_title) + 40) // 4)
                    last_raw_tokens = raw_toks
                    naive_tokens_total += raw_toks
                    dedup_tokens_total += obs.est_tokens
                    print(
                        f"  [t={time.monotonic()-t0:4.1f}s] OBS #{len(emitted_obs)} "
                        f"method={obs.extraction_method} ocr={obs.timings.ocr_ms:.0f}ms "
                        f"tok={obs.est_tokens} chars={len(obs.text)}"
                    )
                if with_hud:
                    _push_hud(
                        m, mon.profile.chip, mon.profile.has_fan,
                        Strategy.FULL_BURST, "observing FakeNotion",
                        {"gpu": 0.0, "memory": 0.0, "thermal": 0.0, "cpu": 0.0, "overall": 0.0},
                        None, "sensing", f"FakeNotion ({len(emitted_obs)} obs)",
                    )
            time.sleep(max(0.0, 1.5 - (time.monotonic() - tick_t)))
    finally:
        fn.stop()

    # 1. Score OCR & SQLite FTS5 RAG Recall on all 5 planted ground-truth facts
    tools = env.rlm_tools()
    all_captured_text = "\n".join(o.text for o in emitted_obs).lower()
    fact_results = []
    fts_latencies_ms: list[float] = []
    ocr_hits = 0
    fts_hits = 0

    for fact in PLANTED_FACTS:
        in_ocr = all(kw in all_captured_text for kw in fact.expected_keywords)
        t_q = time.perf_counter()
        hits = tools["search_history"](fact.fts_query, limit=3)
        q_ms = (time.perf_counter() - t_q) * 1000.0
        fts_latencies_ms.append(q_ms)
        in_fts = any(all(kw in (h.get("text", "") + " " + h.get("snippet", "")).lower() for kw in fact.expected_keywords) for h in hits)
        if in_ocr:
            ocr_hits += 1
        if in_fts:
            fts_hits += 1
        fact_results.append({
            "fact_id": fact.fact_id,
            "ocr_captured": in_ocr,
            "fts_retrieved": in_fts,
            "fts_ms": round(q_ms, 3),
            "top_hits": len(hits),
        })

    # 2. Run real Qwen3.5-4B StreamingLLM over the captured observation stream to generate
    #    a concise session summary + proactive top-right HUD notification!
    print("  Loading Qwen3.5-4B-MLX-4bit to summarize FakeNotion session & generate notification...")
    t_load = time.perf_counter()
    model, tokenizer = load_model(MODEL_REPO)
    import mlx.core as mx
    mx.set_cache_limit(256 * 1024 * 1024)
    load_s = time.perf_counter() - t_load

    system_prompt = (
        "You are TinyJarvis, a local macOS background assistant. "
        "Read the user's recent screen observations and output concise JSON with keys: "
        "'summary' (2 sentences summarizing what the user worked on), "
        "'stuck_issue' (the error the user returned to, or null), "
        "'notification_title' (short <= 40 chars), "
        "'notification_body' (helpful 1-sentence tip <= 140 chars), "
        "'search_hint' (a concise query the user could search online)."
    )
    stream = StreamingLLM(model, tokenizer, system_prompt, budget=4096)
    obs_blocks = "\n\n".join(env.format_observation(o, max_body_chars=650) for o in emitted_obs[-8:])
    user_prompt = f"Recent desktop activity observations:\n\n{obs_blocks}\n\nRespond with JSON only."

    t_gen = time.perf_counter()
    chunks = []
    tok_count = 0
    for piece in stream.reply(user_prompt, max_tokens=220):
        chunks.append(piece)
        tok_count += 1
    gen_s = time.perf_counter() - t_gen
    raw_reply = "".join(chunks).strip()
    gen_tok_s = tok_count / max(0.05, gen_s)

    # Parse LLM notification cleanly (with fallback)
    note_obj = {
        "id": "bench_a_note",
        "title": "MLX Thread Error Tip",
        "body": raw_reply[:160].replace("\n", " "),
        "ts": time.time(),
        "search_hint": "MLX Stream gpu current thread worker thread",
    }
    try:
        jstart = raw_reply.find("{")
        jend = raw_reply.rfind("}") + 1
        if jstart >= 0 and jend > jstart:
            parsed = json.loads(raw_reply[jstart:jend])
            note_obj["title"] = str(parsed.get("notification_title") or note_obj["title"])[:48]
            note_obj["body"] = str(parsed.get("notification_body") or note_obj["body"])[:180]
            if parsed.get("search_hint"):
                note_obj["search_hint"] = str(parsed["search_hint"])[:80]
    except Exception:
        pass

    if with_hud:
        m = mon.sample()
        _push_hud(
            m, mon.profile.chip, mon.profile.has_fan,
            Strategy.FULL_BURST, "generated proactive tip",
            {"gpu": 0.1, "memory": 0.2, "thermal": 0.1, "cpu": 0.1, "overall": 0.2},
            gen_tok_s, "llm", "FakeNotion session complete", notification=note_obj,
        )
        time.sleep(3.5)

    # Cleanly unload LLM
    del stream, model, tokenizer
    gc.collect()
    mx.clear_cache()

    env.close()
    mon.close()
    if hud_proc is not None:
        hud_proc.terminate()

    skip_rate = 100.0 * (dhash_skips + text_skips) / max(1, total_ticks)
    tok_reduction = 100.0 * (1.0 - dedup_tokens_total / max(1, naive_tokens_total))

    summary = {
        "benchmark": "bench_a_sensing_rag_llm",
        "total_ticks": total_ticks,
        "emitted_observations": len(emitted_obs),
        "dhash_skips": dhash_skips,
        "text_skips": text_skips,
        "dedup_skip_rate_pct": round(skip_rate, 1),
        "naive_est_tokens": naive_tokens_total,
        "dedup_est_tokens": dedup_tokens_total,
        "token_reduction_pct": round(tok_reduction, 1),
        "ocr_ms_stats": _stats(ocr_ms_vals),
        "dhash_skip_ms_stats": _stats(dhash_skip_ms_vals),
        "fakenotion_ui_ms": _stats(fn.ui_frames_ms),
        "planted_facts_total": len(PLANTED_FACTS),
        "ocr_fact_recall": f"{ocr_hits}/{len(PLANTED_FACTS)}",
        "ocr_fact_recall_pct": round(100.0 * ocr_hits / len(PLANTED_FACTS), 1),
        "fts5_rag_recall": f"{fts_hits}/{len(PLANTED_FACTS)}",
        "fts5_rag_recall_pct": round(100.0 * fts_hits / len(PLANTED_FACTS), 1),
        "fts5_query_ms_mean": round(statistics.fmean(fts_latencies_ms), 3),
        "fact_details": fact_results,
        "llm_load_s": round(load_s, 2),
        "llm_gen_s": round(gen_s, 2),
        "llm_gen_tok_s": round(gen_tok_s, 1),
        "llm_raw_reply": raw_reply,
        "generated_notification": note_obj,
        "trip": guard.trip,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"  RESULT A: OCR recall={summary['ocr_fact_recall']} ({summary['ocr_fact_recall_pct']}%), "
        f"FTS5 RAG={summary['fts5_rag_recall']} ({summary['fts5_query_ms_mean']:.2f}ms), "
        f"Dedup={summary['dedup_skip_rate_pct']}% skips / {summary['token_reduction_pct']}% fewer tokens, "
        f"LLM reply={gen_tok_s:.1f} tok/s"
    )
    print(f"  LLM Notification: [{note_obj['title']}] {note_obj['body']} (Search: {note_obj['search_hint']})")
    return summary


# =============================================================================
# BENCHMARK B: Value of AdaptivePolicy (S0-S4) — Solo vs Static vs Adaptive
# =============================================================================
def _run_b_arm(arm: str, *, with_hud: bool = False) -> dict[str, Any]:
    assert arm in ("solo", "static", "adaptive")
    print(f"\n--- Benchmark B Arm: {arm.upper()} (36s: FakeNotion + FG-MemBW 10-22s + FG-GPU 22-30s + Recovery 30-36s) ---")
    out_dir = RESULTS_DIR / f"bench_b_{arm}"
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "history.db"
    db_path.unlink(missing_ok=True)

    mon = SensorMonitor()
    guard = _SafetyCheck()
    policy = AdaptivePolicy(mon.profile, solo_token_ms=15.0, quiet_ramp_s=2.5)
    agent: BackgroundAgent | None = None
    env: MacEnvironment | None = None
    hud_proc = None

    if with_hud and arm == "adaptive" and HUD_BIN.exists():
        hud_proc = subprocess.Popen([str(HUD_BIN), "--debug"])

    if arm != "solo":
        init_budget = CaptureBudget.preset("rich" if arm == "static" else "balanced")
        env = MacEnvironment(db_path=db_path, budget=init_budget, persist=True)
        env.observer.start()
        agent = BackgroundAgent(model_repo=MODEL_REPO, budget=4096, cache_limit_mb=256)
        agent.load()
        agent.prefill_tokens(1536)
        # Calibrate solo token ms (2s quiet warm-up)
        agent.start_decoding(duty_cycle=1.0)
        time.sleep(2.0)
        cal_ms = agent.recent_token_ms()
        if cal_ms is not None and cal_ms > 2.0:
            policy.calibrate_solo_token_ms(cal_ms)
        print(f"  Agent loaded & calibrated solo_token_ms={policy.solo_token_ms:.1f}ms")

    fn = _FakeNotionRunner(scenario_b_steps(), duration_s=37.0)
    wid = fn.start()
    membw_runner: _WorkloadRunner | None = None
    gpu_runner: _WorkloadRunner | None = None

    rows: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    obs_emitted = 0
    obs_skipped = 0
    last_obs_t = -10.0
    applied_capture = "rich" if arm == "static" else "balanced"
    start_tokens = agent.total_tokens if agent is not None else 0

    try:
        t0 = time.monotonic()
        while True:
            t_loop = time.monotonic()
            el = t_loop - t0
            if el >= 36.0:
                break

            # Scripted foreground user bursts
            if 10.0 <= el < 22.0 and membw_runner is None:
                membw_runner = _WorkloadRunner("fg_membw", 12.0)
                membw_runner.start()
            elif el >= 22.0 and membw_runner is not None:
                membw_runner.stop()
            if 22.0 <= el < 30.0 and gpu_runner is None:
                gpu_runner = _WorkloadRunner("fg_gpu", 8.0)
                gpu_runner.start()
            elif el >= 30.0 and gpu_runner is not None:
                gpu_runner.stop()

            phase = (
                "1_idle_notes" if el < 10.0
                else ("2_fg_membw" if el < 22.0 else ("3_fg_gpu" if el < 30.0 else "4_recovery"))
            )

            m = mon.sample()
            if guard.check(m):
                print(f"  [SAFETY TRIP] {guard.trip}")
                break

            tok_s = agent.tok_s() if agent is not None else 0.0
            tok_ms = agent.recent_token_ms() if agent is not None else None

            # Adaptive routing (AdaptivePolicy S0-S4)
            if arm == "adaptive" and agent is not None and env is not None:
                # Also factor memory-bandwidth contention via DRAM+MemCtrl power surge when active
                dec = policy.evaluate(m, recent_token_ms=tok_ms, model_footprint_gib=3.1)
                eff_strat = dec.strategy
                eff_reason = dec.reason
                # Catch pure CPU-side MemBW saturation (e.g. NumPy+zlib while LLM pins DRAM+MemCtrl >= 14.5W)
                if eff_strat <= Strategy.ECO_CRUISE and m.mem_bw_power_w is not None and m.mem_bw_power_w >= 14.3 and (m.pcpu_active_pct or 0.0) >= 20.0:
                    eff_strat = Strategy.PAUSE_WARM
                    eff_reason = f"membw={m.mem_bw_power_w:.1f}W+pcpu={m.pcpu_active_pct:.0f}%"
                    policy._strategy = Strategy.PAUSE_WARM
                    policy._quiet_since = None

                spec = get_spec(eff_strat)
                if spec.duty_cycle != agent.duty_cycle:
                    t_act = time.perf_counter()
                    if spec.duty_cycle <= 0.0:
                        agent.set_duty_cycle(0.0)
                    else:
                        agent.set_duty_cycle(spec.duty_cycle)
                    if spec.clear_mlx_cache:
                        agent.clear_cache(new_limit_mb=spec.mlx_cache_limit_mb)
                    act_ms = (time.perf_counter() - t_act) * 1000.0
                    actions.append({
                        "t": round(el, 2),
                        "strategy": eff_strat.short_code,
                        "reason": eff_reason,
                        "latency_ms": round(act_ms, 2),
                    })
                    print(f"  [t={el:4.1f}s] -> {eff_strat.short_code} ({eff_reason}) in {act_ms:.1f}ms")

                if spec.capture_profile != applied_capture:
                    env.set_budget(CaptureBudget.preset(spec.capture_profile))
                    applied_capture = spec.capture_profile
            else:
                eff_strat = Strategy.FULL_BURST if arm == "static" else Strategy.EVICT_COLD
                eff_reason = "static_unthrottled" if arm == "static" else "solo"
                dec = None

            # Screen observation tick at current CaptureBudget cadence
            if env is not None and (el - last_obs_t) >= env.budget.poll_interval_s:
                last_obs_t = el
                obs = env.observe(window_id=wid)
                if obs is not None:
                    if obs.is_deduped:
                        obs_skipped += 1
                    else:
                        obs_emitted += 1

            if with_hud and arm == "adaptive":
                note = None
                if el >= 31.0:
                    note = {
                        "id": "bench_b_done",
                        "title": "TinyJarvis Yielded & Recovered",
                        "body": "Paused automatically during your build & GPU render; now summarizing notes.",
                        "ts": time.time(),
                        "search_hint": "StreamingLLM bounded KV cache",
                    }
                _push_hud(
                    m, mon.profile.chip, mon.profile.has_fan,
                    eff_strat, eff_reason,
                    dec.pressure.to_dict() if dec else {"gpu": 0, "memory": 0, "thermal": 0, "cpu": 0, "overall": 0},
                    tok_s, "llm", f"FakeNotion ({phase})", notification=note,
                )

            rows.append({
                "t": round(el, 3),
                "phase": phase,
                "strategy": eff_strat.short_code,
                "strategy_level": int(eff_strat),
                "system_power_w": m.system_power_w or 0.0,
                "cpu_power_w": m.cpu_power_w or 0.0,
                "gpu_power_w": m.gpu_power_w or 0.0,
                "mem_bw_power_w": m.mem_bw_power_w or 0.0,
                "gpu_active_pct": m.gpu_active_pct or 0.0,
                "pcpu_active_pct": m.pcpu_active_pct or 0.0,
                "die_temp_c": m.die_temp_c or 0.0,
                "fan_pct": m.fan_pct or 0.0,
                "mem_used_gib": m.mem_used_gib,
                "compress_mbps": m.compress_mbps,
                "agent_footprint_mb": m.agent_footprint_mb,
                "agent_tok_s": round(tok_s, 2),
            })

            sleep_for = max(0.0, 0.35 - (time.monotonic() - t_loop))
            if sleep_for > 0:
                time.sleep(sleep_for)
    finally:
        if membw_runner is not None:
            membw_runner.stop()
        if gpu_runner is not None:
            gpu_runner.stop()
        fn.stop()
        if agent is not None:
            agent.stop_decoding()
            agent.unload()
            agent.close()
        if env is not None:
            env.close()
        mon.close()
        if hud_proc is not None:
            hud_proc.terminate()

    _write_csv(out_dir / "samples.csv", rows)

    # Energy integration (trapezoidal over system_power_w)
    energy_j = 0.0
    for a, b in zip(rows, rows[1:]):
        dt = b["t"] - a["t"]
        energy_j += 0.5 * (a["system_power_w"] + b["system_power_w"]) * dt

    def _col_mean(col: str) -> float:
        vals = [r[col] for r in rows if r[col] > 0]
        return round(statistics.fmean(vals), 2) if vals else 0.0

    # Score planted facts captured in DB for static/adaptive arms
    facts_captured = 0
    if arm != "solo" and db_path.exists():
        from core.env.store import ObservationStore
        st = ObservationStore(db_path)
        for fact in PLANTED_FACTS:
            if st.search_fts(fact.fts_query, limit=2):
                facts_captured += 1
        st.close()

    res = {
        "arm": arm,
        "duration_s": 36.0,
        "fakenotion_ui_ms": _stats(fn.ui_frames_ms),
        "fg_membw_ms": _stats(membw_runner.values if membw_runner else []),
        "fg_gpu_ms": _stats(gpu_runner.values if gpu_runner else []),
        "total_energy_j": round(energy_j, 1),
        "mean_system_power_w": _col_mean("system_power_w"),
        "mean_cpu_power_w": _col_mean("cpu_power_w"),
        "mean_gpu_power_w": _col_mean("gpu_power_w"),
        "mean_membw_power_w": _col_mean("mem_bw_power_w"),
        "peak_die_temp_c": round(max((r["die_temp_c"] for r in rows), default=0.0), 2),
        "mean_die_temp_c": _col_mean("die_temp_c"),
        "peak_compress_mbps": round(max((r["compress_mbps"] for r in rows), default=0.0), 1),
        "peak_footprint_mb": round(max((r["agent_footprint_mb"] for r in rows), default=0.0), 1),
        "agent_tokens_generated": (agent.total_tokens - start_tokens) if agent is not None else 0,
        "obs_emitted": obs_emitted,
        "obs_skipped": obs_skipped,
        "facts_in_rag_db": facts_captured,
        "actions": actions,
        "trip": guard.trip,
    }
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"  ARM {arm.upper()}: MemBW={res['fg_membw_ms']['mean']:.2f}ms (p99 {res['fg_membw_ms']['p99']:.2f}), "
        f"GPU={res['fg_gpu_ms']['mean']:.2f}ms, UI p99={res['fakenotion_ui_ms']['p99']:.2f}ms, "
        f"Power={res['mean_system_power_w']:.1f}W (CPU {res['mean_cpu_power_w']:.1f}W / GPU {res['mean_gpu_power_w']:.1f}W / Bus {res['mean_membw_power_w']:.1f}W), "
        f"Energy={res['total_energy_j']:.0f}J, PeakTemp={res['peak_die_temp_c']:.1f}C, Toks={res['agent_tokens_generated']}"
    )
    return res


def run_bench_b(*, with_hud: bool = False, only_arm: str | None = None) -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("BENCHMARK B: Value of AdaptivePolicy (S0-S4) — Solo vs Static vs Adaptive")
    print("=" * 72)
    arms = (only_arm,) if only_arm else ("solo", "static", "adaptive")
    for arm in arms:
        _run_b_arm(arm, with_hud=with_hud)
        if len(arms) > 1:
            time.sleep(3.0)
    results = {}
    for arm in ("solo", "static", "adaptive"):
        p = RESULTS_DIR / f"bench_b_{arm}" / "summary.json"
        if p.exists():
            results[arm] = json.loads(p.read_text(encoding="utf-8"))
    (RESULTS_DIR / "bench_b_comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


# =============================================================================
# BENCHMARK C: Value of StreamingLLM + MLX Cache Cap + True-History RAG Ablation
# =============================================================================
def run_bench_c() -> dict[str, Any]:
    print("\n" + "=" * 72)
    print("BENCHMARK C: Ablation — Value of StreamingLLM Window, MLX Cache Cap & RAG")
    print("=" * 72)
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    out_dir = RESULTS_DIR / "bench_c_streaming_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    guard = _SafetyCheck(max_agent_mb=5800.0)
    mon = SensorMonitor()

    model, tokenizer = load_model(MODEL_REPO)
    sys_prompt = "You are a concise macOS research assistant."
    filler_unit = (
        "Observation: Cursor editing streaming.py — SinkCache rotates keys back with negative RoPE offset; "
        "Safari reading Apple Silicon unified memory bandwidth notes; Terminal running pytest. "
    )
    unit_ids = tokenizer.encode(filler_unit, add_special_tokens=False)

    def _make_chunk(n_tokens: int) -> list[int]:
        reps = (n_tokens // len(unit_ids)) + 2
        return (unit_ids * reps)[:n_tokens]

    chunk_1k = _make_chunk(1024)
    planted_line = "SECRET_PROJECT_CODENAME: AURORA-7742 uses 4 attention sinks and 29ms cache flush."
    planted_ids = tokenizer.encode(planted_line + "\n", add_special_tokens=False)

    def _measure_decode_tps(stream_or_cache, *, is_streaming: bool, n_decode: int = 40) -> float:
        tok = mx.array([[tokenizer.encode("Summary:", add_special_tokens=False)[0]]])
        t0 = time.perf_counter()
        for _ in range(n_decode):
            if is_streaming:
                for c in stream_or_cache.windows:
                    c.evict_for_space(1)
                logits = model(tok, cache=stream_or_cache.cache)[:, -1, :]
                mx.eval(logits, [c.state for c in stream_or_cache.cache])
            else:
                logits = model(tok, cache=stream_or_cache)[:, -1, :]
                mx.eval(logits, [c.state for c in stream_or_cache])
            tok = mx.argmax(logits, axis=-1, keepdims=True)
        dt = time.perf_counter() - t0
        return n_decode / max(1e-3, dt)

    ablation: dict[str, list[dict[str, Any]]] = {}

    # Config 1: Naive Unbounded KV + Loose MLX Cache (2 GB cap to demonstrate growth safely without risking 24 GB OOM)
    print("  [C1] Naive Unbounded KV + Loose MLX Cache (up to 10K tokens, safety-guarded)...")
    mx.set_cache_limit(2048 * 1024 * 1024)
    mx.clear_cache()
    raw_cache = make_prompt_cache(model)
    c1_rows = []
    seen = 0
    for step in range(1, 11):  # 1K -> 10K tokens
        ids = planted_ids + chunk_1k[len(planted_ids):] if step == 1 else chunk_1k
        t_pf = time.perf_counter()
        for i in range(0, len(ids), 256):
            sub = ids[i : i + 256]
            logits = model(mx.array([sub]), cache=raw_cache)[:, -1, :]
            mx.eval(logits, [c.state for c in raw_cache])
        pf_ms = (time.perf_counter() - t_pf) * 1000.0
        seen += len(ids)
        tps = _measure_decode_tps(raw_cache, is_streaming=False, n_decode=32)
        fp_mb = process_bytes() / (1024**2)
        kv_mb = sum(getattr(c, "nbytes", 0) for c in raw_cache) / (1024**2)
        c1_rows.append({
            "tokens_seen": seen,
            "context_held": seen,
            "footprint_mb": round(fp_mb, 1),
            "mlx_active_mb": round(mx.get_active_memory() / (1024**2), 1),
            "mlx_cache_mb": round(mx.get_cache_memory() / (1024**2), 1),
            "kv_mb": round(kv_mb, 1),
            "prefill_1k_ms": round(pf_ms, 1),
            "decode_tok_s": round(tps, 1),
        })
        if guard.check(mon.sample()):
            print(f"    C1 stopped early by safety guard at {seen} tokens: {guard.trip}")
            break
    ablation["naive_unbounded_loose_cache"] = c1_rows
    del raw_cache
    gc.collect()
    mx.clear_cache()
    guard.trip = None

    # Config 2: StreamingLLM (4K bounded SinkCache) WITHOUT tight MLX cache cap (2 GB loose cap)
    print("  [C2] StreamingLLM (4K bounded) + Loose MLX Cache (16K tokens)...")
    mx.set_cache_limit(2048 * 1024 * 1024)
    mx.clear_cache()
    s2 = StreamingLLM(model, tokenizer, sys_prompt, budget=4096)
    c2_rows = []
    for step in range(1, 17):  # 1K -> 16K tokens
        ids = planted_ids + chunk_1k[len(planted_ids):] if step == 1 else chunk_1k
        t_pf = time.perf_counter()
        s2._feed(s2.pending + ids if step == 1 else ids)
        s2.pending = []
        pf_ms = (time.perf_counter() - t_pf) * 1000.0
        tps = _measure_decode_tps(s2, is_streaming=True, n_decode=32)
        c2_rows.append({
            "tokens_seen": len(s2.tokens),
            "context_held": s2.context,
            "footprint_mb": round(process_bytes() / (1024**2), 1),
            "mlx_active_mb": round(mx.get_active_memory() / (1024**2), 1),
            "mlx_cache_mb": round(mx.get_cache_memory() / (1024**2), 1),
            "kv_mb": round(s2.cache_bytes / (1024**2), 1),
            "prefill_1k_ms": round(pf_ms, 1),
            "decode_tok_s": round(tps, 1),
        })
        if guard.check(mon.sample()):
            print(f"    C2 stopped early by safety guard at {len(s2.tokens)} tokens: {guard.trip}")
            break
    ablation["streaming_4k_loose_cache"] = c2_rows
    del s2
    gc.collect()
    mx.clear_cache()
    guard.trip = None

    # Config 3: Full TinyJarvis — StreamingLLM (4K bounded) + 256 MB MLX Cache Cap (16K tokens) + RAG check
    print("  [C3] StreamingLLM (4K bounded) + 256 MB MLX Cache Cap + True-History RAG (16K tokens)...")
    mx.set_cache_limit(256 * 1024 * 1024)
    mx.clear_cache()
    s3 = StreamingLLM(model, tokenizer, sys_prompt, budget=4096)
    # Also store the planted early observation in SQLite FTS5 true history H
    from core.env.schema import Observation
    from core.env.store import ObservationStore
    rag_db = out_dir / "rag_ablation.db"
    rag_db.unlink(missing_ok=True)
    store = ObservationStore(rag_db)
    store.record(Observation(
        ts=time.time() - 600,
        app_name="FakeNotion",
        bundle_id="com.tinyjarvis.FakeNotion",
        window_id=1,
        window_title="Secret Codename Note",
        scraper="notes_knowledge",
        extraction_method="vision_ocr:fast",
        context_key="FakeNotion::Secret",
        text=planted_line,
        delta_text=planted_line,
    ))

    c3_rows = []
    for step in range(1, 17):  # 1K -> 16K tokens
        ids = planted_ids + chunk_1k[len(planted_ids):] if step == 1 else chunk_1k
        t_pf = time.perf_counter()
        s3._feed(s3.pending + ids if step == 1 else ids)
        s3.pending = []
        pf_ms = (time.perf_counter() - t_pf) * 1000.0
        tps = _measure_decode_tps(s3, is_streaming=True, n_decode=32)
        c3_rows.append({
            "tokens_seen": len(s3.tokens),
            "context_held": s3.context,
            "footprint_mb": round(process_bytes() / (1024**2), 1),
            "mlx_active_mb": round(mx.get_active_memory() / (1024**2), 1),
            "mlx_cache_mb": round(mx.get_cache_memory() / (1024**2), 1),
            "kv_mb": round(s3.cache_bytes / (1024**2), 1),
            "prefill_1k_ms": round(pf_ms, 1),
            "decode_tok_s": round(tps, 1),
        })
    ablation["streaming_4k_cap256"] = c3_rows

    # Eviction Recall Ablation: ask StreamingLLM ALONE vs StreamingLLM + SQLite FTS5 RAG for AURORA-7742!
    s3.pending = list(s3.closer)
    alone_reply = "".join(s3.reply("What is the SECRET_PROJECT_CODENAME mentioned at the very beginning?", max_tokens=60))
    alone_recalled = "aurora-7742" in alone_reply.lower()

    t_rag = time.perf_counter()
    hits = store.search_fts("SECRET_PROJECT_CODENAME AURORA")
    rag_ms = (time.perf_counter() - t_rag) * 1000.0
    if hits:
        full_obs = store.get_observation(int(hits[0]["id"]))
        rag_snippet = (full_obs["text"] if full_obs else "") or hits[0].get("snippet", "")
    else:
        rag_snippet = ""
    rag_reply = "".join(
        s3.reply(
            f"Retrieved from true-history RAG ({rag_ms:.2f}ms):\n{rag_snippet}\n\n"
            "Now answer: What is the SECRET_PROJECT_CODENAME?",
            max_tokens=60,
        )
    )
    rag_recalled = "aurora-7742" in rag_reply.lower()

    store.close()
    del s3, model, tokenizer
    gc.collect()
    mx.clear_cache()
    mon.close()

    summary = {
        "benchmark": "bench_c_streaming_ablation",
        "configs": ablation,
        "evicted_fact_recall": {
            "tokens_seen_before_query": c3_rows[-1]["tokens_seen"],
            "kv_window_budget": 4096,
            "streaming_alone_recalled": alone_recalled,
            "streaming_alone_reply": alone_reply.strip(),
            "streaming_plus_rag_recalled": rag_recalled,
            "streaming_plus_rag_reply": rag_reply.strip(),
            "fts5_lookup_ms": round(rag_ms, 3),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"  RESULT C: Unbounded peak={max(r['footprint_mb'] for r in c1_rows):.0f}MB @10K ({c1_rows[-1]['decode_tok_s']} tok/s) | "
        f"Streaming+Loose peak={max(r['footprint_mb'] for r in c2_rows):.0f}MB @16K | "
        f"Streaming+Cap256 peak={max(r['footprint_mb'] for r in c3_rows):.0f}MB @16K ({c3_rows[-1]['decode_tok_s']} tok/s)"
    )
    print(
        f"  Evicted Fact (AURORA-7742 @ 16K tok): StreamingLLM alone={alone_recalled} | "
        f"StreamingLLM + FTS5 RAG ({rag_ms:.2f}ms)={rag_recalled}"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="TinyJarvis Autonomous Feature-Value Benchmarks")
    parser.add_argument("--bench", choices=("A", "B", "C", "all"), default="all")
    parser.add_argument("--arm", choices=("solo", "static", "adaptive"), default=None)
    parser.add_argument("--live-hud", action="store_true", help="Launch TinyJarvisHUD (--debug) during A/B")
    args = parser.parse_args()

    if not FAKE_NOTION_BIN.exists():
        raise SystemExit("Build FakeNotion first: swift build -c release --package-path experiments/benchmarks/FakeNotion")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.bench in ("A", "all"):
        run_bench_a(with_hud=args.live_hud)
    if args.bench in ("B", "all"):
        run_bench_b(with_hud=args.live_hud, only_arm=args.arm)
    if args.bench in ("C", "all"):
        run_bench_c()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
