#!/usr/bin/env python3
"""
Benchmark MacMetalLLM SubAgentRouter across B = 1..8 concurrent sub-agents.

Tests:
  1. Pure weight-reuse scaling (short context 128, B = 1, 2, 3, 4, 6, 8)
  2. Realistic TinyJarvis heterogeneous pool:
       Slot 0 = Main Agent @ 8192 KV (wrapped ring)
       Slots 1..(B-1) = Ephemeral Sub-Agents @ 2048 KV (wrapped ring)
       for B = 1 (routes to B=1 single-agent fast path), 2, 4, 8
  3. Adaptive preemption (--yield-layers 4, 8) at B = 4 heterogeneous pool

Runs strictly sequentially (1 mmap process at a time, ~250-650 MiB dirty RAM)
and records Apple Silicon GPU power/activity via SensorMonitor.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

BIN = ROOT / "core/runtime/native_metal/.build/release/MacMetalLLM"
WEIGHTS = Path.home() / ".cache/tinyjarvis/qwen35_4b_q4.mmetal"
OUT_JSON = ROOT / "experiments/metal_kernels/results/phase3_subagents_batch.json"


def sample_gpu() -> dict:
    try:
        from core.monitor.sensors import SensorMonitor
        mon = SensorMonitor()
        s = mon.sample()
        def _num(name, nd=2):
            v = getattr(s, name, None)
            return round(float(v), nd) if v is not None else None
        return {
            "gpu_power_w": _num("gpu_power_w", 2),
            "gpu_active_pct": _num("gpu_active_pct", 1),
            "cpu_pct": _num("cpu_pct", 1),
            "mem_free_gb": _num("mem_available_gb", 2),
            "thermal_state": str(getattr(s, "thermal_state", "unknown")),
        }
    except Exception as e:
        return {"error": str(e)}


def run_bench(budgets: list[int], active: int, ring_lens: list[int],
              kv: str = "q8", gdn: str = "fp16", yield_layers: int = 0,
              steps: int = 50, warmup: int = 8, load_mode: str = "mmap") -> dict:
    cmd = [
        str(BIN), "bench-batch",
        "--weights", str(WEIGHTS),
        "--load-mode", load_mode,
        "--kv-mode", kv,
        "--gdn", gdn,
        "--budgets", ",".join(map(str, budgets)),
        "--active", str(active),
        "--ring-lens", ",".join(map(str, ring_lens)),
        "--steps", str(steps),
        "--warmup", str(warmup),
    ]
    if yield_layers > 0:
        cmd += ["--yield-layers", str(yield_layers)]
    pre = sample_gpu()
    out = subprocess.check_output(cmd, text=True)
    res = json.loads(out)
    res["pre_sensor"] = pre
    return res


def main() -> None:
    assert BIN.exists(), f"Missing {BIN}"
    assert WEIGHTS.exists(), f"Missing {WEIGHTS}"

    results = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "initial_sensor": sample_gpu(),
        "short_context_sweep": [],
        "heterogeneous_tinyjarvis_pool": [],
        "adaptive_yield_b4": [],
    }
    print(f"Initial host telemetry: {results['initial_sensor']}\n")

    # 1. Pure weight-reuse scaling (short context 128)
    print("=== Sweep 1: Weight-Reuse Scaling (short ctx=128, q8/fp16, mmap) ===")
    b1_short_tps = None
    for b in [1, 2, 3, 4, 5, 6, 8]:
        r = run_bench(budgets=[256] * b, active=b, ring_lens=[128] * b, steps=50, warmup=8)
        if b == 1:
            b1_short_tps = r["median_aggregate_tok_per_sec"]
        r["speedup_vs_b1"] = round(r["median_aggregate_tok_per_sec"] / b1_short_tps, 2)
        results["short_context_sweep"].append(r)
        print(
            f"  B={b} [{r['route']:18s}] | step={r['median_ms_per_step']:6.2f} ms (GPU {r['median_gpu_ms_per_step']:5.2f} ms) "
            f"| per-agent={r['per_agent_tok_per_sec']:5.1f} tok/s | AGG={r['median_aggregate_tok_per_sec']:6.1f} tok/s "
            f"({r['speedup_vs_b1']:4.2f}x) | dirty={r['phys_end_mb']:5.1f} MiB | churn={r['phys_delta_decode_mb']:+.2f} MiB"
        )

    # 2. Realistic TinyJarvis Heterogeneous Pool: Main @ 8192 + (B-1) Sub-Agents @ 2048
    print("\n=== Sweep 2: Realistic TinyJarvis Pool (Main@8192 + (B-1) Sub-Agents@2048, q8/fp16, mmap) ===")
    # Allocate a fixed 4-slot pool [8192, 2048, 2048, 2048] for B=1,2,4 (showing zero-copy B=1 <-> B=4!)
    # and an 8-slot pool [8192, 2048*7] for B=8!
    b1_het_tps = None
    configs = [
        ("Main only (4-slot pool, 1 active -> B=1 route)", [8192, 2048, 2048, 2048], 1, [8192]),
        ("Main@8K + 1 Sub@2K (4-slot pool)",               [8192, 2048, 2048, 2048], 2, [8192, 2048]),
        ("Main@8K + 3 Sub@2K (4-slot pool)",               [8192, 2048, 2048, 2048], 4, [8192, 2048, 2048, 2048]),
        ("Main@8K + 7 Sub@2K (8-slot pool)",               [8192] + [2048] * 7,      8, [8192] + [2048] * 7),
    ]
    for label, budgets, active, rlens in configs:
        r = run_bench(budgets=budgets, active=active, ring_lens=rlens, steps=50, warmup=8)
        r["label"] = label
        if active == 1:
            b1_het_tps = r["median_aggregate_tok_per_sec"]
        r["speedup_vs_b1"] = round(r["median_aggregate_tok_per_sec"] / b1_het_tps, 2)
        results["heterogeneous_tinyjarvis_pool"].append(r)
        print(
            f"  B={active} [{r['route']:18s}] | step={r['median_ms_per_step']:6.2f} ms (GPU {r['median_gpu_ms_per_step']:5.2f} ms) "
            f"| per-agent={r['per_agent_tok_per_sec']:5.1f} tok/s | AGG={r['median_aggregate_tok_per_sec']:6.1f} tok/s "
            f"({r['speedup_vs_b1']:4.2f}x) | dirty={r['phys_end_mb']:5.1f} MiB (KV={r['static_kv_mb']:.0f} + GDN={r['static_gdn_mb']:.0f})"
        )

    # 3. Adaptive Preemption at B=4 Heterogeneous Pool
    print("\n=== Sweep 3: Adaptive Yield Preemption at B=4 (Main@8192 + 3 Sub@2048) ===")
    for yl in [0, 8, 4]:
        r = run_bench(budgets=[8192, 2048, 2048, 2048], active=4, ring_lens=[8192, 2048, 2048, 2048],
                      yield_layers=yl, steps=40, warmup=6)
        chunks = 32 // yl if yl > 0 else 1
        r["est_preempt_ms"] = round(r["median_gpu_ms_per_step"] / chunks, 2)
        results["adaptive_yield_b4"].append(r)
        print(
            f"  yield_layers={yl:2d} ({chunks:2d} CBs) | step={r['median_ms_per_step']:6.2f} ms "
            f"| AGG={r['median_aggregate_tok_per_sec']:6.1f} tok/s | max GPU slice~{r['est_preempt_ms']:4.2f} ms"
        )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2))
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
