"""Time the MLX actions on a few tens of megabytes. No model weights.

The machine is already near the end of its swap file, so this does not load
Qwen. It measures clear_cache, a cache limit of zero, whether the memory
limit actually refuses an allocation, and how long SinkCache eviction takes
on a 16 MB window.

    uv run python experiments/pressure/mlx_knobs.py
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bottlenecks"))

from watch import Sampler, thermal_text

CAP_FOOTPRINT = 400 * 1024 * 1024
CAP_COMPRESS = 200 * 1024 * 1024
CAP_SWAP = 64 * 1024 * 1024
LIMIT = 128 * 1024 * 1024
BLOCK = 16 * 1024 * 1024


def main() -> int:
    out = Path(__file__).resolve().parent / "results" / time.strftime("%Y%m%d-%H%M%S-mlx")
    out.mkdir(parents=True)
    sampler = Sampler()
    sampler.read("pre", 0, 0)
    base = sampler.read("pre", 0, 0)
    swap0 = base.swap_used
    rows: list[dict] = []
    stopped = ""

    def snap(phase: str) -> dict:
        item = sampler.read(phase, 0, 0)
        row = {
            "phase": phase,
            "t": item.t,
            "footprint": item.footprint,
            "pressure": item.pressure,
            "compress_bps": item.compress_bps,
            "used": item.used_bytes,
            "swap_used": item.swap_used,
            "active": None,
            "cache": None,
        }
        rows.append(row)
        return row

    def guard(row: dict) -> str:
        if row["pressure"] >= 2:
            return f"pressure {row['pressure']}"
        rate = row["compress_bps"] or 0
        if rate > CAP_COMPRESS:
            return f"compressing {rate / 1e6:.0f} MB/s"
        if row["swap_used"] - swap0 > CAP_SWAP:
            return f"swap grew {(row['swap_used'] - swap0) / 1e6:.0f} MB"
        if row["footprint"] > CAP_FOOTPRINT:
            return f"footprint {row['footprint'] / 1e6:.0f} MB"
        return ""

    if reason := guard(snap("baseline")):
        return finish(out, rows, reason, base)

    import mlx.core as mx
    import mlx.nn as nn
    from core.harness.streaming import SinkCache

    def annotate(row: dict) -> dict:
        row["active"] = mx.get_active_memory()
        row["cache"] = mx.get_cache_memory()
        return row

    row = annotate(snap("imported"))
    if reason := guard(row):
        mx.clear_cache()
        return finish(out, rows, reason, base)

    old_limit = mx.set_memory_limit(LIMIT)
    old_wired = mx.set_wired_limit(0)
    mx.set_wired_limit(old_wired)
    notes = {
        "old_memory_limit": old_limit,
        "wired_limit": old_wired,
        "new_memory_limit": LIMIT,
    }

    held = mx.zeros((BLOCK,), dtype=mx.uint8)
    mx.eval(held)
    annotate(snap("held-16mb"))
    started = time.perf_counter()
    del held
    gc.collect()
    dropped_s = time.perf_counter() - started
    annotate(snap("dropped"))
    started = time.perf_counter()
    mx.clear_cache()
    if hasattr(mx, "synchronize"):
        mx.synchronize()
    cleared_s = time.perf_counter() - started
    annotate(snap("cleared"))
    time.sleep(0.2)
    annotate(snap("cleared-later"))

    mx.set_cache_limit(0)
    again = mx.zeros((BLOCK,), dtype=mx.uint8)
    mx.eval(again)
    annotate(snap("limit0-held"))
    del again
    gc.collect()
    mx.clear_cache()
    annotate(snap("limit0-cleared"))

    refused = ""
    mx.set_memory_limit(8 * 1024 * 1024)
    try:
        too_big = mx.zeros((BLOCK,), dtype=mx.uint8)
        mx.eval(too_big)
        annotate(snap("over-limit-held"))
        del too_big
        gc.collect()
        mx.clear_cache()
        refused = "16 MB allocation succeeded while the limit was 8 MB"
    except Exception as exc:
        refused = f"{type(exc).__name__}: {exc}"
        mx.clear_cache()
    row = annotate(snap("after-over-limit"))
    if reason := guard(row):
        return finish(out, rows, reason, base, notes)

    # One layer's worth of a small window: 4096 tokens, 8 heads, 128 features, fp16.
    # Keys plus values are 16 MB. This is the eviction path, not a 9B cache.
    keep, size, heads, dim = 16, 4096, 8, 128
    rope = nn.RoPE(dim)
    cache = SinkCache(keep, size, rope)
    keys = mx.zeros((1, heads, size, dim), dtype=mx.float16)
    values = mx.zeros(keys.shape, dtype=mx.float16)
    cache.update_and_fetch(keys, values)
    mx.eval(cache.keys, cache.values)
    annotate(snap("kv-full"))
    times = []
    for _ in range(5):
        fresh = mx.zeros((1, heads, 256, dim), dtype=mx.float16)
        started = time.perf_counter()
        cache.evict_for_space(256)
        cache.update_and_fetch(fresh, fresh)
        mx.eval(cache.keys, cache.values)
        if hasattr(mx, "synchronize"):
            mx.synchronize()
        times.append(time.perf_counter() - started)
    annotate(snap("kv-evicted"))
    nbytes = cache.nbytes
    started = time.perf_counter()
    del cache, keys, values, rope, fresh
    gc.collect()
    mx.clear_cache()
    if hasattr(mx, "synchronize"):
        mx.synchronize()
    unload_s = time.perf_counter() - started
    annotate(snap("unloaded"))
    row = annotate(snap("final"))
    if reason := guard(row):
        stopped = reason

    notes.update(
        {
            "drop_s": dropped_s,
            "clear_cache_s": cleared_s,
            "evict_s": times,
            "kv_nbytes": nbytes,
            "unload_s": unload_s,
            "over_limit": refused,
            "stopped": stopped,
            "thermal_before": thermal_text(),
        }
    )
    return finish(out, rows, stopped, base, notes)


def finish(out: Path, rows: list[dict], stopped: str, base, notes: dict | None = None) -> int:
    payload = {"stopped": stopped, "baseline_footprint": base.footprint, "rows": rows, "notes": notes or {}}
    (out / "mlx.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out / "summary.md").write_text(render(payload))
    print(out)
    print(stopped or "completed")
    if notes:
        print(f"clear_cache {notes.get('clear_cache_s', 0) * 1e3:.2f} ms")
        evict = notes.get("evict_s") or [0]
        print(f"evict median {sorted(evict)[len(evict) // 2] * 1e3:.2f} ms")
        print(notes.get("over_limit", ""))
    return 0 if not stopped else 2


def render(payload: dict) -> str:
    notes = payload["notes"]
    lines = [
        "# MLX knobs, no weights",
        "",
        f"Stopped: {payload['stopped'] or 'completed'}",
        "",
        f"Memory limit before: {notes.get('old_memory_limit', 0) / 1e9:.1f} GB. Set to 128 MB for this process.",
        f"Wired limit came back as {notes.get('wired_limit', '—')} when set to 0.",
        "",
        f"Dropping the array took {notes.get('drop_s', 0) * 1e3:.2f} ms. clear_cache took {notes.get('clear_cache_s', 0) * 1e3:.2f} ms.",
        f"Unload (del, gc, clear_cache) took {notes.get('unload_s', 0) * 1e3:.2f} ms.",
        f"Over-limit attempt: {notes.get('over_limit', '')}",
        "",
        "| Phase | Footprint MB | Active MB | Cache MB | Pressure |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in payload["rows"]:
        lines.append(
            "| {phase} | {fp:.1f} | {active} | {cache} | {pressure} |".format(
                phase=row["phase"],
                fp=row["footprint"] / 1e6,
                active="—" if row["active"] is None else f"{row['active'] / 1e6:.1f}",
                cache="—" if row["cache"] is None else f"{row['cache'] / 1e6:.1f}",
                pressure=row["pressure"],
            )
        )
    evict = notes.get("evict_s") or []
    if evict:
        shown = ", ".join(f"{t * 1e3:.2f}" for t in evict)
        lines += [
            "",
            f"KV window {notes.get('kv_nbytes', 0) / 1e6:.1f} MB. Five evictions of 256 tokens, ms: {shown}.",
        ]
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
