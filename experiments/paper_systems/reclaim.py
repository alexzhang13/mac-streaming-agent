"""E4: how much memory each backoff mode gives back, and how fast (paper §4, appendix).

One process: load the model, restore the saved 16K window, run a few agent cycles (so MLX's buffer cache holds
what a working agent holds), then apply the S2, S3 and S4 knobs in turn exactly as bgagent/production do,
measuring the process's physical footprint (task_info phys_footprint, which counts GPU buffers) and the
wall time of each step. Finally reload + restore, timing both. Repeats --reps times in fresh processes.

Usage: uv run python experiments/paper_systems/reclaim.py [--reps 5]
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import tempfile
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
WARM_KV = ROOT / "experiments/paper_systems/results/warm_kv_16k.safetensors"


def one() -> dict:
    import mlx.core as mx

    from core.harness.streaming import StreamingLLM
    from core.monitor.memory import process_bytes
    from core.runtime.loading import DEFAULT_MODEL, load_model

    sys.path.insert(0, str(ROOT / "experiments/paper_systems"))
    from bgagent import corpus_chunks

    fp = lambda: process_bytes(os.getpid()) / 2**30  # noqa: E731
    out = {"fp_start": fp()}
    t = time.perf_counter()
    model, tok = load_model(DEFAULT_MODEL, loader="download")
    mx.set_cache_limit(256 << 20)
    stream = StreamingLLM(model, tok, "You are a background assistant on the user's Mac. "
                          "Read each screen observation and write a short note on what the user is doing.",
                          budget=16384, sampling={"temp": 0.0, "top_p": 1.0, "top_k": 0})
    out["load_s"] = time.perf_counter() - t
    t = time.perf_counter()
    out["restore"] = stream.restore(str(WARM_KV), tag="warm16k")
    out["restore_s"] = time.perf_counter() - t
    chunks = corpus_chunks()
    for i in range(6):
        stream.feed(f"[OBS] {chunks[(1000 + i) % len(chunks)]}\nWrite a one-sentence note.")
        for _ in stream.respond(max_tokens=96):
            pass
    mx.synchronize()
    out["fp_working"] = fp()
    out["mlx_cache_gib"] = mx.get_cache_memory() / 2**30
    out["mlx_active_gib"] = mx.get_active_memory() / 2**30
    # S2: pause (cache cap 128 MB; nothing freed immediately)
    mx.set_cache_limit(128 << 20)
    out["fp_S2"] = fp()
    # S3a: flush the buffer cache, cap 64 MB
    t = time.perf_counter()
    mx.set_cache_limit(64 << 20)
    mx.clear_cache()
    out["S3_flush_s"] = time.perf_counter() - t
    out["fp_S3_flush"] = fp()
    # S3b: shrink the KV window to 2048 recent tokens (production S3 does both)
    t = time.perf_counter()
    keep = len(stream.sink) + 2048
    for c in stream.windows:
        if c.size > keep and c.offset > keep:
            c.size = keep
            c.evict_for_space(0)
    mx.eval([c.state for c in stream.cache])
    mx.clear_cache()
    out["S3_kv_s"] = time.perf_counter() - t
    out["fp_S3_kv"] = fp()
    # S4: unload (save the stream first, as production does)
    t = time.perf_counter()
    path = os.path.join(tempfile.gettempdir(), f"reclaim_{os.getpid()}.safetensors")
    stream.save(path, tag="bg")
    out["save_s"] = time.perf_counter() - t
    t = time.perf_counter()
    stream = None
    model = None
    gc.collect()
    mx.clear_cache()
    out["unload_s"] = time.perf_counter() - t
    out["fp_S4"] = fp()
    out["S4_mlx_active_gib"] = mx.get_active_memory() / 2**30
    out["S4_mlx_cache_gib"] = mx.get_cache_memory() / 2**30
    out["S4_gc_referrers"] = len(gc.get_objects())
    # Diagnosis: which live containers still hold large MLX arrays after the unload?
    seen, held, owners = set(), 0, {}
    for o in gc.get_objects():
        try:
            if isinstance(o, dict):
                vals = o.values()
            elif isinstance(o, (list, tuple)):
                vals = o
            else:
                d = getattr(o, "__dict__", None)
                vals = d.values() if isinstance(d, dict) else ()
            for v in vals:
                if isinstance(v, mx.array) and id(v) not in seen and v.nbytes >= 1 << 20:
                    seen.add(id(v))
                    held += v.nbytes
                    key = type(o).__name__
                    if type(o) is dict:
                        refs = [type(r).__name__ for r in gc.get_referrers(o) if not isinstance(r, (list, dict))][:2]
                        key = f"dict<-{','.join(refs) or '?'}"
                    owners[key] = owners.get(key, 0) + v.nbytes
        except Exception:
            pass
    out["S4_live_big_arrays_gib"] = held / 2**30
    out["S4_live_big_array_owners"] = {k: round(b / 2**30, 3) for k, b in sorted(owners.items(), key=lambda x: -x[1])[:8]}
    # reload + restore
    t = time.perf_counter()
    model, tok = load_model(DEFAULT_MODEL, loader="download")
    stream = StreamingLLM(model, tok, "You are a background assistant on the user's Mac. "
                          "Read each screen observation and write a short note on what the user is doing.",
                          budget=16384, sampling={"temp": 0.0, "top_p": 1.0, "top_k": 0})
    out["reload_s"] = time.perf_counter() - t
    t = time.perf_counter()
    out["restore2"] = stream.restore(path, tag="bg")
    out["restore2_s"] = time.perf_counter() - t
    out["fp_reloaded"] = fp()
    os.remove(path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--child", action="store_true")
    a = ap.parse_args()
    if a.child:
        print(json.dumps(one()), flush=True)
        return
    res = []
    for r in range(a.reps):
        p = subprocess.run([sys.executable, __file__, "--child"], capture_output=True, text=True, cwd=ROOT)
        line = [l for l in p.stdout.splitlines() if l.startswith("{")]
        if not line:
            print(p.stderr[-2000:])
            raise SystemExit("child failed")
        res.append(json.loads(line[-1]))
        print(res[-1], flush=True)
    out = ROOT / f"experiments/paper_systems/results/reclaim_{int(time.time())}.json"
    out.write_text(json.dumps(dict(machine="Apple M5, 32 GB, macOS 27.2.1", model="Qwen3.5-4B 4-bit MLX",
                                   runs=res), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
