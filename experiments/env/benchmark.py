"""Reproducible benchmarks and live multi-app demo for MacJarvis environment sensing.

Run with:
    uv run python experiments/env/benchmark.py
"""

from __future__ import annotations

import csv
import json
import platform
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from core.env import (
    CaptureBudget,
    MacEnvironment,
    MacObserverClient,
    PrivacyPolicy,
    format_for_stream,
    format_timeline,
)


SAFE_DEMO_APPS = ("Cursor", "Notion", "Safari", "iTerm", "iTerm2", "Finder", "ChatGPT")
PRIVATE_MASK_BUNDLES = {
    "com.tinyspeck.slackmacgap",
    "com.apple.MobileSMS",
    "com.microsoft.Outlook",
    "com.apple.mail",
}


def word_set(text: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Za-z0-9_]{2,}", text)}


def word_recall_and_f1(pred: str, ref: str) -> tuple[float, float]:
    p, r = word_set(pred), word_set(ref)
    if not r:
        return 1.0, 1.0
    if not p:
        return 0.0, 0.0
    inter = len(p & r)
    rec = inter / len(r)
    prec = inter / len(p)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return round(rec, 4), round(f1, 4)


def host_metadata() -> dict[str, Any]:
    def _sysctl(key: str) -> str:
        out = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=False)
        return out.stdout.strip()

    sw_ver = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True, check=False).stdout.strip()
    return {
        "machine": platform.machine(),
        "chip": _sysctl("machdep.cpu.brand_string"),
        "mem_gb": round(int(_sysctl("hw.memsize") or "0") / (1024**3), 1),
        "macos_version": sw_ver,
        "python_version": platform.python_version(),
        "timestamp_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def run_tier_benchmarks(client: MacObserverClient, target_wid: int) -> dict[str, Any]:
    results: dict[str, Any] = {}

    # 1. Warm snapshot latency (20 trials)
    client.snapshot()  # warm up
    snap_ms = []
    rss_base = 0
    for _ in range(20):
        s = client.snapshot()
        snap_ms.append(s["elapsed_ms"])
        rss_base = s["process_rss_bytes"]
    results["metadata_snapshot"] = {
        "trials": len(snap_ms),
        "median_ms": round(statistics.median(snap_ms), 2),
        "p95_ms": round(sorted(snap_ms)[int(len(snap_ms) * 0.95)], 2),
        "rss_mb": round(rss_base / 1e6, 2),
    }

    # 2. dHash skip latency (10 trials on same window)
    seed = client.ocr_window(target_wid, level="fast", max_width=1280)
    seed_hash = seed.get("dhash")
    skip_ms, cap_ms, dh_ms = [], [], []
    rss_fast = seed.get("process_rss_bytes", 0)
    for _ in range(10):
        r = client.ocr_window(target_wid, level="fast", max_width=1280, prev_dhash=seed_hash, dhash_threshold=4)
        skip_ms.append(r["total_ms"])
        cap_ms.append(r["capture_ms"])
        dh_ms.append(r["dhash_ms"])
    results["dhash_skip"] = {
        "trials": len(skip_ms),
        "median_ms": round(statistics.median(skip_ms), 2),
        "median_capture_ms": round(statistics.median(cap_ms), 2),
        "median_dhash_ms": round(statistics.median(dh_ms), 2),
        "rss_mb": round(rss_fast / 1e6, 2),
    }

    # 3. OCR modes across widths (5 warm trials each)
    configs = [
        ("ocr_fast_960", "fast", 960),
        ("ocr_fast_1280", "fast", 1280),
        ("ocr_fast_full", "fast", 0),
        ("ocr_accurate_960", "accurate", 960),
        ("ocr_accurate_1280", "accurate", 1280),
        ("ocr_accurate_full", "accurate", 0),
    ]
    for name, level, max_w in configs:
        # 1 warm-up call
        client.ocr_window(target_wid, level=level, max_width=max_w)
        totals, caps, ocrs, confs, chars = [], [], [], [], []
        rss = 0
        img_size = (0, 0)
        for _ in range(5):
            r = client.ocr_window(target_wid, level=level, max_width=max_w)
            totals.append(r["total_ms"])
            caps.append(r["capture_ms"])
            ocrs.append(r["ocr_ms"])
            confs.append(r["mean_confidence"])
            chars.append(r["char_count"])
            rss = r["process_rss_bytes"]
            img_size = (r["image_width"], r["image_height"])
        results[name] = {
            "level": level,
            "max_width": max_w,
            "actual_size": f"{img_size[0]}x{img_size[1]}",
            "trials": len(totals),
            "median_total_ms": round(statistics.median(totals), 2),
            "median_capture_ms": round(statistics.median(caps), 2),
            "median_ocr_ms": round(statistics.median(ocrs), 2),
            "mean_confidence": round(statistics.mean(confs), 3),
            "median_chars": int(statistics.median(chars)),
            "rss_mb": round(rss / 1e6, 2),
        }

    # 4. Daemon reset memory reclaim
    rss_before_reset = rss
    t0 = time.perf_counter()
    client.reset()
    s_after = client.snapshot()
    reset_ms = (time.perf_counter() - t0) * 1000.0
    results["daemon_reset_reclaim"] = {
        "rss_before_mb": round(rss_before_reset / 1e6, 2),
        "rss_after_mb": round(s_after["process_rss_bytes"] / 1e6, 2),
        "reclaimed_mb": round((rss_before_reset - s_after["process_rss_bytes"]) / 1e6, 2),
        "reset_and_ready_ms": round(reset_ms, 2),
    }
    return results


def run_ocr_pareto(client: MacObserverClient, windows: list[Any]) -> list[dict[str, Any]]:
    selected = []
    seen_apps = set()
    for w in windows:
        if w.app_name in SAFE_DEMO_APPS and w.app_name not in seen_apps and w.bounds.width >= 400:
            selected.append(w)
            seen_apps.add(w.app_name)
        if len(selected) >= 4:
            break

    grid = [
        ("fast", 720),
        ("fast", 960),
        ("fast", 1280),
        ("fast", 0),
        ("accurate", 720),
        ("accurate", 960),
        ("accurate", 1280),
        ("accurate", 0),
    ]
    rows: list[dict[str, Any]] = []
    for w in selected:
        # Ground-truth reference = accurate at full Retina resolution
        ref_res = client.ocr_window(w.window_id, level="accurate", max_width=0)
        ref_text = ref_res.get("text", "")
        for level, max_w in grid:
            r = client.ocr_window(w.window_id, level=level, max_width=max_w)
            rec, f1 = word_recall_and_f1(r.get("text", ""), ref_text)
            rows.append(
                {
                    "app_name": w.app_name,
                    "window_id": w.window_id,
                    "window_bounds": f"{int(w.bounds.width)}x{int(w.bounds.height)}",
                    "level": level,
                    "max_width": max_w,
                    "width_label": "full" if max_w == 0 else f"{max_w}px",
                    "image_size": f"{r['image_width']}x{r['image_height']}",
                    "capture_ms": r["capture_ms"],
                    "ocr_ms": r["ocr_ms"],
                    "total_ms": r["total_ms"],
                    "chars": r["char_count"],
                    "lines": r["line_count"],
                    "confidence": r["mean_confidence"],
                    "word_recall": rec,
                    "word_f1": f1,
                }
            )
    return rows


def run_multi_app_and_trace_demo(out_dir: Path) -> dict[str, Any]:
    db_path = out_dir / "demo_history.db"
    if db_path.exists():
        db_path.unlink()

    privacy = PrivacyPolicy(metadata_only_bundle_ids=set(PRIVATE_MASK_BUNDLES))
    budget = CaptureBudget.preset("balanced")

    multi_app_samples: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []

    with MacEnvironment(db_path=db_path, budget=budget, privacy=privacy, persist=True) as env:
        snap = env.observer.snapshot()
        windows = snap["windows"]

        # Part A: Scrape one observation from each distinct visible window (up to 6)
        # including demonstrating PrivacyPolicy redaction on Slack if present.
        seen_apps: set[str] = set()
        demo_windows = []
        for w in windows:
            if w.app_name in seen_apps:
                continue
            if w.app_name in SAFE_DEMO_APPS or w.bundle_id in PRIVATE_MASK_BUNDLES:
                demo_windows.append(w)
                seen_apps.add(w.app_name)
            if len(demo_windows) >= 6:
                break

        for w in demo_windows:
            obs = env.observe(window_id=w.window_id, force_ocr=True)
            if obs is None:
                continue
            multi_app_samples.append(
                {
                    "obs_id": obs.obs_id,
                    "app_name": obs.app_name,
                    "bundle_id": obs.bundle_id,
                    "window_title": obs.window_title,
                    "scraper": obs.scraper,
                    "extraction_method": obs.extraction_method,
                    "context_key": obs.context_key,
                    "structured": obs.structured,
                    "char_count": obs.char_count,
                    "est_tokens": obs.est_tokens,
                    "ocr_confidence": obs.ocr_confidence,
                    "timings": obs.timings.__dict__,
                    "stream_preview": format_for_stream(obs, max_body_chars=380),
                }
            )

        # Part B: 28-tick continuous workload trace cycling realistically:
        #   Ticks 1-8:   Staying on Window 0 (reading -> dHash skips after tick 1!)
        #   Ticks 9-14:  Switching to Window 1 (new app -> OCR once, then dHash skips!)
        #   Ticks 15-20: Switching to Window 2 (new app -> OCR once, then dHash skips!)
        #   Ticks 21-24: Switching back to Window 0 (focus return with unchanged pixels -> 0ms OCR!)
        #   Ticks 25-28: Adaptive controller drops to `minimal` budget -> daemon reset reclaims RSS!
        safe_wins = [w for w in demo_windows if w.bundle_id not in PRIVATE_MASK_BUNDLES]
        if not safe_wins:
            safe_wins = windows[:1]

        # Fresh ChangeDetector so trace starts clean
        env.dedup._windows.clear()
        env.dedup.last_active_context_key = None

        # Baseline full-OCR token estimate per window (what naive polling without dedup would send!)
        naive_tokens_by_wid: dict[int, int] = {}
        for s in multi_app_samples:
            pass
        for w in safe_wins[:3]:
            o_base = next((m for m in multi_app_samples if m["app_name"] == w.app_name), None)
            naive_tokens_by_wid[w.window_id] = o_base["est_tokens"] if o_base else 200

        schedule: list[tuple[int, str]] = []
        w0 = safe_wins[0].window_id
        w1 = safe_wins[min(1, len(safe_wins) - 1)].window_id
        w2 = safe_wins[min(2, len(safe_wins) - 1)].window_id
        for i in range(1, 9):
            schedule.append((w0, "balanced"))
        for i in range(9, 15):
            schedule.append((w1, "balanced"))
        for i in range(15, 21):
            schedule.append((w2, "balanced"))
        for i in range(21, 25):
            schedule.append((w0, "balanced"))
        for i in range(25, 29):
            schedule.append((w0, "minimal"))

        t_start = time.monotonic()
        current_profile = "balanced"
        for tick, (wid, prof) in enumerate(schedule, start=1):
            if prof != current_profile:
                env.set_budget(CaptureBudget.preset(prof))
                current_profile = prof
            obs = env.observe(window_id=wid)
            if obs is None:
                continue
            emitted_tokens = 0 if obs.is_deduped else obs.est_tokens
            naive_tokens = naive_tokens_by_wid.get(wid, 200)
            trace_rows.append(
                {
                    "tick": tick,
                    "t_s": round(time.monotonic() - t_start, 2),
                    "profile": prof,
                    "app_name": obs.app_name,
                    "extraction_method": obs.extraction_method,
                    "dhash_skipped": int(obs.extraction_method == "dhash_skip"),
                    "is_deduped": int(obs.is_deduped),
                    "total_ms": obs.timings.total_ms,
                    "capture_ms": obs.timings.capture_ms,
                    "ocr_ms": obs.timings.ocr_ms,
                    "naive_tokens": naive_tokens,
                    "emitted_tokens": emitted_tokens,
                    "observer_rss_mb": round(obs.timings.observer_rss_bytes / 1e6, 2),
                }
            )
            time.sleep(0.15)

        # Part C: RLM & RAG retrieval benchmark against demo_history.db
        tools = env.rlm_tools()
        queries = ["MacJarvis", "StreamingLLM", "Safari", "sandboxing", "inference", "Cursor"]
        rag_results = []
        for q in queries:
            qt0 = time.perf_counter()
            hits = tools["search_history"](q, limit=5)
            qms = round((time.perf_counter() - qt0) * 1000.0, 3)
            rag_results.append(
                {
                    "query": q,
                    "query_ms": qms,
                    "hit_count": len(hits),
                    "top_hit": (
                        {
                            "obs_id": hits[0]["id"],
                            "app_name": hits[0]["app_name"],
                            "window_title": hits[0]["window_title"],
                            "snippet": hits[0]["snippet"],
                        }
                        if hits
                        else None
                    ),
                }
            )

        timeline_str = tools["get_timeline"]()
        db_stats = tools["db_stats"]()
        env.store.export_jsonl(out_dir / "demo_history.jsonl")

    # Write trace CSV
    csv_path = out_dir / "live_trace.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trace_rows)

    total_naive_tok = sum(r["naive_tokens"] for r in trace_rows)
    total_emit_tok = sum(r["emitted_tokens"] for r in trace_rows)
    ocr_runs = sum(1 for r in trace_rows if r["ocr_ms"] > 0)
    dhash_skips = sum(r["dhash_skipped"] for r in trace_rows)

    return {
        "multi_app_samples": multi_app_samples,
        "trace_summary": {
            "ticks": len(trace_rows),
            "ocr_runs": ocr_runs,
            "dhash_skips": dhash_skips,
            "naive_total_tokens": total_naive_tok,
            "emitted_total_tokens": total_emit_tok,
            "token_reduction_pct": round(100.0 * (1.0 - total_emit_tok / max(1, total_naive_tok)), 1),
            "ocr_reduction_pct": round(100.0 * (1.0 - ocr_runs / max(1, len(trace_rows))), 1),
            "peak_rss_mb": max(r["observer_rss_mb"] for r in trace_rows),
            "minimal_mode_rss_mb": trace_rows[-1]["observer_rss_mb"],
        },
        "trace_rows": trace_rows,
        "rag_queries": rag_results,
        "timeline": timeline_str,
        "db_stats": db_stats,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = host_metadata()
    print(f"Running MacJarvis environment benchmarks on {meta['chip']} ({meta['mem_gb']} GB, macOS {meta['macos_version']})...")

    with MacObserverClient() as client:
        perms = client.permissions()
        snap = client.snapshot()
        windows = snap["windows"]
        target = next((w for w in windows if w.app_name in ("Cursor", "Safari", "Notion", "Finder")), snap["frontmost"])
        assert target is not None, "No visible window found"
        print(f"Benchmark target window: {target.app_name} (wid={target.window_id}, {int(target.bounds.width)}x{int(target.bounds.height)})")

        tier_results = run_tier_benchmarks(client, target.window_id)
        print("Tier benchmarks complete.")

        pareto_rows = run_ocr_pareto(client, windows)
        print(f"OCR Pareto grid complete ({len(pareto_rows)} measurements across {len({r['app_name'] for r in pareto_rows})} apps).")

    demo_results = run_multi_app_and_trace_demo(out_dir)
    print("Multi-app scrape, 28-tick trace, and FTS5 RAG demo complete.")

    payload = {
        "host": meta,
        "permissions": perms.__dict__,
        "tier_benchmarks": tier_results,
        "ocr_pareto": pareto_rows,
        "demo": demo_results,
    }
    summary_path = out_dir / "benchmark_results.json"
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {summary_path}")
    print("\n=== Key Summary ===")
    print("Metadata snapshot median:", tier_results["metadata_snapshot"]["median_ms"], "ms, RSS:", tier_results["metadata_snapshot"]["rss_mb"], "MB")
    print("dHash skip median:", tier_results["dhash_skip"]["median_ms"], "ms")
    print("OCR fast (1280px) median:", tier_results["ocr_fast_1280"]["median_total_ms"], "ms (ocr:", tier_results["ocr_fast_1280"]["median_ocr_ms"], "ms)")
    print("OCR accurate (1280px) median:", tier_results["ocr_accurate_1280"]["median_total_ms"], "ms (ocr:", tier_results["ocr_accurate_1280"]["median_ocr_ms"], "ms)")
    print("Daemon reset RSS reclaim:", tier_results["daemon_reset_reclaim"])
    print("Trace efficiency:", demo_results["trace_summary"])
    print("DB stats:", demo_results["db_stats"])


if __name__ == "__main__":
    main()
