"""Command-line interface for MacJarvis environment sensing and RAG DB inspection."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from core.env.environment import DEFAULT_DB_PATH, MacEnvironment
from core.env.formatter import format_for_stream, format_timeline
from core.env.schema import CaptureBudget
from core.env.store import ObservationStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m core.env", description="MacJarvis screen sensing environment")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite history DB path")
    parser.add_argument(
        "--profile",
        choices=("rich", "balanced", "low_power", "minimal"),
        default="balanced",
        help="Adaptive compute capture budget profile",
    )
    parser.add_argument("--save-images", action="store_true", help="Explicitly store compact JPEG screenshots")
    parser.add_argument("--image-max-width", type=int, default=768, help="Max width in px for saved screenshots")

    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("permissions", help="Show macOS Screen Recording & Accessibility status")
    sub.add_parser("windows", help="List currently visible on-screen windows")
    sub.add_parser("scrapers", help="List registered application scrapers")

    p_probe = sub.add_parser("probe", help="Take one observation of the frontmost (or specified) window")
    p_probe.add_argument("--window-id", type=int, default=None)
    p_probe.add_argument("--json", action="store_true", help="Emit raw JSON instead of StreamingLLM text")
    p_probe.add_argument("--no-persist", action="store_true")

    p_watch = sub.add_parser("watch", help="Stream live observations for N seconds")
    p_watch.add_argument("--duration", type=float, default=20.0)
    p_watch.add_argument("--interval", type=float, default=None, help="Override poll interval seconds")
    p_watch.add_argument("--show-deduped", action="store_true")

    p_query = sub.add_parser("query", help="BM25 full-text search over stored observations")
    p_query.add_argument("q", help="Search query")
    p_query.add_argument("--app", default=None)
    p_query.add_argument("--limit", type=int, default=8)

    p_tl = sub.add_parser("timeline", help="Print chronological session summary")
    p_tl.add_argument("--limit", type=int, default=30)

    sub.add_parser("stats", help="Print DB and token-rate statistics")

    args = parser.parse_args(argv)
    budget = CaptureBudget.preset(args.profile)
    if args.save_images:
        budget = replace(budget, save_images=True, image_max_width=args.image_max_width)

    if args.cmd == "query":
        store = ObservationStore(args.db)
        try:
            hits = store.search_fts(args.q, app=args.app, limit=args.limit)
            print(json.dumps(hits, indent=2, ensure_ascii=False))
        finally:
            store.close()
        return 0

    if args.cmd == "timeline":
        store = ObservationStore(args.db)
        try:
            print(format_timeline(store.timeline(limit=args.limit)))
        finally:
            store.close()
        return 0

    if args.cmd == "stats":
        store = ObservationStore(args.db)
        try:
            print(json.dumps(store.stats(), indent=2, ensure_ascii=False))
        finally:
            store.close()
        return 0

    if args.cmd == "scrapers":
        from core.env.scrapers import DEFAULT_REGISTRY

        print(json.dumps(DEFAULT_REGISTRY.list_scrapers(), indent=2))
        return 0

    with MacEnvironment(db_path=args.db, budget=budget, persist=not getattr(args, "no_persist", False)) as env:
        if args.cmd == "permissions":
            p = env.permissions(refresh=True)
            print(json.dumps(p.__dict__, indent=2))
            return 0

        if args.cmd == "windows":
            snap = env.observer.snapshot()
            for w in snap["windows"]:
                mark = "*" if w.is_frontmost else " "
                print(
                    f"{mark} wid={w.window_id:<7} z={w.z_index:<2} "
                    f"{w.app_name:<18} ({w.bundle_id}) — {w.title[:70]}"
                )
            return 0

        if args.cmd == "probe":
            obs = env.observe(window_id=args.window_id, force_ocr=True)
            if obs is None:
                print("No visible window found.", file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps(obs.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(format_for_stream(obs))
                print(
                    f"\n--- scraper={obs.scraper} method={obs.extraction_method} "
                    f"total={obs.timings.total_ms}ms (cap={obs.timings.capture_ms}ms "
                    f"dhash={obs.timings.dhash_ms}ms ocr={obs.timings.ocr_ms}ms) "
                    f"rss={obs.timings.observer_rss_bytes / 1e6:.1f}MB est_tokens={obs.est_tokens} ---"
                )
            return 0

        if args.cmd == "watch":
            if args.interval is not None:
                env.set_budget(CaptureBudget(**{**budget.__dict__, "poll_interval_s": args.interval}))
            for obs in env.stream(duration_s=args.duration, yield_deduped=args.show_deduped):
                if obs.is_deduped:
                    print(
                        f"[SKIP {obs.iso_time}] {obs.app_name} ({obs.dedup_reason}) "
                        f"total={obs.timings.total_ms}ms"
                    )
                else:
                    print("=" * 72)
                    print(format_for_stream(obs, max_body_chars=600))
                    print(
                        f"  [meta: obs_id={obs.obs_id} scraper={obs.scraper} method={obs.extraction_method} "
                        f"total={obs.timings.total_ms}ms est_tokens={obs.est_tokens}]"
                    )
            return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
