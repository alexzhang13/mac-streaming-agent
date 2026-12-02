"""Isolated benchmark for Qwen3.5-4B native-MLX Vision Tower + Multimodal StreamingLLM.

Measures (on real cached `mlx-community/Qwen3.5-4B-MLX-4bit`, 256 MB MLX cache cap):
  1. Memory footprint delta (`ri_phys_footprint`) for loading `Qwen35VisionTower`.
  2. Resolution / visual-token / latency / KV-cache / comprehension Pareto sweep
     across 4 pixel budgets (`153k`, `245k`, `491k`, `921k` px) on both:
       - a live desktop window screenshot captured via `MacObserver` (compact JPEG), and
       - `docs/diagrams/env_pipeline_flowchart.png` (dense structured diagram text).
  3. Multi-image "latest-N" scaling (`N = 1, 2, 3, 5`) for token budget, KV MB,
     encode+prefill latency, and disk footprint.

Run:
    uv run python experiments/benchmarks/bench_vision.py
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mlx.core as mx
from mlx_lm.sample_utils import make_sampler

from core.env import MacObserverClient
from core.harness.streaming import StreamingLLM
from core.monitor.memory import process_bytes
from core.runtime.loading import DEFAULT_MODEL, load_model
from core.runtime.vision import load_vision_tower, preprocess_image

OUT_DIR = Path(__file__).resolve().parent / "results" / "bench_vision"
DIAGRAM_PATH = Path(__file__).resolve().parents[2] / "docs" / "diagrams" / "env_pipeline_flowchart.png"


def _mb(nbytes: int) -> float:
    return round(nbytes / (1024 * 1024), 2)


def _capture_live_screenshot(dst: Path) -> dict[str, Any] | None:
    client = MacObserverClient()
    if not client.binary_path.exists():
        return None
    with client:
        perms = client.permissions()
        if not perms.screen_recording:
            return None
        snap = client.snapshot()
        target = snap["frontmost"] or (snap["windows"][0] if snap["windows"] else None)
        if target is None:
            return None
        res_off = client.ocr_window(
            target.window_id,
            level="off",
            max_width=1440,
            save_image=str(dst),
            save_max_width=1280,
            save_jpeg_quality=0.75,
        )
        if res_off.get("error") or not dst.is_file():
            return None
        res_ocr = client.ocr_window(
            target.window_id,
            level="fast",
            max_width=1440,
        )
        ocr_text = str(res_ocr.get("text") or "")
        return {
            "app_name": target.app_name,
            "window_title": target.title[:80],
            "path": str(dst),
            "width": int(res_off.get("image_width") or 0),
            "height": int(res_off.get("image_height") or 0),
            "file_kb": round(dst.stat().st_size / 1024.0, 1),
            "capture_only_ms": float(res_off.get("total_ms") or 0.0),
            "ocr_fast_total_ms": float(res_ocr.get("total_ms") or 0.0),
            "ocr_fast_ms": float(res_ocr.get("ocr_ms") or 0.0),
            "ocr_fast_chars": len(ocr_text),
            "ocr_fast_sample": ocr_text[:200],
        }


def _save_jpeg_variant(src_path: Path, dst_path: Path, max_width: int, quality: float = 0.75) -> float:
    """Measure realistic JPEG disk size at a given width using macOS `sips`."""
    import subprocess

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "sips",
            "-s",
            "format",
            "jpeg",
            "-s",
            "formatOptions",
            str(int(quality * 100)),
            "-Z",
            str(max_width),
            str(src_path),
            "--out",
            str(dst_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return round(dst_path.stat().st_size / 1024.0, 1)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    greedy = make_sampler(temp=0.0)

    print("=== TinyJarvis Isolated Vision Benchmark (Qwen3.5-4B-MLX-4bit) ===")
    fp_start = process_bytes()
    print(f"0. Baseline Python process footprint: {_mb(fp_start)} MiB")

    # Capture one live screenshot before loading LLM
    live_shot_path = OUT_DIR / "live_window_1280.jpg"
    live_info = _capture_live_screenshot(live_shot_path)
    if live_info:
        print(
            f"   Captured live window: "
            f"{live_info['width']}x{live_info['height']}, {live_info['file_kb']} KB JPEG "
            f"in {live_info['capture_only_ms']:.1f} ms (ocr_ms=0) | "
            f"Apple Vision .fast OCR: {live_info['ocr_fast_total_ms']:.1f} ms ({live_info['ocr_fast_chars']} chars)"
        )
    else:
        print("   No live screenshot captured; using flowchart diagram fixture.")

    # Measure realistic JPEG sizes at 640 / 768 / 960 / 1280 px
    jpeg_sizes_kb: dict[int, float] = {}
    size_src = live_shot_path if live_info else DIAGRAM_PATH
    for w in (480, 640, 768, 960, 1280):
        jpeg_sizes_kb[w] = _save_jpeg_variant(size_src, OUT_DIR / f"sample_{w}.jpg", w, quality=0.75)
    print(f"   JPEG q=0.75 disk sizes (KB): {jpeg_sizes_kb}")

    # 1. Load text-only LLM first to measure exact vision tower RAM delta
    t0 = time.perf_counter()
    model, tokenizer = load_model(DEFAULT_MODEL, with_vision=False)
    llm_load_s = time.perf_counter() - t0
    fp_llm = process_bytes()
    print(f"1. Loaded text-only Qwen3.5-4B-MLX-4bit in {llm_load_s:.2f} s | footprint={_mb(fp_llm)} MiB")

    # 2. Load Vision Tower separately and attach
    t1 = time.perf_counter()
    vision, token_ids = load_vision_tower(DEFAULT_MODEL)
    vis_load_s = time.perf_counter() - t1
    model.vision_tower = vision
    model.vision_token_ids = token_ids
    fp_with_vis = process_bytes()
    vis_delta_mb = _mb(fp_with_vis - fp_llm)
    print(
        f"2. Loaded Qwen35VisionTower (297 BF16 tensors) in {vis_load_s:.2f} s | "
        f"footprint={_mb(fp_with_vis)} MiB (delta=+{vis_delta_mb} MiB)"
    )

    # Warm up vision tower once (compile Metal shaders)
    warm_src = live_shot_path if live_info else DIAGRAM_PATH
    _ = vision.encode_image(warm_src, max_pixels=153_600)
    mx.clear_cache()

    # 3. Resolution / Token / Latency / KV / Quality Pareto Sweep
    tiers = [
        ("tiny_480", 153_600),
        ("default_640", 245_760),
        ("medium_896", 491_520),
        ("high_1280", 921_600),
    ]
    test_images: list[tuple[str, Path, str]] = [
        (
            "diagram",
            DIAGRAM_PATH,
            "Briefly state the main title at the top of this diagram and name 3 stages shown. One or two sentences.",
        )
    ]
    if live_info:
        test_images.append(
            (
                "live_desktop",
                live_shot_path,
                "What app or window is shown in this screenshot, and what specific text/code/content is visible? Two sentences max.",
            )
        )

    sweep_results: list[dict[str, Any]] = []
    print("\n3. Resolution / Token / Latency / KV / Comprehension Sweep:")
    for img_label, img_path, question in test_images:
        print(f"\n   --- Image: {img_label} ({img_path.name}) ---")
        for tier_name, max_px in tiers:
            # Timed preprocess
            tp0 = time.perf_counter()
            patches, grid_thw = preprocess_image(img_path, max_pixels=max_px)
            mx.eval(patches)
            preprocess_ms = (time.perf_counter() - tp0) * 1000.0

            # Timed vision encode
            tv0 = time.perf_counter()
            vis_emb = vision(patches, grid_thw)
            mx.eval(vis_emb)
            encode_ms = (time.perf_counter() - tv0) * 1000.0
            n_vis_tokens = int(vis_emb.shape[0])
            del patches, vis_emb

            # Fresh StreamingLLM to isolate exact KV cache growth and end-to-end prefill/decode
            stream = StreamingLLM(
                model,
                tokenizer,
                "You are a concise macOS visual assistant.",
                budget=8192,
                sampler=greedy,
                vision=vision,
                vision_max_pixels=max_px,
            )
            # Prime sink only via a tiny text turn so baseline cache is allocated cleanly
            stream.feed("Ready.")
            ctx_before = stream.context
            kv_before = stream.cache_bytes

            tf0 = time.perf_counter()
            stream.feed(question, images=[img_path], max_pixels=max_px)
            feed_total_ms = (time.perf_counter() - tf0) * 1000.0
            ctx_after = stream.context
            kv_after = stream.cache_bytes
            added_tokens = ctx_after - ctx_before
            added_kv_bytes = kv_after - kv_before

            # Decode short answer
            td0 = time.perf_counter()
            chunks = list(stream.respond(max_tokens=48))
            decode_s = time.perf_counter() - td0
            answer = "".join(chunks).strip().replace("\n", " ")
            gen_toks = max(1, len(tokenizer.encode(answer, add_special_tokens=False)))
            decode_tok_s = gen_toks / max(decode_s, 1e-4)

            fp_now = process_bytes()
            # Theoretical exact KV bytes/token for Qwen3.5-4B (8 full-attn layers * 2 * 4 kv_heads * 256 dim * 2B = 32 KiB/tok)
            row = {
                "image": img_label,
                "tier": tier_name,
                "max_pixels": max_px,
                "grid_thw": list(grid_thw),
                "resized_hw": [grid_thw[1] * 16, grid_thw[2] * 16],
                "visual_tokens": n_vis_tokens,
                "turn_total_tokens": added_tokens,
                "preprocess_ms": round(preprocess_ms, 2),
                "vision_encode_ms": round(encode_ms, 2),
                "feed_total_ms": round(feed_total_ms, 2),
                "llm_prefill_est_ms": round(max(0.0, feed_total_ms - preprocess_ms - encode_ms), 2),
                "decode_tok_s": round(decode_tok_s, 1),
                "kv_exact_visual_mib": round(n_vis_tokens * 32.0 / 1024.0, 2),
                "kv_alloc_delta_mib": _mb(added_kv_bytes),
                "footprint_mib": _mb(fp_now),
            }
            sweep_results.append(row)
            print(
                f"   [{tier_name:11s}] {row['resized_hw'][1]:4d}x{row['resized_hw'][0]:<4d} "
                f"| {n_vis_tokens:4d} vis_tok | enc={encode_ms:6.1f}ms feed={feed_total_ms:6.1f}ms "
                f"| kv={row['kv_exact_visual_mib']:5.2f}MiB | {decode_tok_s:4.1f} tok/s | fp={row['footprint_mib']}MiB"
            )
            if img_label == "diagram":
                print(f"      -> {answer[:220]!r}")
            del stream
            gc.collect()
            mx.clear_cache()

    # 3b. Text-only OCR baseline on the exact same live window (apples-to-apples vs. Vision)
    ocr_baseline: dict[str, Any] | None = None
    if live_info and live_info["ocr_fast_chars"] > 0:
        ocr_text = live_info["ocr_fast_sample"]
        # Re-read full OCR text tokens accurately from a quick stream feed
        stream = StreamingLLM(
            model,
            tokenizer,
            "You are a concise macOS visual assistant.",
            budget=8192,
            sampler=greedy,
        )
        stream.feed("Ready.")
        ctx0 = stream.context
        # Typical TinyJarvis compact [OBS] payload is capped at 1000 chars (~220 tokens)
        ocr_prompt = (
            f"[OBS] App={live_info['app_name']} Title={live_info['window_title']}\n"
            f"OCR snippet:\n{ocr_text}\n"
            "What app or window is shown, and what specific content is visible? Two sentences max."
        )
        t_ocr0 = time.perf_counter()
        stream.feed(ocr_prompt)
        ocr_feed_ms = (time.perf_counter() - t_ocr0) * 1000.0
        ocr_toks = stream.context - ctx0
        ocr_ans = "".join(stream.respond(max_tokens=48)).strip().replace("\n", " ")
        ocr_baseline = {
            "ocr_capture_plus_fast_ms": round(live_info["ocr_fast_total_ms"], 1),
            "ocr_prompt_tokens": ocr_toks,
            "ocr_feed_ms": round(ocr_feed_ms, 2),
            "ocr_total_pipeline_ms": round(live_info["ocr_fast_total_ms"] + ocr_feed_ms, 1),
            "kv_exact_mib": round(ocr_toks * 32.0 / 1024.0, 2),
        }
        print(
            f"\n3b. Text-Only Apple Vision .fast OCR Baseline (same window): "
            f"{ocr_toks} tok | OCR={live_info['ocr_fast_total_ms']:.1f}ms + feed={ocr_feed_ms:.1f}ms "
            f"= {ocr_baseline['ocr_total_pipeline_ms']:.1f}ms | KV={ocr_baseline['kv_exact_mib']} MiB"
        )
        del stream
        gc.collect()
        mx.clear_cache()

    # 4. Multi-image "Latest-N" scaling at default_640 (245,760 px)
    print("\n4. Multi-Image Latest-N Scaling (default_640 = 245,760 px):")
    latest_n_results: list[dict[str, Any]] = []
    bench_img = live_shot_path if live_info else DIAGRAM_PATH
    for n_imgs in (1, 2, 3, 5):
        stream = StreamingLLM(
            model,
            tokenizer,
            "You are a concise macOS visual assistant.",
            budget=16384,
            sampler=greedy,
            vision=vision,
            vision_max_pixels=245_760,
        )
        stream.feed("Ready.")
        ctx0 = stream.context
        t_start = time.perf_counter()
        stream.feed(f"Here are the latest {n_imgs} screenshots.", images=[bench_img] * n_imgs, max_pixels=245_760)
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        added_toks = stream.context - ctx0
        vis_toks = stream.tokens.count(token_ids["image_token_id"])
        fp_n = process_bytes()
        entry = {
            "n_images": n_imgs,
            "visual_tokens": vis_toks,
            "total_turn_tokens": added_toks,
            "pct_of_8k_ctx": round(vis_toks / 8192 * 100.0, 2),
            "pct_of_16k_ctx": round(vis_toks / 16384 * 100.0, 2),
            "kv_exact_visual_mib": round(vis_toks * 32.0 / 1024.0, 2),
            "total_feed_ms": round(elapsed_ms, 1),
            "ms_per_image": round(elapsed_ms / n_imgs, 1),
            "footprint_mib": _mb(fp_n),
            "disk_kb_at_768px": round(jpeg_sizes_kb[768] * n_imgs, 1),
        }
        latest_n_results.append(entry)
        print(
            f"   N={n_imgs}: {vis_toks:4d} vis_tok ({entry['pct_of_16k_ctx']:4.1f}% of 16K) "
            f"| KV={entry['kv_exact_visual_mib']:5.2f} MiB | feed={elapsed_ms:6.1f} ms "
            f"({entry['ms_per_image']:.1f} ms/img) | disk={entry['disk_kb_at_768px']:.0f} KB | fp={entry['footprint_mib']} MiB"
        )
        del stream
        gc.collect()
        mx.clear_cache()

    if live_info:
        live_info_safe = {
            k: v
            for k, v in live_info.items()
            if k not in {"app_name", "window_title", "path", "ocr_fast_sample"}
        }
    else:
        live_info_safe = None
    summary = {
        "model": DEFAULT_MODEL,
        "kv_kib_per_token_qwen35_4b": 32.0,
        "memory_mib": {
            "python_baseline": _mb(fp_start),
            "text_only_llm": _mb(fp_llm),
            "llm_plus_vision_tower": _mb(fp_with_vis),
            "vision_tower_delta": vis_delta_mb,
        },
        "load_seconds": {
            "text_only_llm": round(llm_load_s, 2),
            "vision_tower": round(vis_load_s, 2),
        },
        "live_capture": live_info_safe,
        "ocr_baseline": ocr_baseline,
        "jpeg_q75_kb_by_width": jpeg_sizes_kb,
        "resolution_sweep": sweep_results,
        "latest_n_scaling_245k": latest_n_results,
    }
    out_json = OUT_DIR / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    # Clean up temporary live/resized JPEGs so no desktop pixels remain on disk
    for jpg in OUT_DIR.glob("*.jpg"):
        jpg.unlink(missing_ok=True)
    print(f"\nSaved benchmark summary to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
