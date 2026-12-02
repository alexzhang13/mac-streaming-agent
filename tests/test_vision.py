"""Tests for explicit vision support: Qwen3.5 VisionTower, multimodal StreamingLLM,
compact JPEG screenshot capture/storage, privacy gating, latest-N ring buffer, and view_image tool.

Zero 4B model weights are loaded; real checkpoint compatibility is verified by reading only
the safetensors JSON header.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from core.agent import AgentEnvironment, TinyJarvisAgent
from core.agent.tools import Toolbox, tools_for
from core.env import CaptureBudget, MacEnvironment, MacObserverClient, ObservationStore
from core.env.schema import Permissions, WindowBounds, WindowInfo
from core.harness.streaming import StreamingLLM
from core.memory import FolderIndex, MemoryFolder
from core.runtime.vision import (
    DEFAULT_IMAGE_TOKEN_ID,
    DEFAULT_VISION_END_TOKEN_ID,
    DEFAULT_VISION_START_TOKEN_ID,
    Qwen35VisionConfig,
    Qwen35VisionTower,
    estimate_visual_tokens,
    load_image_rgb,
    preprocess_image,
    smart_resize,
)


def _tiny_vision_tower(out_hidden_size: int = 32) -> Qwen35VisionTower:
    mx.random.seed(7)
    cfg = Qwen35VisionConfig(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        in_channels=3,
        patch_size=16,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=out_hidden_size,
        num_position_embeddings=16,  # 4x4 grid
    )
    tower = Qwen35VisionTower(cfg)
    mx.eval(tower.parameters())
    return tower


def _greedy(logprobs):
    return mx.argmax(logprobs, axis=-1)


def test_smart_resize_and_visual_token_budget():
    h, w = smart_resize(1734, 3438, factor=32, min_pixels=65_536, max_pixels=245_760)
    assert h % 32 == 0 and w % 32 == 0
    assert 65_536 <= h * w <= 245_760
    n_toks = estimate_visual_tokens(3438, 1734, max_pixels=245_760)
    assert n_toks == (h // 32) * (w // 32)
    assert 64 <= n_toks <= 256


def test_coregraphics_image_decode_and_preprocess():
    # 1. Synthetic RGB array
    arr = np.full((128, 192, 3), 180, dtype=np.uint8)
    patches, grid_thw = preprocess_image(arr, min_pixels=4096, max_pixels=65_536)
    t, gh, gw = grid_thw
    assert t == 1 and gh == 8 and gw == 12
    assert patches.shape == (gh * gw, 2, 16, 16, 3)
    assert float(mx.min(patches)) >= -1.01 and float(mx.max(patches)) <= 1.01

    # 2. Real PNG on disk via macOS CoreGraphics + ImageIO (zero Pillow dependency)
    sample_png = Path(__file__).resolve().parents[1] / "docs" / "diagrams" / "env_pipeline_flowchart.png"
    if sample_png.exists():
        rgb = load_image_rgb(sample_png, factor=32, min_pixels=65_536, max_pixels=245_760)
        assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8
        assert rgb.shape[0] % 32 == 0 and rgb.shape[1] % 32 == 0


def test_qwen35_vision_tower_forward_and_real_checkpoint_schema():
    tower = _tiny_vision_tower(out_hidden_size=32)
    arr = np.random.default_rng(0).integers(0, 255, size=(128, 192, 3), dtype=np.uint8)
    emb = tower.encode_image(arr, min_pixels=4096, max_pixels=65_536)
    # 128x192 -> (128/32)*(192/32) = 4 * 6 = 24 merged visual tokens
    assert emb.shape == (24, 32)
    assert bool(mx.all(mx.isfinite(emb)).item())

    # Zero-RAM schema verification against the real cached Qwen3.5-4B-MLX-4bit safetensors header
    snapshots = glob.glob(
        os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/*")
    )
    if not snapshots:
        pytest.skip("Qwen3.5-4B-MLX-4bit not in local Hugging Face cache")
    snap = Path(snapshots[0])
    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    vcfg = Qwen35VisionConfig.from_dict(cfg["vision_config"])
    # Instantiate skeleton without calling mx.eval() (lazy placeholders take ~0 MB RAM)
    real_skeleton = Qwen35VisionTower(vcfg)
    expected_shapes = {k: list(v.shape) for k, v in tree_flatten(real_skeleton.parameters())}

    disk_shapes: dict[str, list[int]] = {}
    for sf in sorted(snap.glob("*.safetensors")):
        with sf.open("rb") as f:
            hlen = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(hlen))
        for k, meta in hdr.items():
            if k != "__metadata__" and k.startswith("vision_tower."):
                disk_shapes[k[len("vision_tower.") :]] = list(meta["shape"])

    assert len(disk_shapes) == 297
    assert disk_shapes == expected_shapes


def test_streaming_llm_multimodal_feed_eviction_and_save_restore(tiny_llm, tmp_path: Path):
    model, tokenizer = tiny_llm
    vision = _tiny_vision_tower(out_hidden_size=32)

    # 1. Explicit guard: passing images when vision is NOT enabled raises cleanly
    text_only = StreamingLLM(model, tokenizer, "You are a test.", budget=1024, sampler=_greedy)
    img_a = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="no vision tower"):
        text_only.feed("Look at this", images=[img_a])

    # 2. Multimodal feed & reply with vision tower attached
    img_b = np.full((64, 64, 3), 255, dtype=np.uint8)
    s1 = StreamingLLM(model, tokenizer, "You are a test.", budget=1024, sampler=_greedy, vision=vision)
    s2 = StreamingLLM(model, tokenizer, "You are a test.", budget=1024, sampler=_greedy, vision=vision)
    s1.feed("What color?", images=[img_a], max_pixels=4096)
    s2.feed("What color?", images=[img_b], max_pixels=4096)

    # 64x64 -> 4 visual tokens wrapped by <|vision_start|> and <|vision_end|>
    assert DEFAULT_VISION_START_TOKEN_ID in s1.tokens
    assert s1.tokens.count(DEFAULT_IMAGE_TOKEN_ID) == 4
    assert DEFAULT_VISION_END_TOKEN_ID in s1.tokens

    # Verify the two different raw images produced genuinely different KV states
    k1 = s1.windows[0].keys[..., : s1.context, :]
    k2 = s2.windows[0].keys[..., : s2.context, :]
    assert not bool(mx.allclose(k1, k2, atol=1e-4).item())

    # 3. Trigger SinkCache eviction across mixed image + text turns, then save & restore
    for i in range(25):
        s1.feed(f"[OBS {i}] editing document section {i} " * 4, images=[img_a] if i % 5 == 0 else None, max_pixels=4096)
    "".join(s1.respond(max_tokens=6))
    assert len(s1.tokens) > s1.budget >= s1.context

    kv_file = tmp_path / "kv_vision.safetensors"
    s1.save(kv_file, tag="tiny-v")

    restored = StreamingLLM(model, tokenizer, "You are a test.", budget=1024, sampler=_greedy, vision=vision)
    assert restored.restore(kv_file, tag="tiny-v") == "restored"
    assert restored.context == s1.context
    assert "".join(restored.reply("next?", max_tokens=8)) == "".join(s1.reply("next?", max_tokens=8))

    # 4. Replaying under a new prompt strips orphaned image placeholder tokens cleanly
    replayed = StreamingLLM(model, tokenizer, "A different system prompt.", budget=1024, sampler=_greedy, vision=vision)
    assert replayed.restore(kv_file, tag="tiny-v") == "replayed"
    assert DEFAULT_IMAGE_TOKEN_ID not in replayed.tokens
    assert DEFAULT_VISION_START_TOKEN_ID not in replayed.tokens


def test_mac_observer_saves_compact_jpeg_without_waking_ocr(tmp_path: Path):
    client = MacObserverClient()
    if not client.binary_path.exists():
        pytest.skip("MacObserver release binary not built")
    with client:
        perms = client.permissions()
        if not perms.screen_recording:
            pytest.skip("Screen Recording permission not granted")
        snap = client.snapshot()
        target = snap["frontmost"] or (snap["windows"][0] if snap["windows"] else None)
        if target is None:
            pytest.skip("No visible on-screen window")

        jpg_path = tmp_path / "shots" / "frame1.jpg"
        res1 = client.ocr_window(
            target.window_id,
            level="off",
            max_width=640,
            save_image=str(jpg_path),
            save_max_width=640,
            save_jpeg_quality=0.75,
        )
        assert res1.get("error") is None
        assert res1["ocr_ms"] == 0
        assert res1["saved_image_path"] == str(jpg_path)
        assert jpg_path.is_file() and 1000 < jpg_path.stat().st_size < 500_000
        assert res1["image_width"] <= 640

        # Same dHash -> skipped_unchanged=True and does NOT write a duplicate file
        jpg_path2 = tmp_path / "shots" / "frame2.jpg"
        res2 = client.ocr_window(
            target.window_id,
            level="off",
            max_width=640,
            prev_dhash=res1["dhash"],
            dhash_threshold=4,
            save_image=str(jpg_path2),
            save_max_width=640,
        )
        assert res2["skipped_unchanged"] is True
        assert res2.get("saved_image_path") is None
        assert not jpg_path2.exists()


class _FakeObserver:
    """In-memory stand-in for MacObserverClient to test storage, privacy gating, and retention."""

    def __init__(self, windows: list[WindowInfo]):
        self._windows = list(windows)
        self._idx = 0
        self.ocr_calls = 0

    def start(self):
        pass

    def close(self):
        pass

    def reset(self):
        pass

    def permissions(self) -> Permissions:
        return Permissions(screen_recording=True, accessibility=False)

    def snapshot(self):
        w = self._windows[min(self._idx, len(self._windows) - 1)]
        self._idx += 1
        return {
            "timestamp": 1700000000.0 + self._idx * 5.0,
            "idle_seconds": 1.0,
            "frontmost": w,
            "windows": [w],
            "process_rss_bytes": 4_000_000,
            "elapsed_ms": 0.5,
        }

    def ocr_window(self, window_id, *, save_image=None, **kwargs):
        self.ocr_calls += 1
        saved = None
        if save_image:
            p = Path(save_image)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"\xff\xd8\xff\xe0FAKEJPEG" + str(self.ocr_calls).encode())
            saved = str(p)
        return {
            "window_id": window_id,
            "skipped_unchanged": False,
            "dhash": f"{self.ocr_calls:016x}",
            "dhash_distance": 16,
            "image_width": 640,
            "image_height": 384,
            "text": f"Unique screen content frame {self.ocr_calls}",
            "mean_confidence": 0.9,
            "capture_ms": 10.0,
            "dhash_ms": 1.0,
            "ocr_ms": 15.0,
            "process_rss_bytes": 10_000_000,
            "saved_image_path": saved,
        }


def test_environment_screenshot_storage_privacy_gate_and_retention(tmp_path: Path):
    bounds = WindowBounds(0, 0, 1280, 800)
    wins = [
        WindowInfo(1, 100, "1Password", "com.1password.1password", "Vault", bounds, True, 0),
        WindowInfo(2, 101, "Cursor", "com.todesktop.230313mzl4w4u92", "a.py", bounds, True, 0),
        WindowInfo(3, 101, "Cursor", "com.todesktop.230313mzl4w4u92", "b.py", bounds, True, 0),
        WindowInfo(4, 101, "Cursor", "com.todesktop.230313mzl4w4u92", "c.py", bounds, True, 0),
    ]
    fake = _FakeObserver(wins)
    shots_dir = tmp_path / "shots"
    budget = replace(CaptureBudget.preset("balanced"), save_images=True, image_max_width=640)

    with MacEnvironment(
        db_path=tmp_path / "history.db",
        budget=budget,
        observer=fake,  # type: ignore[arg-type]
        screenshots_dir=shots_dir,
        max_screenshots=2,
    ) as env:
        # 1. Blocked app -> ZERO capture, ZERO saved image
        obs_blocked = env.observe()
        assert obs_blocked is not None and obs_blocked.extraction_method == "redacted_app"
        assert obs_blocked.image_path is None
        assert fake.ocr_calls == 0

        # 2. Allowed frames -> saved, stored in DB, pruned to max_screenshots=2
        obs1 = env.observe()
        obs2 = env.observe()
        obs3 = env.observe()
        assert obs1 and obs1.image_path and obs2 and obs2.image_path and obs3 and obs3.image_path

        remaining = list(shots_dir.rglob("*.jpg"))
        assert len(remaining) == 2  # rolling cap pruned oldest
        imgs = env.rlm_tools()["get_recent_images"](limit=5)
        assert len(imgs) == 3
        assert imgs[-1]["image_path"] == obs3.image_path

    # Verify MemoryFolder read-only protection & FolderIndex ignoring binary JPEGs
    mem = MemoryFolder(tmp_path / "memory")
    sample_shot = mem.root / "screenshots" / "2026-11-29" / "test.jpg"
    sample_shot.parent.mkdir(parents=True, exist_ok=True)
    sample_shot.write_bytes(b"\xff\xd8\xff\xe0binaryjpeg")
    with pytest.raises(ValueError, match="read-only"):
        mem.write("screenshots/hack.md", "nope")
    assert "binary image file" in mem.read("screenshots/2026-11-29/test.jpg")

    idx = FolderIndex(mem, tmp_path / "idx.db")
    idx.refresh()
    indexed_paths = [r[0] for r in idx.db.execute("SELECT path FROM files").fetchall()]
    assert all(not p.endswith(".jpg") for p in indexed_paths)
    idx.close()


def test_agent_latest_n_screenshots_and_view_image_tool(tiny_llm, tmp_path: Path):
    model, tokenizer = tiny_llm
    vision = _tiny_vision_tower(out_hidden_size=32)
    model.vision_tower = vision
    try:
        mem = MemoryFolder(tmp_path / "memory")
        # Create 3 valid real PNG/JPEG files via CoreGraphics? Even simpler: copy a real PNG or write synthetic via MacObserver/PNG!
        sample_png = Path(__file__).resolve().parents[1] / "docs" / "diagrams" / "env_pipeline_flowchart.png"
        if not sample_png.exists():
            pytest.skip("Sample PNG fixture missing")
        shot_paths: list[Path] = []
        for i in range(3):
            dst = mem.root / "screenshots" / "2026-11-29" / f"frame_{i}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(sample_png.read_bytes())
            shot_paths.append(dst)

        # Tool schemas: view_image is ONLY exposed when with_vision=True
        assert "view_image" not in [t["function"]["name"] for t in tools_for(with_vision=False)]
        assert "view_image" in [t["function"]["name"] for t in tools_for(with_vision=True)]

        with AgentEnvironment(enable_screen=False, memory=mem, save_images=True) as env:
            agent = TinyJarvisAgent(
                env,
                with_llm=True,
                with_vision=True,
                vision_latest=2,
                vision_max_pixels=16_384,  # tiny 128x128 -> 16 tokens for fast test
                llm=(model, tokenizer),
                state_dir=tmp_path / "state",
                hud_state_path=tmp_path / "hud.json",
                budget=4096,
                enforce_policy=False,
            )
            for i, p in enumerate(shot_paths):
                agent.remember_screenshot(p, f"Frame {i}")

            # 1. query() automatically attaches the latest N=2 screenshots
            agent._ensure_llm_loaded()
            assert agent._stream.has_vision is True
            agent.query("What is currently visible?")
            ask_events = [e for e in agent.events if e["kind"] == "ask"]
            assert ask_events and ask_events[-1]["images"] == 2
            assert agent._stream.tokens.count(DEFAULT_VISION_START_TOKEN_ID) == 2

            # 2. Toolbox view_image tool queues a validated relative screenshot path
            assert agent.tools is not None
            msg = agent.tools.run("view_image", {"path": "screenshots/2026-11-29/frame_0.png"})
            assert "Attached screenshot" in msg
            queued = agent.tools.take_images()
            assert queued == [str(shot_paths[0])]
            assert agent.tools.take_images() == []

            # Reject path traversal and non-image files
            err_traversal = agent.tools.run("view_image", {"path": "../../etc/passwd"})
            assert "outside" in err_traversal.lower() or "ValueError" in err_traversal
            mem.write("now.md", "plain text")
            err_text = agent.tools.run("view_image", {"path": "now.md"})
            assert "not an image" in err_text
            agent.close()
    finally:
        if hasattr(model, "vision_tower"):
            delattr(model, "vision_tower")
