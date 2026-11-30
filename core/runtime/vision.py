"""Native MLX Vision Tower and zero-dependency macOS image loader for Qwen3.5 VLM.

Loads the `vision_tower.*` weights that already ship inside Qwen3.5 MLX checkpoints
(e.g., `mlx-community/Qwen3.5-4B-MLX-4bit`) without requiring Pillow, PyTorch, or
`mlx-vlm`. Image decoding and high-quality resizing use macOS's built-in
CoreGraphics + ImageIO frameworks via `ctypes`.
"""

from __future__ import annotations

import ctypes
import json
import math
from ctypes import Structure, c_bool, c_char_p, c_double, c_int, c_long, c_size_t, c_uint32, c_void_p
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# Default Qwen3.5 multimodal special token IDs (overridden from config.json when available)
DEFAULT_VISION_START_TOKEN_ID = 248053
DEFAULT_VISION_END_TOKEN_ID = 248054
DEFAULT_IMAGE_TOKEN_ID = 248056

# Default visual budget: 640x384 -> 20x12 = 240 merged visual tokens (~1.5% of a 16K window)
DEFAULT_VISION_MIN_PIXELS = 65_536  # 256 x 256 (64 visual tokens)
DEFAULT_VISION_MAX_PIXELS = 245_760  # 640 x 384 (240 visual tokens)


# ---------------------------------------------------------------------------
# Zero-dependency macOS CoreGraphics + ImageIO RGB image decoder / resizer
# ---------------------------------------------------------------------------


class _CGPoint(Structure):
    _fields_ = [("x", c_double), ("y", c_double)]


class _CGSize(Structure):
    _fields_ = [("width", c_double), ("height", c_double)]


class _CGRect(Structure):
    _fields_ = [("origin", _CGPoint), ("size", _CGSize)]


_CG_LIBS: tuple[Any, Any, Any] | None = None


def _cg_libs() -> tuple[Any, Any, Any]:
    global _CG_LIBS
    if _CG_LIBS is not None:
        return _CG_LIBS
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
    imageio = ctypes.CDLL("/System/Library/Frameworks/ImageIO.framework/ImageIO")

    cf.CFURLCreateFromFileSystemRepresentation.argtypes = [c_void_p, c_char_p, c_long, c_bool]
    cf.CFURLCreateFromFileSystemRepresentation.restype = c_void_p
    cf.CFRelease.argtypes = [c_void_p]

    imageio.CGImageSourceCreateWithURL.argtypes = [c_void_p, c_void_p]
    imageio.CGImageSourceCreateWithURL.restype = c_void_p
    imageio.CGImageSourceCreateImageAtIndex.argtypes = [c_void_p, c_size_t, c_void_p]
    imageio.CGImageSourceCreateImageAtIndex.restype = c_void_p

    cg.CGImageGetWidth.argtypes = [c_void_p]
    cg.CGImageGetWidth.restype = c_size_t
    cg.CGImageGetHeight.argtypes = [c_void_p]
    cg.CGImageGetHeight.restype = c_size_t
    cg.CGColorSpaceCreateDeviceRGB.argtypes = []
    cg.CGColorSpaceCreateDeviceRGB.restype = c_void_p
    cg.CGBitmapContextCreate.argtypes = [c_void_p, c_size_t, c_size_t, c_size_t, c_size_t, c_void_p, c_uint32]
    cg.CGBitmapContextCreate.restype = c_void_p
    cg.CGContextSetInterpolationQuality.argtypes = [c_void_p, c_int]
    cg.CGContextDrawImage.argtypes = [c_void_p, _CGRect, c_void_p]

    _CG_LIBS = (cf, cg, imageio)
    return _CG_LIBS


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = DEFAULT_VISION_MIN_PIXELS,
    max_pixels: int = DEFAULT_VISION_MAX_PIXELS,
) -> tuple[int, int]:
    """Aspect-preserving resize matching Qwen2-VL / Qwen3.5 (`patch_size * merge_size` multiple)."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"Aspect ratio > 200 is not supported ({width}x{height})")

    effective_min = min(min_pixels, max_pixels)
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < effective_min:
        beta = math.sqrt(effective_min / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


def _resize_rgb_numpy(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinear resize for in-memory `(H, W, 3)` uint8 arrays (no external dependencies)."""
    in_h, in_w = rgb.shape[:2]
    if in_h == out_h and in_w == out_w:
        return rgb
    y = np.linspace(0.0, in_h - 1, out_h, dtype=np.float32)
    x = np.linspace(0.0, in_w - 1, out_w, dtype=np.float32)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (y - y0)[:, None, None]
    wx = (x - x0)[None, :, None]
    src = rgb.astype(np.float32)
    top = src[y0][:, x0] * (1.0 - wx) + src[y0][:, x1] * wx
    bot = src[y1][:, x0] * (1.0 - wx) + src[y1][:, x1] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def load_image_rgb(
    source: str | Path | np.ndarray,
    *,
    factor: int = 32,
    min_pixels: int = DEFAULT_VISION_MIN_PIXELS,
    max_pixels: int = DEFAULT_VISION_MAX_PIXELS,
) -> np.ndarray:
    """Load an image file (JPEG/PNG/etc.) or `(H, W, 3)` array and smart-resize to `(h_bar, w_bar, 3)` uint8."""
    if isinstance(source, np.ndarray):
        arr = source
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError(f"Expected (H, W, 3|4) image array, got shape {arr.shape}")
        rgb = np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
        h_bar, w_bar = smart_resize(
            rgb.shape[0], rgb.shape[1], factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
        )
        return _resize_rgb_numpy(rgb, h_bar, w_bar)

    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    cf, cg, imageio = _cg_libs()
    path_bytes = str(path).encode("utf-8")
    url = cf.CFURLCreateFromFileSystemRepresentation(None, path_bytes, len(path_bytes), False)
    if not url:
        raise RuntimeError(f"Failed to create CFURL for {path}")
    src = img = cs = ctx = None
    try:
        src = imageio.CGImageSourceCreateWithURL(url, None)
        if not src:
            raise RuntimeError(f"CGImageSource failed to open {path}")
        img = imageio.CGImageSourceCreateImageAtIndex(src, 0, None)
        if not img:
            raise RuntimeError(f"CGImageSource failed to decode image from {path}")
        orig_w = int(cg.CGImageGetWidth(img))
        orig_h = int(cg.CGImageGetHeight(img))
        out_h, out_w = smart_resize(
            orig_h, orig_w, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
        )
        buf = np.zeros((out_h, out_w, 4), dtype=np.uint8)
        cs = cg.CGColorSpaceCreateDeviceRGB()
        # kCGImageAlphaPremultipliedLast (1) -> R, G, B, A bytes in memory
        ctx = cg.CGBitmapContextCreate(buf.ctypes.data, out_w, out_h, 8, out_w * 4, cs, 1)
        if not ctx:
            raise RuntimeError("CGBitmapContextCreate failed")
        cg.CGContextSetInterpolationQuality(ctx, 3)  # kCGInterpolationHigh
        cg.CGContextDrawImage(ctx, _CGRect(_CGPoint(0.0, 0.0), _CGSize(float(out_w), float(out_h))), img)
        return np.ascontiguousarray(buf[:, :, :3])
    finally:
        for obj in (ctx, cs, img, src, url):
            if obj:
                cf.CFRelease(obj)


def estimate_visual_tokens(
    width: int,
    height: int,
    *,
    patch_size: int = 16,
    merge_size: int = 2,
    min_pixels: int = DEFAULT_VISION_MIN_PIXELS,
    max_pixels: int = DEFAULT_VISION_MAX_PIXELS,
) -> int:
    """Return the exact number of merged LLM visual tokens an image will occupy."""
    factor = patch_size * merge_size
    h_bar, w_bar = smart_resize(height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
    return (h_bar // factor) * (w_bar // factor)


def preprocess_image(
    source: str | Path | np.ndarray,
    *,
    patch_size: int = 16,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
    min_pixels: int = DEFAULT_VISION_MIN_PIXELS,
    max_pixels: int = DEFAULT_VISION_MAX_PIXELS,
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> tuple[mx.array, tuple[int, int, int]]:
    """Decode, resize, normalize, and pack an image into Qwen3.5 spatial-merge patches.

    Returns:
        patches: `mx.array` of shape `(grid_h * grid_w, temporal_patch_size, patch_size, patch_size, 3)`
            ready for MLX `nn.Conv3d` (`patch_embed.proj`).
        grid_thw: `(1, grid_h, grid_w)`.
    """
    factor = patch_size * merge_size
    rgb = load_image_rgb(source, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
    h, w, c = rgb.shape
    grid_h, grid_w = h // patch_size, w // patch_size

    mean = np.asarray(image_mean, dtype=np.float32)
    std = np.asarray(image_std, dtype=np.float32)
    norm = (rgb.astype(np.float32) / 255.0 - mean) / std  # (H, W, 3)

    # Spatial-merge block order: (gh//m, gw//m, m, m, patch_h, patch_w, C)
    blocks = norm.reshape(
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
        c,
    )
    blocks = blocks.transpose(0, 3, 1, 4, 2, 5, 6).reshape(grid_h * grid_w, patch_size, patch_size, c)
    # Repeat static image frame along temporal axis T=2 -> (N, T, pH, pW, C)
    patches = np.repeat(blocks[:, None, :, :, :], temporal_patch_size, axis=1)
    return mx.array(patches), (1, grid_h, grid_w)


# ---------------------------------------------------------------------------
# Qwen3.5 Vision Tower in native MLX
# ---------------------------------------------------------------------------


@dataclass
class Qwen35VisionConfig:
    depth: int = 24
    hidden_size: int = 1024
    intermediate_size: int = 4096
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    out_hidden_size: int = 2560
    num_position_embeddings: int = 2304
    rope_theta: float = 10000.0
    hidden_act: str = "gelu_pytorch_tanh"

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> "Qwen35VisionConfig":
        rope_params = cfg.get("rope_parameters") or {}
        return cls(
            depth=int(cfg.get("depth", 24)),
            hidden_size=int(cfg.get("hidden_size", 1024)),
            intermediate_size=int(cfg.get("intermediate_size", 4096)),
            num_heads=int(cfg.get("num_heads", 16)),
            in_channels=int(cfg.get("in_channels", 3)),
            patch_size=int(cfg.get("patch_size", 16)),
            spatial_merge_size=int(cfg.get("spatial_merge_size", 2)),
            temporal_patch_size=int(cfg.get("temporal_patch_size", 2)),
            out_hidden_size=int(cfg.get("out_hidden_size", 2560)),
            num_position_embeddings=int(cfg.get("num_position_embeddings", 2304)),
            rope_theta=float(rope_params.get("rope_theta", cfg.get("rope_theta", 10000.0))),
            hidden_act=str(cfg.get("hidden_act", "gelu_pytorch_tanh")),
        )


def _rotate_half(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _apply_vision_rope(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array) -> tuple[mx.array, mx.array]:
    orig_q, orig_k = q.dtype, k.dtype
    qf, kf = q.astype(mx.float32), k.astype(mx.float32)
    c = cos[:, None, :]
    s = sin[:, None, :]
    q_rot = (qf * c + _rotate_half(qf) * s).astype(orig_q)
    k_rot = (kf * c + _rotate_half(kf) * s).astype(orig_k)
    return q_rot, k_rot


class _VisionPatchEmbed(nn.Module):
    def __init__(self, cfg: Qwen35VisionConfig):
        super().__init__()
        kernel = (cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size)
        self.proj = nn.Conv3d(
            in_channels=cfg.in_channels,
            out_channels=cfg.hidden_size,
            kernel_size=kernel,
            stride=kernel,
            bias=True,
        )

    def __call__(self, patches: mx.array) -> mx.array:
        x = patches.astype(self.proj.weight.dtype)
        return self.proj(x).reshape(x.shape[0], -1)


class _VisionMLP(nn.Module):
    def __init__(self, cfg: Qwen35VisionConfig):
        super().__init__()
        self.linear_fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=True)
        self._approx = cfg.hidden_act == "gelu_pytorch_tanh"

    def __call__(self, x: mx.array) -> mx.array:
        h = self.linear_fc1(x)
        h = nn.gelu_approx(h) if self._approx else nn.gelu(h)
        return self.linear_fc2(h)


class _VisionAttention(nn.Module):
    def __init__(self, cfg: Qwen35VisionConfig):
        super().__init__()
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(cfg.hidden_size, cfg.hidden_size * 3, bias=True)
        self.proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=True)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        n = x.shape[0]
        qkv = self.qkv(x).reshape(n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q, k = _apply_vision_rope(q, k, cos, sin)
        # (1, num_heads, N, head_dim) for MLX fused SDPA (bidirectional, no causal mask)
        q = q.transpose(1, 0, 2)[None, ...]
        k = k.transpose(1, 0, 2)[None, ...]
        v = v.transpose(1, 0, 2)[None, ...]
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out[0].transpose(1, 0, 2).reshape(n, -1)
        return self.proj(out)


class _VisionBlock(nn.Module):
    def __init__(self, cfg: Qwen35VisionConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(cfg.hidden_size, eps=1e-6)
        self.attn = _VisionAttention(cfg)
        self.mlp = _VisionMLP(cfg)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class _VisionPatchMerger(nn.Module):
    def __init__(self, cfg: Qwen35VisionConfig):
        super().__init__()
        self.merged_dim = cfg.hidden_size * (cfg.spatial_merge_size**2)
        self.norm = nn.LayerNorm(cfg.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.merged_dim, self.merged_dim, bias=True)
        self.linear_fc2 = nn.Linear(self.merged_dim, cfg.out_hidden_size, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(x).reshape(-1, self.merged_dim)
        return self.linear_fc2(nn.gelu(self.linear_fc1(x)))


class Qwen35VisionTower(nn.Module):
    """Qwen3.5 Vision Encoder (ViT + 2D Axial RoPE + 2x2 PatchMerger) in native MLX."""

    def __init__(self, config: Qwen35VisionConfig):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.num_grid_per_side = int(round(config.num_position_embeddings**0.5))

        self.patch_embed = _VisionPatchEmbed(config)
        self.pos_embed = nn.Embedding(config.num_position_embeddings, config.hidden_size)
        self.blocks = [_VisionBlock(config) for _ in range(config.depth)]
        self.merger = _VisionPatchMerger(config)

        # Precompute axial 2D RoPE inverse frequencies (head_dim // 2 spatial dim)
        head_dim = config.hidden_size // config.num_heads
        spatial_dim = head_dim // 2
        self._inv_freq = np.asarray(
            1.0 / (config.rope_theta ** (np.arange(0, spatial_dim, 2, dtype=np.float32) / spatial_dim)),
            dtype=np.float32,
        )

    def _block_coords(self, grid_h: int, grid_w: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (rows, cols) in spatial-merge block order."""
        m = self.spatial_merge_size
        rows = np.arange(grid_h, dtype=np.int32)[:, None]
        cols = np.arange(grid_w, dtype=np.int32)[None, :]
        r_grid = np.broadcast_to(rows, (grid_h, grid_w))
        c_grid = np.broadcast_to(cols, (grid_h, grid_w))
        shape = (grid_h // m, m, grid_w // m, m)
        r_ord = r_grid.reshape(shape).transpose(0, 2, 1, 3).reshape(-1)
        c_ord = c_grid.reshape(shape).transpose(0, 2, 1, 3).reshape(-1)
        return r_ord, c_ord

    def _bilinear_pos_embed(self, rows: np.ndarray, cols: np.ndarray, grid_h: int, grid_w: int) -> mx.array:
        """Exact `align_corners=True` bilinear interpolation of the square `pos_embed` table."""
        side = self.num_grid_per_side
        src_h = rows.astype(np.float32) * (side - 1) / max(grid_h - 1, 1)
        src_w = cols.astype(np.float32) * (side - 1) / max(grid_w - 1, 1)

        h0 = np.floor(src_h).astype(np.int32)
        w0 = np.floor(src_w).astype(np.int32)
        h1 = np.minimum(h0 + 1, side - 1)
        w1 = np.minimum(w0 + 1, side - 1)
        dh = src_h - h0
        dw = src_w - w0

        idx00 = mx.array(h0 * side + w0)
        idx01 = mx.array(h0 * side + w1)
        idx10 = mx.array(h1 * side + w0)
        idx11 = mx.array(h1 * side + w1)

        w00 = mx.array(((1.0 - dh) * (1.0 - dw))[:, None])
        w01 = mx.array(((1.0 - dh) * dw)[:, None])
        w10 = mx.array((dh * (1.0 - dw))[:, None])
        w11 = mx.array((dh * dw)[:, None])

        pe = (
            self.pos_embed(idx00).astype(mx.float32) * w00
            + self.pos_embed(idx01).astype(mx.float32) * w01
            + self.pos_embed(idx10).astype(mx.float32) * w10
            + self.pos_embed(idx11).astype(mx.float32) * w11
        )
        return pe

    def _rotary_cos_sin(self, rows: np.ndarray, cols: np.ndarray) -> tuple[mx.array, mx.array]:
        freq_h = rows.astype(np.float32)[:, None] * self._inv_freq[None, :]
        freq_w = cols.astype(np.float32)[:, None] * self._inv_freq[None, :]
        freq_hw = np.concatenate([freq_h, freq_w], axis=-1)
        angles = np.concatenate([freq_hw, freq_hw], axis=-1)
        return mx.array(np.cos(angles)), mx.array(np.sin(angles))

    def __call__(self, patches: mx.array, grid_thw: tuple[int, int, int]) -> mx.array:
        """Encode one image's spatial-merge patches `(N, T, pH, pW, 3)` -> `(N // m^2, out_hidden_size)`."""
        t, grid_h, grid_w = grid_thw
        rows, cols = self._block_coords(grid_h, grid_w)
        if t > 1:
            rows = np.tile(rows, t)
            cols = np.tile(cols, t)

        x = self.patch_embed(patches)
        pos = self._bilinear_pos_embed(rows, cols, grid_h, grid_w).astype(x.dtype)
        x = x + pos
        cos, sin = self._rotary_cos_sin(rows, cols)

        for blk in self.blocks:
            x = blk(x, cos, sin)
        return self.merger(x)

    def encode_image(
        self,
        source: str | Path | np.ndarray,
        *,
        min_pixels: int = DEFAULT_VISION_MIN_PIXELS,
        max_pixels: int = DEFAULT_VISION_MAX_PIXELS,
    ) -> mx.array:
        """End-to-end encode a file path or RGB numpy array into `(num_visual_tokens, out_hidden_size)`."""
        patches, grid_thw = preprocess_image(
            source,
            patch_size=self.patch_size,
            merge_size=self.spatial_merge_size,
            temporal_patch_size=self.temporal_patch_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        embeds = self(patches, grid_thw)
        mx.eval(embeds)
        return embeds


# ---------------------------------------------------------------------------
# Weight loading from local HuggingFace snapshot (zero extra downloads)
# ---------------------------------------------------------------------------


def resolve_model_dir(repo_or_path: str | Path) -> Path:
    """Resolve a local path or HuggingFace repo ID to its local snapshot directory."""
    p = Path(repo_or_path).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(repo_or_path)))


def load_vision_tower(repo_or_path: str | Path) -> tuple[Qwen35VisionTower, dict[str, int]]:
    """Load `vision_tower.*` weights directly from a Qwen3.5 MLX snapshot directory.

    Returns `(vision_tower, token_ids)` where `token_ids` contains
    `vision_start_token_id`, `vision_end_token_id`, and `image_token_id`.
    """
    model_dir = resolve_model_dir(repo_or_path)
    config_path = model_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in {model_dir}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if "vision_config" not in cfg:
        raise ValueError(f"Model at {model_dir} has no 'vision_config' in config.json")

    vcfg = Qwen35VisionConfig.from_dict(cfg["vision_config"])
    tower = Qwen35VisionTower(vcfg)

    weights: list[tuple[str, mx.array]] = []
    for sf in sorted(model_dir.glob("*.safetensors")):
        # Peek header first so we skip shards with zero vision tensors without mmap overhead
        with sf.open("rb") as f:
            hlen = int.from_bytes(f.read(8), "little")
            hdr = json.loads(f.read(hlen))
        has_vision = any(
            k.startswith("vision_tower.") or k.startswith("model.visual.")
            for k in hdr
            if k != "__metadata__"
        )
        if not has_vision:
            continue
        shard = mx.load(str(sf))
        for k, v in shard.items():
            if k.startswith("vision_tower."):
                weights.append((k[len("vision_tower.") :], v))
            elif k.startswith("model.visual."):
                weights.append((k[len("model.visual.") :], v))

    if not weights:
        raise ValueError(f"No vision_tower weights found in safetensors under {model_dir}")

    tower.load_weights(weights, strict=True)
    tower.eval()
    mx.eval(tower.parameters())

    token_ids = {
        "vision_start_token_id": int(cfg.get("vision_start_token_id", DEFAULT_VISION_START_TOKEN_ID)),
        "vision_end_token_id": int(cfg.get("vision_end_token_id", DEFAULT_VISION_END_TOKEN_ID)),
        "image_token_id": int(cfg.get("image_token_id", DEFAULT_IMAGE_TOKEN_ID)),
    }
    return tower, token_ids
