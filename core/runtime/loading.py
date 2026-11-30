"""Two ways to get a model from the Hugging Face Hub into memory.

download   fetch every file to the local Hugging Face cache, then load from disk
chunked    stream the weights a small chunk at a time, straight into RAM

Both return (model, tokenizer). `progress(done, total)` reports bytes, where supported.
"""

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx_lm
import numpy as np
from huggingface_hub import HfFileSystem, snapshot_download
from mlx.utils import tree_flatten
from mlx_lm.utils import DEFAULT_ALLOW_PATTERNS, _get_classes, infer_quant_config, load_config, load_tokenizer

DEFAULT_MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"
BUFFER_CACHE_BYTES = 256 << 20

DTYPES = {
    "BOOL": mx.bool_, "U8": mx.uint8, "I8": mx.int8, "U16": mx.uint16, "I16": mx.int16,
    "U32": mx.uint32, "I32": mx.int32, "U64": mx.uint64, "I64": mx.int64,
    "F16": mx.float16, "BF16": mx.bfloat16, "F32": mx.float32, "F64": mx.float64,
}  # fmt: skip


def load_model(repo: str, loader: str = "download", progress=None, *, with_vision: bool = False):
    # MLX keeps freed buffers for reuse, by default without a useful limit. Measured on
    # Qwen3.5-4B, that grew the process from 2.7 GB to over 12 GB within 12,000 tokens.
    mx.set_cache_limit(BUFFER_CACHE_BYTES)
    model, tokenizer = LOADERS[loader](repo, progress)
    if with_vision:
        from core.runtime.vision import load_vision_tower

        tower, token_ids = load_vision_tower(repo)
        model.vision_tower = tower
        model.vision_token_ids = token_ids
    return model, tokenizer


def load_download(repo, progress=None):
    """Download the whole model to disk, then load it."""
    return mlx_lm.load(repo)


def load_chunked(repo, progress=None, chunk_bytes=16 << 20):
    """Stream the weights into RAM chunk by chunk. Only the config and tokenizer touch disk."""
    small_files = [p for p in DEFAULT_ALLOW_PATTERNS if "safetensors" not in p]
    path = Path(snapshot_download(repo, allow_patterns=small_files))
    config = load_config(path)

    fs = HfFileSystem()
    files = [fs.open(p, "rb", cache_type="none") for p in sorted(fs.glob(f"{repo}/model*.safetensors"))]
    headers = [read_header(f) for f in files]

    model, wanted = build_skeleton(config, {k: v for _, tensors in headers for k, v in tensors.items()})
    missing = dict(tree_flatten(model.parameters()))
    total = sum(e - s for _, tensors in headers for k, (s, e) in _offsets(tensors) if k in wanted)
    done = 0
    for f, (base, tensors) in zip(files, headers):
        for name, array, fetched in stream_tensors(f, base, tensors, wanted, chunk_bytes):
            param = wanted[name]
            if param not in missing or missing.pop(param).shape != array.shape:
                raise ValueError(f"{name} does not fit the model as {param}")
            model.load_weights([(param, array)], strict=False)
            done += fetched
            if progress:
                progress(min(done, total), total)
    if missing:
        raise ValueError(f"No weights for {len(missing)} parameters, such as {next(iter(missing))}")

    return model, load_tokenizer(path, eos_token_ids=config.get("eos_token_id"))


def read_header(f):
    """A safetensors file is an 8-byte header length, a JSON table of tensors, then their bytes."""
    size = int.from_bytes(f.read(8), "little")
    tensors = json.loads(f.read(size))
    tensors.pop("__metadata__", None)
    return 8 + size, tensors


def build_skeleton(config, tensors):
    """Build the model around placeholder weights, which are lazy and take no memory.

    Returns the model and a map from each tensor the model uses to its parameter name.
    """
    model_class, args_class = _get_classes(config)
    model = model_class(args_class.from_dict(config))
    blank = {name: mx.zeros(t["shape"], DTYPES[t["dtype"]]) for name, t in tensors.items()}
    params = model.sanitize(dict(blank)) if hasattr(model, "sanitize") else blank

    if (quantization := config.get("quantization")) is not None:

        def predicate(path, module):
            if path in quantization:
                return quantization[path]
            if not hasattr(module, "to_quantized") or f"{path}.scales" not in params:
                return False
            return infer_quant_config(path, module, params)

        nn.quantize(
            model,
            group_size=quantization["group_size"],
            bits=quantization["bits"],
            mode=quantization.get("mode", "affine"),
            class_predicate=predicate,
        )
    model.eval()

    param_of = {id(array): name for name, array in params.items()}
    return model, {name: param_of[id(array)] for name, array in blank.items() if id(array) in param_of}


def stream_tensors(f, base, tensors, wanted, chunk_bytes):
    """Read the wanted tensors from file-like `f` in reads of at most `chunk_bytes`.

    Yields (name, array, bytes fetched since the last yield).
    """
    buffer, at, fetched = bytearray(), 0, 0  # buffer holds the file's bytes [at, at + len(buffer))
    for name, (start, end) in _offsets(tensors):
        if name not in wanted:
            continue
        start, end = base + start, base + end
        if start >= at + len(buffer):
            buffer, at = bytearray(), start  # jump over bytes no wanted tensor needs
        else:
            del buffer[: start - at]
            at = start
        while at + len(buffer) < end:
            f.seek(at + len(buffer))
            chunk = f.read(chunk_bytes)
            if not chunk:
                raise EOFError(f"The file ended inside {name}")
            buffer += chunk
            fetched += len(chunk)
        t = tensors[name]
        raw = mx.array(np.frombuffer(buffer, np.uint8, count=end - start))
        array = raw.view(DTYPES[t["dtype"]]).reshape(t["shape"])
        mx.eval(array)
        yield name, array, fetched
        fetched = 0


def _offsets(tensors):
    """(name, (start, end)) for each tensor, in file order."""
    return sorted(((k, tuple(v["data_offsets"])) for k, v in tensors.items()), key=lambda kv: kv[1])


LOADERS = {"download": load_download, "chunked": load_chunked}
