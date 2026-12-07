"""Text to vectors, for the dense half of retrieval."""

import re
import zlib

import numpy as np

DIM = 256


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-9)).astype(np.float32)


class HashEmbedder:
    name = f"hash-{DIM}"

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                padded = f" {word} "
                for piece in [word] + [padded[i : i + 3] for i in range(len(padded) - 2)]:
                    h = zlib.crc32(piece.encode())
                    out[row, h % DIM] += 1.0 if h & 0x80000000 else -1.0
        return _unit(out)


class TokenEmbedder:

    max_tokens = 512

    def __init__(self, model, tokenizer, tag: str):
        import mlx.core as mx

        self.mx, self.tokenizer = mx, tokenizer
        self.table = model.language_model.model.embed_tokens
        width = self.table(mx.array([0])).shape[-1]
        self.projection = mx.random.normal((width, DIM), key=mx.random.key(0)) / (DIM**0.5)
        self.name = f"tokens-{tag}-{DIM}"

    def __call__(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            ids = self.tokenizer.encode(text, add_special_tokens=False)[: self.max_tokens] or [0]
            mean = self.table(self.mx.array(ids)).astype(self.mx.float32).mean(axis=0)
            rows.append(mean @ self.projection)
        return _unit(np.array(self.mx.stack(rows)))
