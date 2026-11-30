"""Text to vectors, for the dense half of retrieval.

There is no embedding model in the project yet. These two need no download:

- `TokenEmbedder` averages the loaded LLM's own input embeddings over a text's tokens. It costs
  one table lookup, adds no memory, and only works while the model is loaded.
- `HashEmbedder` hashes words and letter triples into a fixed vector. It needs no model, so the
  tests and the dry run use it. It matches spellings, not meanings.

An embedder is a callable from a list of texts to an (n, dim) float32 array of unit vectors,
with a `name` that identifies the vectors it produces.
"""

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
    """The mean of the LLM's token embeddings, projected down to `DIM` numbers."""

    max_tokens = 512

    def __init__(self, model, tokenizer, tag: str):
        import mlx.core as mx

        self.mx, self.tokenizer = mx, tokenizer
        self.table = model.language_model.model.embed_tokens
        width = self.table(mx.array([0])).shape[-1]
        # A fixed random projection keeps distances roughly and makes a vector 1 KB instead of 10.
        self.projection = mx.random.normal((width, DIM), key=mx.random.key(0)) / (DIM**0.5)
        self.name = f"tokens-{tag}-{DIM}"

    def __call__(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            ids = self.tokenizer.encode(text, add_special_tokens=False)[: self.max_tokens] or [0]
            mean = self.table(self.mx.array(ids)).astype(self.mx.float32).mean(axis=0)
            rows.append(mean @ self.projection)
        return _unit(np.array(self.mx.stack(rows)))
