"""A randomly initialised model with Qwen3.5's layer types, and the real tokenizer.

It writes nonsense, which is enough to exercise the stream, the cache and the files around
them without loading the 4B. About 100 MB.
"""

import glob
import os
from pathlib import Path

TOKENIZER = "~/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit/snapshots/*"


def tiny_llm():
    """(model, tokenizer), or None when the tokenizer is not in the Hugging Face cache."""
    snapshots = glob.glob(os.path.expanduser(TOKENIZER))
    if not snapshots:
        return None
    import mlx.core as mx
    from mlx_lm.models import qwen3_5
    from mlx_lm.tokenizer_utils import load as load_tokenizer

    tokenizer = load_tokenizer(Path(snapshots[0]))
    text = dict(
        model_type="qwen3_5_text", vocab_size=248320, hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, full_attention_interval=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8,
    )  # fmt: skip
    mx.random.seed(0)
    model = qwen3_5.Model(qwen3_5.ModelArgs(model_type="qwen3_5", text_config=text))
    mx.eval(model.parameters())
    return model, tokenizer
