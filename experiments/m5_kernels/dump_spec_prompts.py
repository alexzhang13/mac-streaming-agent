"""Write the exact token-id prompts of bench_spec_decode.py (context turn + task turn + assistant opener)
so llama-server can be given the identical token sequence (the GGUF uses the same Qwen3.5 vocabulary).
Loads the tokenizer only (no model weights)."""
import json
from pathlib import Path
from mlx_lm.utils import load_tokenizer
from huggingface_hub import snapshot_download

tok = load_tokenizer(Path(snapshot_download("mlx-community/Qwen3.5-4B-MLX-4bit", allow_patterns=["*.json", "*.jinja"])))
SYSTEM = "You are a helpful background assistant that keeps notes for the user."
src = Path("core/harness/fused_decode.py").read_text()
ctx = "\n\n".join(p.read_text() for p in sorted(Path("wiki/experiments").glob("*.md")))
ids = tok.encode(ctx)[:10000]
context_text = tok.decode(ids) + "\n\nHere is a source file the user is editing:\n```python\n" + src + "\n```"
src_bench = Path("experiments/m5_kernels/bench_spec_decode.py").read_text()
ns = {}
exec(src_bench[src_bench.index("TASKS = {"): src_bench.index("}\n", src_bench.index("TASKS = {")) + 2], ns)
out = {}
for name, task in ns["TASKS"].items():
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": context_text.strip()}, {"role": "user", "content": task.strip()}]
    out[name] = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
Path("experiments/m5_kernels/results/spec_prompts.json").write_text(json.dumps(out))
print({k: len(v) for k, v in out.items()})
