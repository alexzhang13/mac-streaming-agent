# §3.3 Metal kernels (Appendix D)

Decode speed over one 131K-token stream of real desktop text, one KV configuration per process.

```bash
./run.sh                 # set LLAMA_BENCH and GGUF to also run llama.cpp
uv run python plot.py    # results/ -> fig_long_stream.pdf, numbers.json
```

![decode speed](fig_long_stream.png)

| tok/s | 3K | 12K | 19K | 131K |
|---|---|---|---|---|
| 16K window, our kernels | 45.1 | 42.2 | 40.9 | 41.0 |
| 16K window, stock MLX attention | 30.4 | 14.9 | 12.8 | 12.6 |
| mlx-lm, full context (bf16) | 44.1 | 40.0 | 37.7 | 14.7 |
| llama.cpp, full context (q8, 16K / 128K) | | 35.0 | | 15.0 |

The kernels were written with [Kernel Design Agents](https://github.com/NVlabs/kda) and the [Metal Shading Language specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf); they live in `tinyjarvis/harness/ring_attention.py`.
