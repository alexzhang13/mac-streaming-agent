# TinyJarvis

An always-on, fully local agent for Apple Silicon Macs. A 4-bit Qwen3.5-4B watches the screen, keeps notes, and sends a notification when it has something useful. It runs on spare compute: a 16K-token StreamingLLM window keeps memory flat, custom Metal kernels keep decoding at 41 tok/s, and a backoff policy pauses it when your own apps need the machine. Nothing leaves the Mac.

![TinyJarvis in debug mode](assets/demo.png)

## Setup

Needs an Apple Silicon Mac (an M5 for the paper's numbers), the Xcode command line tools, and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/alexzhang13/mac-streaming-agent && cd mac-streaming-agent
uv sync                                               # Python 3.14+, mlx-lm
uv run hf download mlx-community/Qwen3.5-4B-MLX-4bit  # ~2.5 GB, once
uv run pytest -q                                      # no model loaded
```

Grant your terminal **Screen Recording** (required) and **Accessibility** (optional) in System Settings → Privacy & Security, then restart it.

## Demo

```bash
./run.sh                      # debug mode + HUD; Ctrl+C to stop
./run.sh --adaptive-policy    # with the backoff policy on
uv run python -m tinyjarvis --ask "what am I working on?"   # from a second terminal
```

The debug panel (top left) shows the policy's state and the machine's load; notifications appear top right. Every event is logged to `~/.tinyjarvis/trace.jsonl`.

## Reproducing the paper

```bash
./run_all_experiments.sh          # setup, every experiment, then every table and figure
./run_all_experiments.sh --plots  # only the tables and figures, from the committed results
```

| Paper | Folder |
|---|---|
| §3, Table 1, Appendix A | [`experiments/s3_long_horizon`](experiments/s3_long_horizon) |
| §3.3, Appendix D | [`experiments/s3_metal_kernels`](experiments/s3_metal_kernels) |
| §4, Figures 2 and 4, Tables 3 and 5 | [`experiments/s4_backoff_policy`](experiments/s4_backoff_policy) |

The ring-attention kernels were written with [Kernel Design Agents (KDA)](https://github.com/NVlabs/kda) and the [Metal Shading Language specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf).

## Layout

```
tinyjarvis/   the agent: StreamingLLM harness and Metal kernels, screen sensing, policy, memory, HUD
benchmark/    long-horizon benchmarks, the systems harness, dataset download
experiments/  one folder per paper section: run.sh, summarize.py, plot.py, results/
```
