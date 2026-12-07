#!/usr/bin/env bash
# Reproduce every experiment, table and figure in the paper.
#
#   ./run_all_experiments.sh            setup, all experiments, then tables and figures
#   ./run_all_experiments.sh --plots    only regenerate tables and figures from the committed results/
#
# Needs an Apple Silicon Mac with uv. Section 4 takes about 7 hours and must run on AC power with
# other apps closed. Each experiment skips runs whose output already exists, so the script can be
# restarted after an interruption. For the llama.cpp baseline in Section 3.3, set LLAMA_BENCH and GGUF.
set -euo pipefail
cd "$(dirname "$0")"

plots() {
  uv run python experiments/s3_long_horizon/plot.py      # Table 1
  uv run python experiments/s3_metal_kernels/plot.py     # Section 3.3 / Appendix D figure
  uv run python experiments/s4_backoff_policy/plot.py    # Figures 2 and 4, Tables 3 and 5
}

if [ "${1:-}" = "--plots" ]; then
  plots
  exit 0
fi

# Setup: environment, model weights (~2.5 GB), benchmark data, unit tests
uv sync
uv run hf download mlx-community/Qwen3.5-4B-MLX-4bit
uv run python -m benchmark.fetch_data
uv run pytest -q

experiments/s3_long_horizon/run.sh     # Section 3 / Appendix A: six benchmarks x five agents
experiments/s3_metal_kernels/run.sh    # Section 3.3 / Appendix D: decode speed over a 131K-token stream
experiments/s4_backoff_policy/run.sh   # Section 4 / Appendix B: factorial and scripted session

plots
