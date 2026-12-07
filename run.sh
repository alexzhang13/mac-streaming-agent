#!/usr/bin/env bash
# TinyJarvis demo: the agent watches your screen in debug mode, with the HUD. Ctrl+C to stop.
set -euo pipefail
cd "$(dirname "$0")"
MODEL=mlx-community/Qwen3.5-4B-MLX-4bit
uv sync -q
for pkg in tinyjarvis/hud tinyjarvis/env/native/MacObserver; do
  ls "$pkg"/.build/release/* >/dev/null 2>&1 || swift build -c release --package-path "$pkg"
done
[ -d "$HOME/.cache/huggingface/hub/models--${MODEL//\//--}" ] || uv run hf download "$MODEL"
HF_HUB_OFFLINE=1 exec uv run python -m tinyjarvis --debug --with-llm --launch-hud --model "$MODEL" "$@"
