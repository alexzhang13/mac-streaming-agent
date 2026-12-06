#!/usr/bin/env bash
# Shared launcher for the TinyJarvis run scripts. Not meant to be run directly --
# use scripts/run-adaptive.sh or scripts/run-full-blast.sh.
#
# Builds the HUD if it is missing, checks the model is cached and the Mac has room,
# then starts the agent with debug and the HUD on. Every argument is passed through,
# so `run-adaptive.sh --duration 300 --think-interval 20` works.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

HUD_BIN="ui/TinyJarvisHUD/.build/release/TinyJarvisHUD"
MODEL="mlx-community/Qwen3.5-4B-MLX-4bit"
MODEL_CACHE="$HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.5-4B-MLX-4bit"

bold() { printf '\033[1m%s\033[0m\n' "$1"; }
warn() { printf '\033[33m%s\033[0m\n' "$1" >&2; }
die()  { printf '\033[31m%s\033[0m\n' "$1" >&2; exit 1; }

command -v uv >/dev/null 2>&1 || die "uv is not installed. See https://docs.astral.sh/uv/"

# 1. The HUD. Built once, then reused.
if [ ! -x "$HUD_BIN" ]; then
  if command -v swift >/dev/null 2>&1; then
    bold "Building the HUD (one time, ~30s)..."
    swift build -c release --package-path ui/TinyJarvisHUD
  else
    die "The HUD is not built and swift was not found. Install the Xcode command line tools, or drop --launch-hud."
  fi
fi

# 2. The model. 4-bit Qwen3.5-4B, about 2.5 GB.
if [ ! -d "$MODEL_CACHE" ]; then
  warn "The model is not in the Hugging Face cache."
  warn "Fetching it now (~2.5 GB, one time). Ctrl+C to cancel."
  uv run hf download "$MODEL"
fi

# 3. Room to run. The 4B at 4-bit sits around 3.0-3.6 GB resident, on top of
#    whatever is already open. This warns; it never refuses.
FREE_PCT=""
SWAP_USED=""
if [ "${TINYJARVIS_SKIP_MEM_CHECK:-0}" != "1" ]; then
  FREE_PCT="$(memory_pressure 2>/dev/null | sed -n 's/.*free percentage: \([0-9]*\)%.*/\1/p' | tail -1)"
  SWAP_USED="$(sysctl -n vm.swapusage 2>/dev/null | sed -n 's/.*used = \([0-9.]*\)M.*/\1/p')"
fi
if [ -n "${FREE_PCT:-}" ] && [ "$FREE_PCT" -lt 25 ]; then
  warn "Only ${FREE_PCT}% of memory is free and the model needs ~3.5 GB."
  if [ "${TINYJARVIS_NO_POLICY:-0}" = "1" ]; then
    warn "This run has the adaptive policy OFF, so the agent will NOT trim its KV cache"
    warn "or unload under pressure. On a tight machine that can push the Mac into swap."
    warn "Use scripts/run-adaptive.sh instead, or close some apps first."
  fi
  [ -n "${SWAP_USED:-}" ] && warn "Swap in use: ${SWAP_USED} MB."
  # Only block on an answer when there is someone to answer. Piped or in CI, say the
  # warning and carry on rather than stopping a run nobody can confirm.
  if [ -t 0 ]; then
    printf 'Continue anyway? [y/N] '
    read -r reply || reply=""
    case "$reply" in [yY]*) ;; *) die "Stopped." ;; esac
  else
    warn "Not a terminal, continuing anyway. Set TINYJARVIS_SKIP_MEM_CHECK=1 to silence this."
  fi
fi

bold "$LAUNCH_LABEL"
echo "  model      $MODEL"
echo "  memory     ~/.tinyjarvis/memory      state  ~/.tinyjarvis"
echo "  trace      ~/.tinyjarvis/trace.jsonl (debug on)"
echo "  ask it     uv run python -m core.agent --ask \"what am I working on?\""
echo "  stop       Ctrl+C"
echo

# Cadence comes from the agent's own defaults now (immediate turns, 5 s live update target).
# THINK_INTERVAL / NOTIFY_INTERVAL override them here, and any flags you pass come last,
# so `run-adaptive.sh --think-interval 5` wins over both.
exec env HF_HUB_OFFLINE=1 uv run python -m core.agent \
  --debug \
  --with-llm \
  --launch-hud \
  --model "$MODEL" \
  ${THINK_INTERVAL:+--think-interval "$THINK_INTERVAL"} \
  ${NOTIFY_INTERVAL:+--notify-interval "$NOTIFY_INTERVAL"} \
  ${EXTRA_FLAGS:-} \
  "$@"
