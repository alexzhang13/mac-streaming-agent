#!/usr/bin/env bash
# llama.cpp at long stream depths (the agent's regime): ingest of one 256-token chunk and decode, after
# `depth` tokens are already in the (growing, full-attention) KV cache. Flash attention on, all layers on GPU.
# Usage: <llama-bench> <model.gguf> <out.jsonl>
set -euo pipefail
BENCH="$1"; GGUF="$2"; OUT="$3"; : > "$OUT"
for cfg in "q8_0 32768" "q8_0 65536" "q8_0 131072" "f16 131072"; do
  set -- $cfg
  "$BENCH" -m "$GGUF" -ngl 99 -fa 1 -ctk "$1" -ctv "$1" -d "$2" -p 256 -n 64 -b 256 -ub 256 -r 2 -o jsonl >> "$OUT"
done
