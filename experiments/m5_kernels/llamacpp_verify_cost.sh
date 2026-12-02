#!/usr/bin/env bash
# llama.cpp cost of one forward over L tokens at depth 16384 (q8_0 KV, flash attention, all layers on GPU):
# the verify cost of an (L-1)-token draft. Pairs with verify_cost.py. Usage: <llama-bench> <model.gguf> <out.jsonl>
set -euo pipefail
BENCH="$1"; GGUF="$2"; OUT="$3"; : > "$OUT"
"$BENCH" -m "$GGUF" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -d 16384 -p 0 -n 32 -r 3 -o jsonl >> "$OUT"
for L in 2 4 8 16 32 64; do
  "$BENCH" -m "$GGUF" -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -d 16384 -p "$L" -n 0 -b "$L" -ub "$L" -r 5 -o jsonl >> "$OUT"
done
