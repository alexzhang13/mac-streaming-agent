#!/usr/bin/env bash
# Matched llama.cpp end-to-end runs for the M5 paper comparison (same model family/quant class, same
# context depth 16384, ingest 1024 tokens in micro-batches of L, flash attention on, all layers on GPU).
# Usage: experiments/m5_kernels/e2e_llamacpp.sh <llama-bench> <model.gguf> <out.jsonl>
set -euo pipefail
BENCH="$1"; GGUF="$2"; OUT="$3"
: > "$OUT"
for kv in f16 q8_0 q4_0; do
  for L in 16 64 256; do
    "$BENCH" -m "$GGUF" -ngl 99 -fa 1 -ctk "$kv" -ctv "$kv" -d 16384 -p 1024 -n 0 -b "$L" -ub "$L" -r 3 -o jsonl >> "$OUT"
  done
  "$BENCH" -m "$GGUF" -ngl 99 -fa 1 -ctk "$kv" -ctv "$kv" -d 16384 -p 0 -n 128 -r 3 -o jsonl >> "$OUT"
done
