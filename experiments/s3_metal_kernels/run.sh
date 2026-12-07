#!/usr/bin/env bash
# Section 3.3 / Appendix D: decode speed over a 131K-token stream, one KV configuration per process.
# llama.cpp runs only if LLAMA_BENCH (llama-bench, build 5b1ba66) and GGUF (Qwen3.5-4B-Q4_K_M) are set.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=experiments/s3_metal_kernels/results
for cfg in ring_q8 ring_q8_stock stock_bf16 stock_q8; do
  HF_HUB_OFFLINE=1 uv run python -m benchmark.long_horizon.profile_context --config "$cfg" --out-dir "$OUT"
done
if [ -n "${LLAMA_BENCH:-}" ] && [ -n "${GGUF:-}" ]; then
  experiments/s3_metal_kernels/e2e_llamacpp.sh "$LLAMA_BENCH" "$GGUF" "$OUT/llamacpp_16k.jsonl"
  experiments/s3_metal_kernels/llamacpp_long_context.sh "$LLAMA_BENCH" "$GGUF" "$OUT/llamacpp_long.jsonl"
  cat "$OUT/llamacpp_16k.jsonl" "$OUT/llamacpp_long.jsonl" > "$OUT/llamacpp.jsonl"
fi
