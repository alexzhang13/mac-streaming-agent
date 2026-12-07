#!/usr/bin/env bash
# Section 3: six long-horizon benchmarks x five agents (Table 1). One fresh process per cell.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=experiments/s3_long_horizon/raw
args() {
  case "$1" in
    emem|proagent) echo "--max-tasks 200" ;;
    oolong) echo "--oolong-lengths 32768,65536 --q-per-unit 6" ;;
    mteval) echo "--gap 3000" ;;
    mab) echo "--q-per-unit 15" ;;
    tau2) echo "--tau2-per-session 10 --gap 3000" ;;
  esac
}
for bench in emem proagent oolong mteval mab tau2; do
  for cond in react_unbounded full_unbounded kv_only no_repl full; do
    [ -f "$OUT/$bench/$cond/$bench.json" ] && continue
    uv run python -m benchmark.long_horizon.run_suite --bench "$bench" --ablation "$cond" \
      $(args "$bench") --out-dir "$OUT/$bench/$cond"
  done
done
uv run python experiments/s3_long_horizon/summarize.py
