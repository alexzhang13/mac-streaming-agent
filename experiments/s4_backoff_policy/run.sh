#!/usr/bin/env bash
# Section 4 / Appendix B: the factorial (Figure 2, Table 4) and the scripted session (Figure 4, Table 3).
# About 7 hours on an M5 MacBook Pro on AC power. Close other apps first.
set -euo pipefail
cd "$(dirname "$0")/../.."
RAW=experiments/s4_backoff_policy/raw
SQLITE=$RAW/sqlite-amalgamation-3500400/sqlite3.c
if [ ! -f "$SQLITE" ]; then
  mkdir -p "$RAW"
  curl -sL -o "$RAW/sqlite.zip" https://www.sqlite.org/2025/sqlite-amalgamation-3500400.zip
  unzip -q -o "$RAW/sqlite.zip" -d "$RAW"
fi
[ -f "$RAW/factorial/events.jsonl" ] || uv run python benchmark/systems/run.py factorial \
  --out "$RAW/factorial" --reps 5 --seed 1 --sqlite-src "$SQLITE"
[ -f "$RAW/session/events.jsonl" ] || uv run python benchmark/systems/run.py session \
  --out "$RAW/session" --reps 3 --seed 2 --sqlite-src "$SQLITE" \
  --script idle:45,frames:60,idle:30,build:60,stream:45,idle:45 \
  --modes none,monitor_only,unthrottled,adaptive,oracle,react,react_adaptive,adaptive_v1,adaptive_no_thermal,adaptive_no_hysteresis
uv run python experiments/s4_backoff_policy/summarize.py
