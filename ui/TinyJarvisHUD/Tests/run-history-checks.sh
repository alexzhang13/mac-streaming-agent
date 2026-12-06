#!/bin/bash
set -euo pipefail
hud_root="$(cd "$(dirname "$0")/.." && pwd)"
history_test_dir="$(mktemp -d)"
trap 'rm -rf "$history_test_dir"' EXIT
swiftc -swift-version 5 -parse-as-library \
  "$hud_root/Sources/TinyJarvisHUD/HudState.swift" \
  "$hud_root/Sources/TinyJarvisHUD/MetricHistory.swift" \
  "$hud_root/Tests/MetricHistoryChecks.swift" -o "$history_test_dir/history-checks"
"$history_test_dir/history-checks"
