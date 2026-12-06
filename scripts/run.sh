#!/usr/bin/env bash
# Default live TinyJarvis: S0, immediate new-observation turns, ~5 s screen updates.
set -euo pipefail
export LAUNCH_LABEL="TinyJarvis -- live updates (policy OFF)"
export TINYJARVIS_NO_POLICY=1
export EXTRA_FLAGS=""
exec "$(dirname "${BASH_SOURCE[0]}")/_launch.sh" "$@"
