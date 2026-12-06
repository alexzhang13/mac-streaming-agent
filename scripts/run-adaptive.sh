#!/usr/bin/env bash
# Opt-in adaptive TinyJarvis: the policy decides how much compute and
# memory the agent may use, and backs off when you need the Mac.
#
#   S0 FULL_BURST   full speed          quiet Mac, plugged in
#   S1 ECO_CRUISE   20% duty            on battery, or warm/busy
#   S2 PAUSE_WARM   paused, stays hot   GPU/CPU contention
#   S3 TRIM_MEMORY  paused + KV trim    memory pressure
#   S4 EVICT_COLD   model unloaded      severe memory pressure
#
# Debug HUD on. Pass extra flags through, e.g. --duration 300 --think-interval 20.

set -euo pipefail
export EXTRA_FLAGS="--adaptive-policy"
export LAUNCH_LABEL="TinyJarvis -- adaptive policy ON (backs off under load)"
exec "$(dirname "${BASH_SOURCE[0]}")/_launch.sh" "$@"
