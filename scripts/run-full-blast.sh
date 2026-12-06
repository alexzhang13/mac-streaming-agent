#!/usr/bin/env bash
# TinyJarvis with adaptive throttling DISABLED and nothing holding it back.
#
#   duty cycle 1.0, no KV trim, no model unload, `balanced` screen sensing.
#   StreamingLLM itself is unchanged -- same ring cache, same kernels, same budget.
#
# --full-blast also turns off every brake on talking: no notification cooldown, no
# time-window repeat check, and background turns are never cut short to pick up a new
# observation. The ONLY thing that keeps it quiet is the screen not having physically
# changed since it last spoke. Expect a notification per screen change.
#
# The policy is still evaluated and reported, so the HUD shows what it WOULD have
# done (`code`/`reason`) next to what the agent is actually at (`running`, `enforced`).
#
# Use this to see the agent work uninterrupted, or to measure against the adaptive
# run. It will not get out of your way: on a loaded Mac it can push you into swap.
#
# Debug HUD on. Pass extra flags through, e.g. --duration 300 --think-interval 20.

set -euo pipefail
export LAUNCH_LABEL="TinyJarvis -- FULL BLAST (S0 pinned, no backoff)"
export TINYJARVIS_NO_POLICY=1
export EXTRA_FLAGS="--full-blast"
exec "$(dirname "${BASH_SOURCE[0]}")/_launch.sh" "$@"
