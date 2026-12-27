#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Ends a Haiku run (run_all.sh) at a level of the Max 5-hour usage: reads the usage once a minute (usage.py, one tiny
# Haiku request per reading) and creates the run's stop file one point below the level, so that the requests in
# flight finish at about the level. The run does not start again by itself, also not after the window resets.
# Usage: tools/caption_pilot/usage_stop.sh [PERCENT, default 90] [UNIT, default caption-all]
#   STOP_FILE  default results/caption_all.stop (run_all.sh's default)
#   start it after the run:  systemd-run --user --unit=caption-all-usage --collect --working-directory="$PWD" \
#                                -E "PATH=$PATH" tools/caption_pilot/usage_stop.sh 90
# Also stops the run when the usage cannot be read 10 times in a row. Log: results/caption_usage.log
set -uo pipefail
cd "$(dirname "$0")/../.."
LEVEL=${1:-90}; UNIT=${2:-caption-all}
STOP_FILE=${STOP_FILE:-results/caption_all.stop}
LOG=results/caption_usage.log
say() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
say "watching $UNIT: stop file at a 5-hour usage of $((LEVEL - 1))% (level $LEVEL%)"
miss=0; why=""
while systemctl --user is-active -q "$UNIT"; do
    if read -r five week reset < <(.venv/bin/python tools/caption_pilot/usage.py 2>>$LOG) && [ -n "${five:-}" ]; then
        miss=0
        say "5-hour $five%, weekly $week%, window resets $(date -d "@$reset" '+%H:%M')"
        if [ "$five" -ge $((LEVEL - 1)) ]; then why="5-hour usage $five%"; break; fi
    else
        miss=$((miss + 1)); five=0
        say "no usage reading ($miss in a row)"
        if [ "$miss" -ge 10 ]; then why="usage not readable for 10 readings"; break; fi
    fi
    if [ "$five" -ge $((LEVEL - 6)) ]; then sleep 20; else sleep 60; fi
done
if [ -z "$why" ]; then say "$UNIT is not running: nothing to stop"; exit 0; fi
touch "$STOP_FILE"
say "$why: $STOP_FILE created, waiting for the requests in flight"
for _ in $(seq 120); do systemctl --user is-active -q "$UNIT" || break; sleep 10; done
if systemctl --user is-active -q "$UNIT"; then say "$UNIT still running after 20 min: stopping the unit"; systemctl --user stop "$UNIT"; fi
if read -r five week reset < <(.venv/bin/python tools/caption_pilot/usage.py 2>>$LOG); then
    say "$UNIT ended: 5-hour $five%, weekly $week%, window resets $(date -d "@$reset" '+%H:%M')"
else
    say "$UNIT ended"
fi
notify-send "$UNIT stopped: $why" "tools/caption_pilot/detached.sh $UNIT tools/caption_pilot/run_all.sh resumes it." 2>/dev/null || true
