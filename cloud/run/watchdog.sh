#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Instance watchdog, separate from the campaign scripts: uploads the results folders, then stops (not destroys: the disk
# stays) the vast.ai instance when a campaign left it billing for nothing. Triggers, checked every TICK seconds (60):
#   the GPU below 5 % for IDLE_MIN checks in a row (60), no campaign script (PATTERN) alive for GONE_MIN checks (15),
#   or MAX_HOURS after the watchdog started (30, the spending cap; or DEADLINE, epoch seconds).
# HOLD (logs/HOLD_STOP) pauses it. With another HOLD file, HOLD_STOP only holds the campaigns' own stop: the watchdog
# keeps watching and removes HOLD_STOP before it stops the instance.
#   setsid nohup bash cloud/run/watchdog.sh > logs/watchdog.log 2>&1 < /dev/null &
# RESULTS: "<run> <folder> ..." pairs to upload as <user>/<run>-results first (the table sweep and the V3 retrain).
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-.venv/bin/python}
TICK=${TICK:-60}
IDLE_MIN=${IDLE_MIN:-60}
GONE_MIN=${GONE_MIN:-15}
PATTERN=${PATTERN:-table_sweep/run.sh|v3_nohaiku/run.sh|r0_caption.sh}
RESULTS=${RESULTS:-table-sweep results/table_sweep v3-nohaiku results/v3_nohaiku}
DEADLINE=${DEADLINE:-$(( $(date +%s) + ${MAX_HOURS:-30} * 3600 ))}
HOLD=${HOLD:-logs/HOLD_STOP}
log() { echo "$(date '+%F %T') $*"; }
log "watching: GPU idle ${IDLE_MIN}x${TICK}s, no '$PATTERN' ${GONE_MIN}x${TICK}s, stop by $(date -d @$DEADLINE '+%F %T')"
idle=0; gone=0
while sleep "$TICK"; do
    if [ -e "$HOLD" ]; then idle=0; gone=0; continue; fi
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc 0-9)
    if [ "${u:-0}" -lt 5 ]; then idle=$((idle + 1)); else idle=0; fi
    if pgrep -f "$PATTERN" > /dev/null; then gone=0; else gone=$((gone + 1)); fi
    why=""
    [ $idle -ge "$IDLE_MIN" ] && why="GPU idle for $idle checks"
    [ $gone -ge "$GONE_MIN" ] && why="no campaign script for $gone checks"
    [ "$(date +%s)" -ge $DEADLINE ] && why="time cap reached"
    [ -n "$why" ] || continue
    log "stopping: $why"
    set -- $RESULTS
    while [ $# -ge 2 ]; do
        [ -d "$2" ] && timeout 1200 $PY cloud/sync/ckpt.py results --run "$1" --post-run-dir "$2"
        shift 2
    done
    [ "$HOLD" = logs/HOLD_STOP ] || rm -f logs/HOLD_STOP
    timeout 300 $PY cloud/sync/ckpt.py results --run watchdog --auto-stop  # no folder: the stop only
    log "stop sent; still watching in case it did not take (HOLD_STOP, no vast.ai key)"
    sleep $((10 * TICK)); idle=0; gone=0
done
