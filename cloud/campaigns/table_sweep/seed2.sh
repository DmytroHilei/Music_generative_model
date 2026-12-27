#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# T2 (genre, key) again with seed 2, after the campaign already running on this instance (the sweep, then the V3 retrain):
# logs/HOLD_STOP keeps that campaign's own stop from firing, then arm t2s2 runs, then the instance stops.
#   WAIT_PID=<pid of the running queue> DEADLINE=<epoch s> setsid nohup bash cloud/campaigns/table_sweep/seed2.sh > logs/seed2.log 2>&1 < /dev/null &
# Skipped (the instance just stops) when fewer than NEED_MIN minutes (205: T2 took 195) are left before DEADLINE.
# The watchdog must run with another HOLD file (cloud/run/watchdog.sh), or HOLD_STOP pauses it too.
# BEFORE: a command run first, when the queue has ended (its time counts against DEADLINE).
# Result: results/table_sweep/report_seed2.md (t0, t2, t2s2), uploaded with the sweep.
set -u
cd "$(dirname "$0")/../../.."
[ -f cloud/secrets.env ] && { set -a; source cloud/secrets.env; set +a; }
PY=${PY:-.venv/bin/python}
OUT=${OUT:-results/table_sweep}
NEED_MIN=${NEED_MIN:-205}
log() { echo "$(date '+%F %T') $*"; }
kill -0 "${WAIT_PID:?}" 2>/dev/null || { log "no process $WAIT_PID to wait for"; exit 1; }
: "${DEADLINE:?}"
touch logs/HOLD_STOP
log "waiting for $WAIT_PID: $(tr '\0' ' ' < /proc/$WAIT_PID/cmdline | cut -c1-90)"
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep "${TICK:-20}"; done
if [ -n "${BEFORE:-}" ]; then log "queue ended: $BEFORE"; bash -c "$BEFORE"; log "before: exit $?"; fi
left=$(( (DEADLINE - $(date +%s)) / 60 ))
if [ $left -ge "$NEED_MIN" ]; then
    log "queue ended, $left min left: t2s2"
    ARMS="t0 t2 t2s2" REPORT=report_seed2.md OUT=$OUT bash cloud/campaigns/table_sweep/run.sh fg
    log "t2s2: $(tail -1 "$OUT/t2s2/state" 2>/dev/null)"
else
    log "queue ended, only $left min left (needs $NEED_MIN): t2s2 skipped"
fi
rm -f logs/HOLD_STOP
$PY cloud/sync/ckpt.py results --run table-sweep --post-run-dir "$OUT" --auto-stop
