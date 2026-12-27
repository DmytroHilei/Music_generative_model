#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Haiku over several caption folders, one after another. A finished folder is skipped; a folder whose facts are still
# being written (no 'exit' line in its prepare.log) is taken as far as it goes and visited again after the next one.
# Usage: tools/caption_pilot/run_all.sh [DIR ...]        default: every results/caption_census* folder, in name order
#   STOP_AT   no new requests after this local time: 'HH:MM' (the next one) or 'YYYY-MM-DD HH:MM'; default: none
#   PARALLEL  requests at once, default 10
#   REVERSE   1 = last files of a folder first
#   STOP_FILE default results/caption_all.stop: once this file exists no new requests are sent, the ones in flight
#             finish and the run ends (touch it for a clean stop; usage_stop.sh does it at a usage level). Removed
#             at the start.
#   FIVE_MAX / WEEK_DAY_RESERVE   set one of them to keep a part of the Max usage free for other work: usage_hold.sh
#             runs next to the queue and holds it (no new requests) while the 5-hour usage is at FIVE_MAX percent
#             (default 60) or the weekly usage is at 100 - WEEK_DAY_RESERVE (default 10) x days left until the weekly
#             reset; the queue goes on by itself after the hold. Hold by hand: touch / rm results/caption_all.pause
# A folder another Haiku run is working on is left to that run and picked up when it ends.
# Shared with the local Qwen (run_qwen_all.sh): its files count as done, also the ones it writes during the run, and
# a folder Qwen is on is taken from the back, so the two meet in the middle.
# Pauses at the 5-hour / weekly cap until it resets. Resumable: rerun the same command (Ctrl-C stops it).
# Lid closed: tools/caption_pilot/detached.sh caption-haiku tools/caption_pilot/run_all.sh
# Logs: each folder's haiku.log; the order of the folders in results/caption_all.log
set -uo pipefail
cd "$(dirname "$0")/../.."
trap 'echo; echo "stopped (rerun the same command to resume)"; exit 130' INT TERM
DIRS=("$@")
[ ${#DIRS[@]} -eq 0 ] && DIRS=(results/caption_census*/)
LOG=${QUEUE_LOG:-results/caption_all.log}
STOP_FILE=${STOP_FILE:-results/caption_all.stop}
PAUSE_FILE=${PAUSE_FILE:-results/caption_all.pause}
rm -f "$STOP_FILE" "$PAUSE_FILE"
HOLD=""
trap 'if [ -n "$HOLD" ]; then kill "$HOLD" 2>/dev/null; fi; rm -f "$PAUSE_FILE"' EXIT
if [ -n "${FIVE_MAX:-}${WEEK_DAY_RESERVE:-}" ]; then
    PAUSE_FILE=$PAUSE_FILE tools/caption_pilot/usage_hold.sh &
    HOLD=$!
fi
STOP_TS=""
if [ -n "${STOP_AT:-}" ]; then
    STOP_TS=$(date -d "$STOP_AT" +%s) || exit 2
    [ "$STOP_TS" -le "$(date +%s)" ] && STOP_TS=$(date -d "tomorrow $STOP_AT" +%s)
    echo "no new requests after $(date -d @"$STOP_TS" '+%a %F %H:%M')" | tee -a $LOG
fi
status() {      # "<fact rows> <captioned, by Haiku or Qwen> <1 if the facts are complete>"
    .venv/bin/python tools/caption_pilot/caption.py haiku --dir "$1" --limit 1000000 --also-done qwen --status
}
declare -A STUCK SAID
while :; do
    ran=0; growing=0
    for d in "${DIRS[@]}"; do
        d=${d%/}
        [ -f "$d/facts.jsonl" ] || continue
        read -r facts done fin < <(status "$d")
        [ "$fin" = 0 ] && growing=1
        { [ "$done" -ge "$facts" ] || [ -n "${STUCK[$d]:-}" ]; } && continue
        if ps -eo args | grep -F "caption.py haiku --dir $d --" | grep -v -- --status | grep -qv grep; then
            [ -z "${SAID[$d]:-}" ] && echo "$(date '+%T') $d: another Haiku run is on this folder, waiting for it" | tee -a $LOG
            SAID[$d]=1; growing=1; continue
        fi
        echo "=== $(date '+%F %T') $d: $done / $facts captioned, running" | tee -a $LOG
        args=(haiku --dir "$d" --limit 1000000 --batch 10 --parallel "${PARALLEL:-10}" --wait-on-limit --also-done qwen
              --stop-file "$STOP_FILE" --pause-file "$PAUSE_FILE")
        if [ -n "${REVERSE:-}" ] || ps -eo args | grep -F "caption.py qwen --dir $d --" | grep -v -- --status | grep -qv grep; then
            args+=(--reverse)                            # Qwen works on this folder from the front
        fi
        [ -n "${PROMPT:-}" ] && args+=(--prompt "$PROMPT")   # another system prompt than prompt.md
        [ -n "$STOP_TS" ] && args+=(--stop-at "$(date -d @"$STOP_TS" '+%F %H:%M')")
        .venv/bin/python tools/caption_pilot/caption.py "${args[@]}" 2>&1 | tee -a "$d/haiku.log"
        read -r facts2 done2 fin2 < <(status "$d")
        echo "=== $(date '+%F %T') $d: $done2 / $facts2 captioned" | tee -a $LOG
        if [ -n "$STOP_TS" ] && [ "$(date +%s)" -ge "$STOP_TS" ]; then echo "stop time reached" | tee -a $LOG; exit 0; fi
        if [ -e "$STOP_FILE" ]; then echo "$STOP_FILE exists: stopped" | tee -a $LOG; exit 0; fi
        [ "$done2" -le "$done" ] && STUCK[$d]=1          # nothing gained (only failing files left): not retried
        ran=1
        break                                            # back to the first folder: one that was growing may have rows
    done
    [ $ran = 1 ] && continue
    [ $growing = 0 ] && break
    sleep 300                                            # only folders still being written are left: look again
done
echo "=== $(date '+%F %T') all folders done" | tee -a $LOG
for d in "${DIRS[@]}"; do d=${d%/}; [ -f "$d/facts.jsonl" ] && echo "  $d: $(status "$d" | awk '{print $2" / "$1" captioned"}')" | tee -a $LOG; done
