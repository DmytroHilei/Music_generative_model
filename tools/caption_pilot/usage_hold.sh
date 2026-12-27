#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Keeps a part of the Max usage free for other work while a Haiku run (run_all.sh) is going: reads the usage once a
# minute (usage.py, one tiny Haiku request per reading) and holds the run with its pause file while a level is
# reached. The run sends no new requests during a hold (the ones in flight finish) and goes on by itself when the
# hold ends. Started by run_all.sh when FIVE_MAX or WEEK_DAY_RESERVE is set; it runs until it is killed.
#   FIVE_MAX          hold at this 5-hour usage, percent (default 60), until the window resets. Haiku alone at 10
#                     requests at once uses ~13 points per hour, at most ~65 in a window.
#   WEEK_DAY_RESERVE  points of the weekly limit kept free for every day left until the weekly reset (default 10):
#                     hold while the weekly usage is at or above 100 - WEEK_DAY_RESERVE x days left. The line rises
#                     as the week passes, so the run takes what the other work leaves.
#   WEEK_MAX          the weekly line never goes above this (default 90)
#   PAUSE_FILE        default results/caption_all.pause (run_all.sh's default)
# No reading (network down, CLI change): the run is held after 5 misses in a row and let go by the next good reading.
# Log: results/caption_usage.log
set -uo pipefail
cd "$(dirname "$0")/../.."
FIVE_MAX=${FIVE_MAX:-60}; DAY=${WEEK_DAY_RESERVE:-10}; WEEK_MAX=${WEEK_MAX:-90}
PAUSE_FILE=${PAUSE_FILE:-results/caption_all.pause}
USAGE_CMD=${USAGE_CMD:-.venv/bin/python tools/caption_pilot/usage.py --week-reset}
EVERY=${EVERY:-60}
LOG=${USAGE_LOG:-results/caption_usage.log}
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
say "hold: 5-hour usage at $FIVE_MAX%, weekly at 100 - $DAY per day left (at most $WEEK_MAX%); pause file $PAUSE_FILE"
miss=0; last=""
while :; do
    why=""
    if read -r five week reset wreset < <($USAGE_CMD 2>>"$LOG") && [ -n "${five:-}" ]; then
        miss=0
        line=$WEEK_MAX
        if [ "${wreset:-0}" -gt 0 ]; then
            line=$(( 100 - DAY * (wreset - $(date +%s)) / 86400 ))
            [ "$line" -gt "$WEEK_MAX" ] && line=$WEEK_MAX
        fi
        back=0; [ -e "$PAUSE_FILE" ] && back=1             # held: let go only one point below the weekly line
        if [ "$five" -ge "$FIVE_MAX" ]; then
            why="5-hour $five% >= $FIVE_MAX%, until $(date -d "@$reset" '+%H:%M')"
        elif [ "$week" = - ]; then
            why="no weekly reading"
        elif [ "$week" -ge $((line - back)) ]; then
            why="weekly $week% >= line $line%"
        fi
        now="5-hour $five%, weekly $week% (line $line%), window resets $(date -d "@$reset" '+%H:%M')"
    else
        miss=$((miss + 1)); now="no usage reading ($miss in a row)"
        if [ "$miss" -ge 5 ] || [ -e "$PAUSE_FILE" ]; then why="no usage reading"; fi
    fi
    if [ -n "$why" ] && [ ! -e "$PAUSE_FILE" ]; then
        touch "$PAUSE_FILE"; say "HOLD: $why | $now"
    elif [ -z "$why" ] && [ -e "$PAUSE_FILE" ]; then
        rm -f "$PAUSE_FILE"; say "GO: $now"
    elif [ "$now" != "$last" ]; then
        say "$now$([ -e "$PAUSE_FILE" ] && echo ' [held]')"
    fi
    last=$now
    sleep "$EVERY"
done
