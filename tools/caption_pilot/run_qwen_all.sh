#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Local Qwen over several caption folders, one after another, sharing them with Haiku: a file Haiku has captioned is
# skipped (also one it captions while this runs), a finished folder is skipped, a folder a Haiku run is on is left to
# Haiku. Qwen takes a folder from the front; run_all.sh (Haiku) takes a folder Qwen is on from the back.
# Usage: tools/caption_pilot/run_qwen_all.sh [DIR ...]     default: every results/caption_census* folder, in name order
#   QWEN_PARALLEL  requests at once = server slots, default 4 (605 files/h; 2 = 496 files/h, 2026-12-19)
#   QWEN_PORT      default 8080; the serve_qwen.sh variables apply to the server this script starts
# Starts the server (serve_qwen.sh) when none answers on the port and stops it at the end; a server that was already
# up is used as it is and left running. Resumable: rerun the same command (Ctrl-C stops it).
# Lid closed: tools/caption_pilot/detached.sh caption-qwen tools/caption_pilot/run_qwen_all.sh
# Logs: each folder's qwen.log; the order of the folders in results/caption_qwen_all.log; results/caption_qwen_server.log
set -uo pipefail
cd "$(dirname "$0")/../.."
PORT=${QWEN_PORT:-8080}
P=${QWEN_PARALLEL:-4}
DIRS=("$@")
[ ${#DIRS[@]} -eq 0 ] && DIRS=(results/caption_census*/)
LOG=results/caption_qwen_all.log
SERVER=""
up() { curl -s -m 5 "localhost:$PORT/health" 2>/dev/null | grep -q ok; }
cleanup() { if [ -n "$SERVER" ]; then kill "$SERVER" 2>/dev/null; fi; }
trap cleanup EXIT
trap 'echo; echo "stopped (rerun the same command to resume)"; exit 130' INT TERM
if ! up; then
    QWEN_BG=1 QWEN_SLOTS=$P QWEN_PORT=$PORT tools/caption_pilot/serve_qwen.sh &
    SERVER=$!
    echo "$(date '+%F %T') starting the Qwen server (PID $SERVER, $P slots)" | tee -a $LOG
    for _ in $(seq 300); do
        up && break
        kill -0 "$SERVER" 2>/dev/null || { echo "the server died: results/caption_qwen_server.log" | tee -a $LOG; exit 1; }
        sleep 2
    done
    up || { echo "the server is not ready after 10 min" | tee -a $LOG; exit 1; }
fi
status() { .venv/bin/python tools/caption_pilot/caption.py qwen --dir "$1" --limit 1000000 --also-done haiku --status; }
declare -A STUCK SAID
while :; do
    ran=0; busy=0
    for d in "${DIRS[@]}"; do
        d=${d%/}
        [ -f "$d/facts.jsonl" ] || continue
        read -r facts done fin < <(status "$d")
        { [ "$done" -ge "$facts" ] || [ -n "${STUCK[$d]:-}" ]; } && continue
        if ps -eo args | grep -F "caption.py haiku --dir $d --" | grep -v -- --reverse | grep -v -- --status | grep -qv grep; then
            [ -z "${SAID[$d]:-}" ] && echo "$(date '+%T') $d: a Haiku run is on this folder, left to it" | tee -a $LOG
            SAID[$d]=1; busy=1; continue
        fi
        echo "=== $(date '+%F %T') $d: $done / $facts captioned, running Qwen" | tee -a $LOG
        .venv/bin/python tools/caption_pilot/caption.py qwen --dir "$d" --limit 1000000 --batch 10 --parallel "$P" \
            --url "http://localhost:$PORT/v1" --max-tokens 8500 --uk-cyrillic --also-done haiku 2>&1 | tee -a "$d/qwen.log"
        read -r facts2 done2 fin2 < <(status "$d")
        echo "=== $(date '+%F %T') $d: $done2 / $facts2 captioned" | tee -a $LOG
        up || { echo "the server is gone: results/caption_qwen_server.log" | tee -a $LOG; exit 1; }
        [ "$done2" -le "$done" ] && STUCK[$d]=1          # nothing gained (only failing files left): not retried
        ran=1
        break
    done
    [ $ran = 1 ] && continue
    [ $busy = 0 ] && break
    sleep 300                                            # only folders Haiku is on are left: look again
done
echo "=== $(date '+%F %T') all folders done" | tee -a $LOG
for d in "${DIRS[@]}"; do d=${d%/}; [ -f "$d/facts.jsonl" ] && echo "  $d: $(status "$d" | awk '{print $2" / "$1" captioned"}')" | tee -a $LOG; done
