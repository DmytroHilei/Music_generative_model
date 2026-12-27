#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# The Ukrainian of the English captions: waits until run_english.sh is through, then per set translate.py (GPU) and clean.py (CPU, next to
# the translation of the following set). Resumes: the same command goes on where it stopped.
#   systemd-run --user --unit caption-uk --collect -p MemoryMax=6G -p MemorySwapMax=0 -p ManagedOOMPreference=avoid \
#       --working-directory="$PWD" tools/caption_pilot/run_ukrainian.sh 8 9 1 2 3 5 4 6 7
#   state  tail /data/gemma_captions/uk.log      stop  systemctl --user stop caption-uk
# Charger only: on battery the translation stops after ~30 s and goes on when the charger is back. The laptop is kept awake (lid, sleep)
# only while it translates, not while it waits.
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-/data/gemma_captions}; NAME=${NAME:-gemma}; UNIT=${UNIT:-caption-gemma}; AC_CHECK=${AC_CHECK:-systemd-ac-power}; POLL=${POLL:-10}
TEXT_PKGS=${TEXT_PKGS:-/data/small_captioners/pkgs:$PWD/logs/gen_search/textpkgs}      # sentencepiece etc. for .venv-cuda
say() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$OUT/uk.log"; }
on_ac() {   # runs a command awake and on the charger; after a stop it starts again
    local pid n
    while :; do
        until $AC_CHECK; do sleep "$POLL"; done
        systemd-inhibit --what=handle-lid-switch:sleep:idle --who=caption-uk --why="translating the captions" "$@" &
        pid=$!; n=0
        while kill -0 $pid 2>/dev/null; do
            sleep "$POLL"
            if $AC_CHECK; then n=0; else n=$((n + 1)); fi
            if [ $n -ge 3 ]; then say "on battery: stopped until the charger is back"; kill $pid; wait $pid 2>/dev/null; continue 2; fi
        done
        wait $pid; return $?
    done
}
translate() {
    on_ac env USE_HUB_KERNELS=0 PYTHONPATH="$TEXT_PKGS" .venv-cuda/bin/python -W ignore tools/caption_pilot/translate.py --sets "$1" --name "$NAME" \
        >> "$1/${NAME}_uk.log" 2>&1
}
clean() {
    if .venv/bin/python tools/caption_pilot/clean.py --sets "$1" --captioners "${NAME}_uk" --workers 2 > "$1/${NAME}_uk.clean.log" 2>&1; then
        say "$(tail -1 "$1/${NAME}_uk.clean.log")"
    else say "cleaning of $1 FAILED: $1/${NAME}_uk.clean.log"; fi
}

say "waiting for the English captions"
until ! systemctl --user is-active -q "$UNIT" && tail -1 "$OUT/run.log" | grep -q "ALL DONE"; do sleep "$POLL"; done
tools/caption_pilot/lt_server.sh start || { say "LanguageTool did not start"; exit 1; }
CLEAN=
for s in "$@"; do
    d=$OUT/set$s; [ -s "$d/$NAME.jsonl" ] || { say "set $s: no captions"; continue; }
    say "set $s: translating $(wc -l < "$d/$NAME.jsonl") files"
    for try in 1 2 3; do translate "$d" && break; say "set $s: try $try failed"; sleep "$POLL"; done
    if [ "$(wc -l < "${d}/${NAME}_uk.jsonl")" -lt "$(wc -l < "$d/$NAME.jsonl")" ]; then say "set $s NOT COMPLETE: $d/${NAME}_uk.log"; continue; fi
    say "$(tail -1 "$d/${NAME}_uk.log")"
    [ -n "$CLEAN" ] && wait "$CLEAN"
    clean "$d" & CLEAN=$!
done
[ -n "$CLEAN" ] && wait "$CLEAN"
say "UKRAINIAN DONE"
notify-send "Captions are translated" "$OUT/uk.log" 2>/dev/null || true
