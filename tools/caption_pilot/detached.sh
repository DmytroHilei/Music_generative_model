#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Runs a command as a user service, away from the terminal, and keeps the laptop awake while it runs: the lid
# switch, sleep and idle are blocked until the command ends. With the lid still closed at that moment the laptop
# then suspends. Plug in the charger: on battery GNOME suspends after 15 idle minutes anyway.
# Usage: tools/caption_pilot/detached.sh NAME COMMAND [ARGS...]         (runs in the repo root)
#   DIR=results/caption_census2 tools/caption_pilot/detached.sh caption-haiku tools/caption_pilot/run_night.sh
#   OUT=results/caption_census3 tools/caption_pilot/detached.sh caption-prep tools/caption_pilot/prepare_night.sh
#   tools/caption_pilot/detached.sh stay-awake sleep 12h              # only keeps the laptop awake (Remote Control)
# Passed on to the command: the caller's PATH (claude lives in the nvm folder) and DIR STOP_AT PARALLEL REVERSE OUT N
# CENSUS QWEN_PARALLEL QWEN_PORT QWEN_CTX QWEN_CPU_MOE QWEN_GGUF FIVE_MAX WEEK_DAY_RESERVE WEEK_MAX.
# A second start under a NAME that is still running is refused.
# ON_AC=1: charger only. The run is not started on battery and is stopped about 30 s after the charger is unplugged
# (unit NAME-ac: three checks 10 s apart, then a desktop notification). It does not come back by itself when the
# charger returns: the same start command resumes it.
#   ON_AC=1 tools/caption_pilot/detached.sh caption-qwen tools/caption_pilot/run_qwen_all.sh results/caption_census4
#   state   systemctl --user status NAME          output  journalctl --user -u NAME -f   (+ the run's own log file)
#   stop    systemctl --user stop NAME            (the run scripts resume on the next start)
set -euo pipefail
if [ $# -lt 2 ]; then
    echo "usage: $0 NAME COMMAND [ARGS...]" >&2; exit 2
fi
cd "$(dirname "$0")/../.."
NAME="$1"; shift
ENV=(-E "PATH=$PATH")
for v in DIR STOP_AT PARALLEL REVERSE OUT N CENSUS QWEN_PARALLEL QWEN_PORT QWEN_CTX QWEN_CPU_MOE QWEN_GGUF \
         FIVE_MAX WEEK_DAY_RESERVE WEEK_MAX PROMPT; do
    if [ -n "${!v-}" ]; then ENV+=(-E "$v=${!v}"); fi
done
AC_CHECK=${AC_CHECK:-systemd-ac-power}                 # exit 0 = on the charger
if [ -n "${ON_AC:-}" ] && ! $AC_CHECK; then
    echo "on battery: $NAME not started" >&2; exit 1
fi
CAP=(); if [ -n "${MEM:-}" ]; then CAP=(-p "MemoryMax=$MEM" -p MemorySwapMax=0); fi   # MEM=6G: system RAM cap
systemd-run --user --unit="$NAME" --collect -p ManagedOOMPreference=avoid "${CAP[@]}" --working-directory="$PWD" "${ENV[@]}" \
    systemd-inhibit --what=handle-lid-switch:sleep:idle --who="$NAME" --why="$NAME is running" "$@"
echo "stop: systemctl --user stop $NAME    output: journalctl --user -u $NAME -f"
if [ -n "${ON_AC:-}" ]; then
    # shellcheck disable=SC2016
    systemd-run --user --quiet --unit="$NAME-ac" --collect -p BindsTo="$NAME.service" -p After="$NAME.service" \
        -E "AC_CHECK=$AC_CHECK" bash -c '
            n=0
            while [ "$n" -lt 3 ]; do sleep 10; if $AC_CHECK; then n=0; else n=$((n + 1)); fi; done
            echo "on battery: stopping $1"
            notify-send "$1 stopped: the laptop is on battery" "The same start command resumes it." 2>/dev/null || true
            systemctl --user stop "$1"' _ "$NAME"
    echo "charger only: stops about 30 s after unplugging (unit $NAME-ac)"
fi
