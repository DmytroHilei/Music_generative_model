#!/usr/bin/env bash
# Runs a command as a user service, away from the terminal, and keeps the laptop awake while it runs: the lid
# switch, sleep and idle are blocked until the command ends. With the lid still closed at that moment the laptop
# then suspends. Plug in the charger: on battery GNOME suspends after 15 idle minutes anyway.
# Usage: tools/caption_pilot/detached.sh NAME COMMAND [ARGS...]         (runs in the repo root)
#   DIR=results/caption_census2 tools/caption_pilot/detached.sh caption-haiku tools/caption_pilot/run_night.sh
#   OUT=results/caption_census3 tools/caption_pilot/detached.sh caption-prep tools/caption_pilot/prepare_night.sh
#   tools/caption_pilot/detached.sh stay-awake sleep 12h              # only keeps the laptop awake (Remote Control)
# Passed on to the command: the caller's PATH (claude lives in the nvm folder) and DIR STOP_AT PARALLEL REVERSE OUT N
# CENSUS QWEN_PARALLEL QWEN_PORT QWEN_CTX QWEN_CPU_MOE QWEN_GGUF.
# A second start under a NAME that is still running is refused.
#   state   systemctl --user status NAME          output  journalctl --user -u NAME -f   (+ the run's own log file)
#   stop    systemctl --user stop NAME            (the run scripts resume on the next start)
set -euo pipefail
if [ $# -lt 2 ]; then
    echo "usage: $0 NAME COMMAND [ARGS...]" >&2; exit 2
fi
cd "$(dirname "$0")/../.."
NAME="$1"; shift
ENV=(-E "PATH=$PATH")
for v in DIR STOP_AT PARALLEL REVERSE OUT N CENSUS QWEN_PARALLEL QWEN_PORT QWEN_CTX QWEN_CPU_MOE QWEN_GGUF; do
    if [ -n "${!v-}" ]; then ENV+=(-E "$v=${!v}"); fi
done
systemd-run --user --unit="$NAME" --collect -p ManagedOOMPreference=avoid --working-directory="$PWD" "${ENV[@]}" \
    systemd-inhibit --what=handle-lid-switch:sleep:idle --who="$NAME" --why="$NAME is running" "$@"
echo "stop: systemctl --user stop $NAME    output: journalctl --user -u $NAME -f"
