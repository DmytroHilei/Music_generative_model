#!/bin/bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Rented GPU -> laptop: results, MIDI files and log, every 5 minutes until the search is done. Ctrl-C and a rerun are fine.
#   cloud/campaigns/v3_search/pull.sh -p PORT root@HOST          (ONCE=1: one pull)
set -euo pipefail
cd "$(dirname "$0")/../../.."
source cloud/campaigns/v3_search/remote.sh
DEST=${DEST:-/data/gen_search_v3/main}
mkdir -p "$DEST"
while true; do
    if rsync -az --exclude='*.tmp' -e "$RSH" "$HOST:$REMOTE/results/v3_search/" "$DEST/"; then
        echo "$(date +%T) $(grep '^\[v3' "$DEST/run.log" | tail -1 | cut -c1-160)"
        for end in DONE FAILED; do
            [ -f "$DEST/$end" ] || continue
            "${SSH[@]}" "touch $REMOTE/results/v3_search/PULLED"
            echo "$end. Report: $DEST/report.md"; exit 0
        done
    else
        echo "$(date +%T) no connection, trying again"
    fi
    [ "${ONCE:-0}" = 1 ] && exit 0
    sleep 300
done
