#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Local LanguageTool server for clean.py (Ukrainian grammar + spelling; no LLM, nothing leaves the machine).
#   tools/caption_pilot/lt_server.sh start | stop | status
# Runs as the user unit caption-lt, capped at 2.2 GB RAM and low CPU priority. Needs Java 17+ and the unpacked
# https://languagetool.org/download/LanguageTool-stable.zip (6.6, 392 MB) in LT_HOME.
set -euo pipefail
LT_HOME=${LT_HOME:-$HOME/.local/share/languagetool/LanguageTool-6.6}
PORT=${LT_PORT:-8099}
UNIT=caption-lt
case "${1:-status}" in
    start)
        [ -s "$LT_HOME/languagetool-server.jar" ] || { echo "no LanguageTool in $LT_HOME" >&2; exit 1; }
        if systemctl --user is-active -q $UNIT; then echo "already running"; exit 0; fi
        printf 'maxCheckThreads=%s\nmaxTextLength=60000\nmaxCheckTimeMillis=60000\nmaxWorkQueueSize=0\ncacheSize=0\npipelineCaching=true\nmaxPipelinePoolSize=12\n' \
            "${LT_THREADS:-6}" > "$LT_HOME/caption.properties"
        systemd-run --user --quiet --unit=$UNIT --collect -p MemoryMax=2200M -p CPUWeight=20 -p Nice=10 \
            --working-directory="$LT_HOME" java -Xms256m -Xmx1500m -cp languagetool-server.jar \
            org.languagetool.server.HTTPServer --port "$PORT" --config caption.properties
        for _ in $(seq 60); do
            curl -sf --max-time 2 "http://localhost:$PORT/v2/languages" > /dev/null && { echo "ready on port $PORT"; exit 0; }
            sleep 1
        done
        echo "not ready after 60 s: journalctl --user -u $UNIT" >&2; exit 1 ;;
    stop) systemctl --user stop $UNIT; echo stopped ;;
    status) systemctl --user is-active $UNIT || true ;;
    *) echo "usage: $0 start | stop | status" >&2; exit 2 ;;
esac
