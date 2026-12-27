#!/bin/bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# On the rented GPU: the search in the background. It survives a closed ssh session and resumes where it stopped.
#   cd ~/music && bash cloud/campaigns/v3_search/run.sh start | status | stop      (start --smoke: toy size, for tests)
# When it is done the machine stops itself (disk kept) as soon as the laptop's pull.sh has the results, after an hour at the
# latest. AUTO_STOP=0 run.sh start leaves it running.
set -uo pipefail
cd "$(dirname "$0")/../../.."
source cloud/campaigns/v3_search/env.sh
BATCH=${BATCH:-32} LONG_BATCH=${LONG_BATCH:-12}   # captions per batch; 19 and 21 GB, 48 is no faster per caption
PIDFILE=$OUT/run.pid LOG=$OUT/run.log
running() { [ -s $PIDFILE ] && kill -0 "$(cat $PIDFILE)" 2>/dev/null; }

CMD=${1:-}; shift
case $CMD in
start)
    running && { echo "already running (pid $(cat $PIDFILE))"; exit 1; }
    mkdir -p $OUT; rm -f $OUT/DONE $OUT/FAILED $OUT/PULLED
    setsid nohup bash cloud/campaigns/v3_search/run.sh loop "$@" >> $LOG 2>&1 < /dev/null &
    sleep 1; echo "started (pid $(cat $PIDFILE)). Follow: tail -f ~/music/$LOG" ;;
loop)
    echo $$ > $PIDFILE
    for try in 1 2 3; do
        "${SEARCH[@]}" --out $OUT --batch $BATCH --long-batch $LONG_BATCH "$@" && { touch $OUT/DONE; break; }
        echo "try $try ended with an error"; sleep 20
    done
    [ -f $OUT/DONE ] || touch $OUT/FAILED
    [ "${AUTO_STOP:-1}" = 1 ] || exit 0
    for _ in $(seq 120); do [ -f $OUT/PULLED ] && break; sleep 30; done
    echo "stopping vast.ai instance ${CONTAINER_ID:-?}"
    vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY" ;;
status)
    running && echo "running (pid $(cat $PIDFILE))" || echo "not running"
    ls $OUT/DONE $OUT/FAILED 2>/dev/null
    echo "settings done: $(cat $LOG 2>/dev/null | grep -c '| R ') of 77"
    grep '^\[v3' $LOG 2>/dev/null | tail -4 | cut -c1-200
    nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader ;;
stop)
    running || { echo "not running"; exit 0; }
    kill -- -"$(cat $PIDFILE)" && echo "stopped; start resumes it" ;;
*) echo "usage: run.sh start | status | stop"; exit 1 ;;
esac
