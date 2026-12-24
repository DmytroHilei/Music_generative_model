#!/usr/bin/env bash
# On the GPU machine: V3's caption phase again (r0_caption.sh arms pfin, pfinh) on captions without Haiku text. Same options as V3 on 2026-12-23.
#   bash cloud/campaigns/v3_nohaiku/run.sh start | status
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=results/v3_nohaiku
case "${1:-status}" in
    start)
        for s in gigamidi_train aria_train; do
            f=data/captions/train/$s.free.jsonl
            [ -s $f ] || { echo "no $f: cloud/campaigns/v3_nohaiku/ship.sh on the laptop first"; exit 1; }
            ! grep -q '"by": "haiku"' $f || { echo "$f has Haiku captions: ship.sh was not used"; exit 1; }
        done
        [ -s results/caption_head/head.pt ] || { echo "no results/caption_head/head.pt"; exit 1; }
        mkdir -p logs $OUT
        ARMS="pfin pfinh" FIN_TABLES=genre,key,tempo,named H2H_PROMPTS=500 MICRO=${MICRO:-32} OUT=$OUT RUN=v3-nohaiku \
            WEIGHTS=pfinh SKIP_DONE=1 setsid nohup bash cloud/run/r0_caption.sh > logs/v3_nohaiku.log 2>&1 < /dev/null &
        echo "started: bash cloud/campaigns/v3_nohaiku/run.sh status" ;;
    status) OUT=$OUT bash cloud/run/r0_caption.sh status ;;
    *) echo "usage: $0 start | status"; exit 2 ;;
esac
