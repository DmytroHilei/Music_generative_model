#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# On the GPU machine: V3's caption phase again (r0_caption.sh arms pfin, pfinh) on captions without Haiku text. Same options as V3 on 2026-12-23,
# then the longer ending (pfinl, pfinhl) from pfin's state at 5,040 it.
#   bash cloud/campaigns/v3_nohaiku/run.sh start | fg | status
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=results/v3_nohaiku
checks() {
    for s in gigamidi_train aria_train; do
        f=data/captions/train/$s.free.jsonl
        [ -s $f ] || { echo "no $f: cloud/campaigns/v3_nohaiku/ship.sh on the laptop first"; exit 1; }
        ! grep -q '"by": "haiku"' $f || { echo "$f has Haiku captions: ship.sh was not used"; exit 1; }
    done
    [ -s results/caption_head/head.pt ] || { echo "no results/caption_head/head.pt"; exit 1; }
}
case "${1:-status}" in
    start)
        checks
        mkdir -p logs $OUT
        # two endings: pfin as V3 (7,200 it) keeps its state at 5,040 (its cooldown start); pfinl goes on from it to LONG_ITERS
        ARMS=${ARMS:-"pfin pfinh pfinl pfinhl"} BRANCH_IT=5040 LONG_CONTEXT=1 LONG_ITERS=${LONG_ITERS:-11600} FIN_TABLES=genre,key,tempo,named \
            H2H_PROMPTS=500 MICRO=${MICRO:-32} OUT=$OUT RUN=v3-nohaiku WEIGHTS="pfinh pfinhl" SKIP_DONE=1 \
            setsid nohup bash cloud/run/r0_caption.sh > logs/v3_nohaiku.log 2>&1 < /dev/null &
        echo "started: bash cloud/campaigns/v3_nohaiku/run.sh status" ;;
    fg)  # in the foreground, after another campaign in the same queue (cloud/campaigns/table_sweep/run.sh start)
        checks
        mkdir -p logs $OUT
        ARMS=${ARMS:-"pfin pfinh pfinl pfinhl"} BRANCH_IT=5040 LONG_CONTEXT=1 LONG_ITERS=${LONG_ITERS:-11600} FIN_TABLES=genre,key,tempo,named \
            H2H_PROMPTS=500 MICRO=${MICRO:-32} OUT=$OUT RUN=v3-nohaiku WEIGHTS="pfinh pfinhl" SKIP_DONE=1 AUTO_STOP=${AUTO_STOP:-0} \
            bash cloud/run/r0_caption.sh > logs/v3_nohaiku.log 2>&1 ;;
    status) OUT=$OUT bash cloud/run/r0_caption.sh status ;;
    *) echo "usage: $0 start | fg | status"; exit 2 ;;
esac
