#!/usr/bin/env bash
# On the GPU machine: the 108M caption model without Haiku text (r0_caption.sh arms mv, mvh).
#   bash cloud/campaigns/s_caption/run.sh start | status
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=results/s_caption
BASE_SHA=9b8fcac55084c8870ef6a6895184e593c03e01c7d67b8be4ae6c78d98775aeca  # checkpoints/m108/pre_cooldown.pt
case "${1:-status}" in
    start)
        for s in gigamidi_train aria_train; do
            f=data/captions/train/$s.free.jsonl
            [ -s $f ] || { echo "no $f: cloud/campaigns/s_caption/ship.sh on the laptop first"; exit 1; }
            ! grep -q '"by": "haiku"' $f || { echo "$f has Haiku captions: ship.sh was not used"; exit 1; }
        done
        [ -s results/caption_head/head.pt ] || { echo "no results/caption_head/head.pt"; exit 1; }
        echo "$BASE_SHA  checkpoints/m108/pre_cooldown.pt" | sha256sum -c --quiet || { echo "wrong or missing base"; exit 1; }
        mkdir -p logs $OUT
        ARMS=${ARMS:-"mv mvh"} LONG_CONTEXT=1 H2H_PROMPTS=500 MICRO=${MICRO:-32} OUT=$OUT RUN=s-caption WEIGHTS="mv mvh" SKIP_DONE=1 \
            setsid nohup bash cloud/run/r0_caption.sh > logs/s_caption.log 2>&1 < /dev/null &
        echo "started: bash cloud/campaigns/s_caption/run.sh status" ;;
    status) OUT=$OUT bash cloud/run/r0_caption.sh status ;;
    *) echo "usage: $0 start | status"; exit 2 ;;
esac
