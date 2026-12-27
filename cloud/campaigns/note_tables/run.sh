#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# On the GPU machine: V3's caption phase with and without the five note tables (r0_caption.sh arms; README.md next to this file).
#   bash cloud/campaigns/note_tables/run.sh small | full | status      small = mt mn on the 108M base, full = pfin pn on musicar-L
set -euo pipefail
cd "$(dirname "$0")/../../.."
OUT=results/note_tables
case "${1:-status}" in
    small) ARMS="mt mn"; [ -s checkpoints/m108/model_bf16.pt ] || { echo "no checkpoints/m108/model_bf16.pt: README.md step 2"; exit 1; } ;;
    full) ARMS="pfin pn" ;;
    status) OUT=$OUT exec bash cloud/run/r0_caption.sh status ;;
    *) echo "usage: $0 small | full | status"; exit 2 ;;
esac
for s in gigamidi_train aria_train; do
    f=data/captions/train/$s.free.jsonl
    [ -s $f ] || { echo "no $f: README.md step 1"; exit 1; }
    ! grep -q '"by": "haiku"' $f || { echo "$f has Haiku captions: use cloud/campaigns/v3_nohaiku/ship.sh"; exit 1; }
done
[ -s results/caption_head/head.pt ] || { echo "no results/caption_head/head.pt"; exit 1; }
mkdir -p logs $OUT
ARMS=$ARMS FIN_TABLES=genre,key,tempo,named H2H_PROMPTS=500 MICRO=${MICRO:-32} OUT=$OUT RUN=note-tables WEIGHTS=${WEIGHTS:-all} SKIP_DONE=1 \
    setsid nohup bash cloud/run/r0_caption.sh > logs/note_tables.log 2>&1 < /dev/null &
echo "started $ARMS: bash cloud/campaigns/note_tables/run.sh status"
