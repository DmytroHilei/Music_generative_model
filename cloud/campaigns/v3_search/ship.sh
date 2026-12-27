#!/bin/bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Laptop -> rented GPU: the code as it is on disk (commits not needed), the V3 weights, the CLaMP 3 text tower and the
# 300 dev captions with their real files. ~2 GB; run it again after an interruption or a code change. No tokens are sent.
#   cloud/campaigns/v3_search/ship.sh -p PORT root@HOST
set -euo pipefail
cd "$(dirname "$0")/../../.."
source cloud/campaigns/v3_search/remote.sh
WEIGHTS=${WEIGHTS:-/data/musicar_checkpoints/r0_pfinh}
CLAMP3=${CLAMP3:-/data/musicar_checkpoints/cache/clamp3_c2_text.pt}
SPARE=results/head2head/midicaps_spare

"${SSH[@]}" "mkdir -p $REMOTE/weights/v3 $REMOTE/weights/cache"
echo "code and dev captions"
rsync -azR --delete --exclude=__pycache__ -e "$RSH" \
    musicar tools/sweeps eval/compare data_prep/common data_prep/labels/computed cloud/campaigns/v3_search \
    $SPARE/prompts.json $SPARE/real "$HOST:$REMOTE/"
echo "weights"
rsync -a --partial --info=progress2 -e "$RSH" "$WEIGHTS/model_bf16.pt" "$WEIGHTS/caption_table_head.pt" "$HOST:$REMOTE/weights/v3/"
rsync -a --partial --info=progress2 -e "$RSH" "$CLAMP3" "$HOST:$REMOTE/weights/cache/"

sums() { sha256sum | cut -d' ' -f1; }
for pair in "$WEIGHTS/model_bf16.pt:v3/model_bf16.pt" "$CLAMP3:cache/clamp3_c2_text.pt"; do
    here=$(sums < "${pair%%:*}")
    there=$("${SSH[@]}" "sha256sum < $REMOTE/weights/${pair##*:}" | cut -d' ' -f1)
    [ "$here" = "$there" ] || { echo "${pair##*:}: sha256 differs"; exit 1; }
    echo "${pair##*:}: sha256 ok"
done
echo "SHIPPED. Next, on the machine: cd ~/$REMOTE && bash cloud/campaigns/v3_search/setup.sh"
