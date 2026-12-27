#!/bin/bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Laptop -> the rented instance, for the encoder comparison (cloud/campaigns/encoders/enc_all.sh): the long run's final weights
# (checkpoints/f1/model_bf16.pt, on the USB disk since the laptop cleanup; F1_WEIGHTS), sha256 compared on both sides,
# and the MidiCaps eval files of the head-to-head (results/head2head/midicaps: prompts, real files, the published
# systems' files; git-ignored), the caption -> table head results/caption_head/head.pt and the cleaned free-text captions
# data/captions/train/{gigamidi,aria}_train.free.jsonl if present. The code goes
# first with cloud/run/f1_ship.sh code. Since 2026-12-17 the USB disk has no copy of the weights: F1_WEIGHTS=hub skips
# them (cloud/run/r0_caption.sh pulls them from the Hub, f1-ckpt-a, and checks the sha256).
#   F1_WEIGHTS=hub cloud/run/enc_ship.sh -p PORT root@HOST
# FREE_DIR (data/captions/train) and HEAD (results/caption_head/head.pt): other captions / another head, copied to the same places there
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 1 ] || { grep -m1 "^#   F1_WEIGHTS" "$0"; exit 1; }
SSH=(ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$@")
R=${REMOTE_DIR:-music}
W=${F1_WEIGHTS:-/media/$USER/40B0-A677/musicar/checkpoints/f1/model_bf16.pt}
[ "$W" = hub ] || [ -s "$W" ] || { echo "no $W (F1_WEIGHTS=hub or a path)"; exit 1; }
"${SSH[@]}" "test -d $R/.git" || { echo "no clone at ~/$R on the instance"; exit 1; }

echo "MidiCaps eval files:"
tar cf - --exclude=clamp3_emb --exclude=clamp3_tmp -C . results/head2head/midicaps | "${SSH[@]}" "cd $R && tar xf - && du -sh results/head2head/midicaps"
HEAD=${HEAD:-results/caption_head/head.pt}
if [ -s "$HEAD" ]; then
    "${SSH[@]}" "cd $R && mkdir -p results/caption_head && cat > results/caption_head/head.pt && sha256sum results/caption_head/head.pt" < "$HEAD" \
        | grep -q "^$(sha256sum "$HEAD" | cut -d' ' -f1)" && echo "caption -> table head $HEAD: sha256 ok" || { echo "$HEAD: sha256 differs"; exit 1; }
fi
# the cleaned free-text captions (git-ignored; data_prep/labels/census_captions.py --clean), for the arms with --caption_free
FREE=()
FREE_DIR=${FREE_DIR:-data/captions/train}
for s in gigamidi_train aria_train; do [ -s $FREE_DIR/$s.free.jsonl ] && FREE+=(train/$s.free.jsonl); done
if [ ${#FREE[@]} -gt 0 ]; then
    echo "free-text captions of $FREE_DIR: ${FREE[*]}"
    LOCAL=$(cd "$FREE_DIR/.." && sha256sum "${FREE[@]}")
    # into data/cache/captions behind the link cloud/sync/data.py makes: a real data/captions folder there would keep it from
    # linking the downloaded Ukrainian captions
    "${SSH[@]}" "cd $R && mkdir -p data/cache/captions && { [ -e data/captions ] || ln -s \"\$PWD/data/cache/captions\" data/captions; }"
    tar czf - -C "$FREE_DIR/.." "${FREE[@]}" | "${SSH[@]}" "cd $R && tar xzf - -C data/cache/captions"  # tar does not write through links
    REMOTE=$("${SSH[@]}" "cd $R/data/captions && sha256sum ${FREE[*]}")
    [ "$LOCAL" = "$REMOTE" ] && echo "free-text captions: sha256 ok" || { echo "sha256 differs"; exit 1; }
fi
[ "$W" = hub ] && { echo "weights: not shipped (F1_WEIGHTS=hub)"; exit 0; }

echo "weights: $W ($(du -h "$W" | cut -f1))"
LOCAL=$(sha256sum "$W" | cut -d' ' -f1)
"${SSH[@]}" "mkdir -p $R/checkpoints/f1"
cat "$W" | "${SSH[@]}" "cat > $R/checkpoints/f1/model_bf16.pt.part && mv $R/checkpoints/f1/model_bf16.pt.part $R/checkpoints/f1/model_bf16.pt"
REMOTE=$("${SSH[@]}" "sha256sum $R/checkpoints/f1/model_bf16.pt" | cut -d' ' -f1)
[ "$LOCAL" = "$REMOTE" ] && echo "checkpoints/f1/model_bf16.pt: sha256 ok" || { echo "sha256 differs: $LOCAL vs $REMOTE"; exit 1; }
