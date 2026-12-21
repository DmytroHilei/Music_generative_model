#!/bin/bash
# Laptop -> the rented instance, for the encoder comparison (cloud/campaigns/encoders/enc_all.sh): the long run's final weights
# (checkpoints/f1/model_bf16.pt, on the USB disk since the laptop cleanup; F1_WEIGHTS), sha256 compared on both sides,
# and the MidiCaps eval files of the head-to-head (results/head2head/midicaps: prompts, real files, the published
# systems' files; git-ignored), and the caption -> table head results/caption_head/head.pt if present. The code goes
# first with cloud/run/f1_ship.sh code. Since 2026-12-17 the USB disk has no copy of the weights: F1_WEIGHTS=hub skips
# them (cloud/run/r0_caption.sh pulls them from the Hub, f1-ckpt-a, and checks the sha256).
#   F1_WEIGHTS=hub cloud/run/enc_ship.sh -p PORT root@HOST
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -ge 1 ] || { sed -n 8p "$0"; exit 1; }
SSH=(ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$@")
R=${REMOTE_DIR:-music}
W=${F1_WEIGHTS:-/media/$USER/40B0-A677/MusicAutoregresiveModel_checkpoints/f1/model_bf16.pt}
[ "$W" = hub ] || [ -s "$W" ] || { echo "no $W (F1_WEIGHTS=hub or a path)"; exit 1; }
"${SSH[@]}" "test -d $R/.git" || { echo "no clone at ~/$R on the instance"; exit 1; }

echo "MidiCaps eval files:"
tar cf - --exclude=clamp3_emb --exclude=clamp3_tmp -C . results/head2head/midicaps | "${SSH[@]}" "cd $R && tar xf - && du -sh results/head2head/midicaps"
if [ -s results/caption_head/head.pt ]; then
    tar cf - -C . results/caption_head/head.pt | "${SSH[@]}" "cd $R && tar xf - && ls -l results/caption_head/head.pt"
fi
[ "$W" = hub ] && { echo "weights: not shipped (F1_WEIGHTS=hub)"; exit 0; }

echo "weights: $W ($(du -h "$W" | cut -f1))"
LOCAL=$(sha256sum "$W" | cut -d' ' -f1)
"${SSH[@]}" "mkdir -p $R/checkpoints/f1"
cat "$W" | "${SSH[@]}" "cat > $R/checkpoints/f1/model_bf16.pt.part && mv $R/checkpoints/f1/model_bf16.pt.part $R/checkpoints/f1/model_bf16.pt"
REMOTE=$("${SSH[@]}" "sha256sum $R/checkpoints/f1/model_bf16.pt" | cut -d' ' -f1)
[ "$LOCAL" = "$REMOTE" ] && echo "checkpoints/f1/model_bf16.pt: sha256 ok" || { echo "sha256 differs: $LOCAL vs $REMOTE"; exit 1; }
