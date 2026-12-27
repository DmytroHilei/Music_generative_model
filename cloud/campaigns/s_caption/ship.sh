#!/usr/bin/env bash
# Laptop -> GPU machine: the no-Haiku captions, the table head and the evaluation files (cloud/campaigns/v3_nohaiku/ship.sh), then the 108M
# base before its cooldown (sha256 checked).
#   cloud/campaigns/s_caption/ship.sh -p PORT root@HOST
set -euo pipefail
cd "$(dirname "$0")/../../.."
B=${BASE:-checkpoints/m108/pre_cooldown.pt}
[ -s "$B" ] || { echo "no $B"; exit 1; }
SSH=(ssh -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$@")
R=${REMOTE_DIR:-music}/checkpoints/m108
cloud/campaigns/v3_nohaiku/ship.sh "$@"
SUM=$(sha256sum "$B" | cut -d' ' -f1)
if ! "${SSH[@]}" "sha256sum $R/pre_cooldown.pt 2>/dev/null" | grep -q "^$SUM"; then
    "${SSH[@]}" "mkdir -p $R && cat > $R/pre_cooldown.pt.part && mv $R/pre_cooldown.pt.part $R/pre_cooldown.pt" < "$B"
    "${SSH[@]}" "sha256sum $R/pre_cooldown.pt" | grep -q "^$SUM" || { echo "$B: sha256 differs"; exit 1; }
fi
echo "$B: sha256 ok"
