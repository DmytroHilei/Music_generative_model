#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Laptop -> GPU machine: the evaluation files, the captions without Haiku text and the table head trained without it (sha256 checked).
#   cloud/campaigns/v3_nohaiku/ship.sh -p PORT root@HOST
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=data/captions_nohaiku
! grep -lq '"by": "haiku"' $D/train/*.free.jsonl || { echo "$D has Haiku captions"; exit 1; }
F1_WEIGHTS=hub FREE_DIR=$D/train HEAD=$D/head.pt exec cloud/run/enc_ship.sh "$@"
