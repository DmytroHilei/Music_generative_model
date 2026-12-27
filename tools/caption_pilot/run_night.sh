#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Haiku on the night set: pauses at the 5-hour cap until it resets, then continues; no new requests after STOP_AT.
# Usage: tools/caption_pilot/run_night.sh [N files, default all] [extra caption.py options]
#   STOP_AT   local time, 'HH:MM' (next one) or 'YYYY-MM-DD HH:MM'; default 14:45 (weekly reset at 15:00)
#   PARALLEL  requests at once, default 10
#   DIR       folder with facts.jsonl, default results/caption_census
# Resumable: rerun the same command. Log: $DIR/haiku.log
set -euo pipefail
cd "$(dirname "$0")/../.."
N="${1:-1000000}"; shift || true
DIR=${DIR:-results/caption_census}
.venv/bin/python tools/caption_pilot/caption.py haiku --dir "$DIR" --limit "$N" --batch 10 \
    --parallel "${PARALLEL:-10}" --wait-on-limit --stop-at "${STOP_AT:-14:45}" \
    --follow "$DIR/prepare.log" "$@" \
    2>&1 | tee -a "$DIR/haiku.log"
