#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Night set: 45,000 census-kept GigaMIDI files (first copies at MinHash J < 0.8, tokens read from the USB drive),
# cleaning rules, MidiCaps fields for Lakh files; pilot files and the 60 night test files excluded.
# Mix: MidiCaps / Lakh 40%, GigaMIDI with genre / artist labels 40%, without labels 20%. Any prefix of the run order
# keeps that mix, so a night that stops early is still balanced. -> results/caption_census
#   OUT  output folder (default results/caption_census). A folder that already has captions is refused; for another
#        set use a new one, e.g. OUT=results/caption_census2: the files of results/caption_census are then excluded.
set -euo pipefail
cd "$(dirname "$0")/../.."
CENSUS=${CENSUS:-/media/dmytro-hilei/40B0-A677/musicar/data/datasets/census}
OUT=${OUT:-results/caption_census}
if [ -s "$OUT/haiku.jsonl" ]; then
    echo "$OUT has captions (haiku.jsonl): prepare.py would rewrite its facts. Set OUT to a new folder." >&2; exit 1
fi
EXTRA=()
for d in results/caption_census*; do
    if [ -f "$d/files.jsonl" ] && [ "$d" != "$OUT" ]; then EXTRA+=("$d/files.jsonl"); fi
done
mkdir -p "$OUT"
.venv/bin/python tools/caption_pilot/prepare.py --out "$OUT" --n "${N:-45000}" --pilot "${N:-45000}" \
    --strata midicaps=0.4,styles=0.4,other=0.2 --census "$CENSUS" --workers 8 --max-seconds 900 \
    --exclude results/caption_pilot/files.jsonl results/caption_night/captioned_files.jsonl "${EXTRA[@]}" "$@" \
    2>&1 | tee "$OUT/prepare.log"
echo "exit ${PIPESTATUS[0]}" >> "$OUT/prepare.log"
