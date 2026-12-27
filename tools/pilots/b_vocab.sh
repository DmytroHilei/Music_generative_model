#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Pilot B (2026-12-21, plan B2 / B3 / B4): token format v0 vs v1 on the same files. 10x384 (19.8M), 160M notes per
# run, the A5 recipe (config/pretrain/scale_ladder.py, random windows, short files packed). Stores from
# tools/v1/pair_stores.py in PAIRS: <name>_v0 / <name>_v1, the same files in the same order, split by md5, so every
# arm of a pair has the same training and validation files.
#   g_v0     Galaxy (piano), format v0: gaps rounded to 20 ms one by one (the error sums up), tempo from track 0 only
#   g_v1     format v1 (absolute onsets rounded), no grid inputs                               (B4)
#   g_grid   v1 + beat / bar / tempo / meter / pedal inputs (timing kept where grid_share >= 0.8: 10.7% of Galaxy)
#   g_pedal  g_grid with pedal-extended durations (v1_duration=pedal)                         (B3)
#   g_v1len  g_v1 with v0's durations (note length rounded, not rounded end - rounded onset): tools/v1/swap_duration.py
#   m_v0 / m_v1 / m_grid    the same on GigaMIDI multi-instrument files (pair 'gigamidi', 120M training notes: ~1.3
#            passes in 160M; when its stores exist)
# Read: pitch and velocity CE across formats (the same notes); duration and delta_time CE only between v1 arms with
# the same durations (g_v1 / g_grid, m_v1 / m_grid); grid gain = v1 vs grid. Generation checks (onsets on the beat,
# listening) come after, from the checkpoints.
#   systemd-run --user --unit=pilot-b --collect -p ManagedOOMPreference=avoid -p MemoryMax=20G \
#       --working-directory="$PWD" systemd-inhibit --what=handle-lid-switch:sleep:idle --who=pilot-b \
#       --why="pilot b" tools/pilots/b_vocab.sh
# ARMS="g_v0 g_v1 ..." picks arms (default: every arm whose stores exist). WAIT_UNIT: start when that unit has ended.
# SMOKE=1: 10 steps, tiny model, CPU. PAIRS: the stores' folder (default <main checkout>/data/datasets/b_pairs).
set -uo pipefail
cd "$(dirname "$0")/../.."
MAIN="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
PY=${PY:-.venv-cuda/bin/python}
[ -x "$PY" ] || PY="$MAIN/.venv-cuda/bin/python"
PAIRS=${PAIRS:-$MAIN/data/datasets/b_pairs}
if [ -n "${WAIT_UNIT:-}" ]; then
    while systemctl --user is-active -q "$WAIT_UNIT"; do sleep 30; done
fi
ITERS=${ITERS:-4883}                    # x 32,768 notes = 160M
TAG=b
SIZE=(--n_layer=10 --n_embd=384 --n_head=6 --batch_size=4 --gradient_accumulation_steps=4 --fp8=False --compile=True)
if [ "${SMOKE:-0}" = 1 ]; then
    ITERS=10; TAG=bsmoke
    export CUDA_VISIBLE_DEVICES=
    SIZE=(--n_layer=2 --n_embd=64 --n_head=2 --block_size=256 --batch_size=2 --gradient_accumulation_steps=1
          --device=cpu --fp8=False --compile=False --muon_bf16=False --eval_iters=2 --num_workers=2 --warmup_iters=2)
fi
LOG=logs/pilots
mkdir -p $LOG
COMMON=(config/pretrain/scale_ladder.py "${SIZE[@]}" --always_save_checkpoint=True --max_iters="$ITERS"
        --lr_decay_iters="$ITERS" --eval_interval=$((ITERS / 4)))
GRID=(--grid=beat,bar,tempo,meter,pedal)

run() {  # run NAME ARGS...
    local name=${TAG}_$1; shift
    if grep -q '^DONE' "$LOG/$name.rc" 2>/dev/null; then
        echo "skip $name (done)" | tee -a $LOG/$TAG.log
        return 0
    fi
    echo "=== $(date '+%F %T') $name" | tee -a $LOG/$TAG.log
    "$PY" train.py "${COMMON[@]}" "$@" --out_dir="checkpoints/pilot_$name" > "$LOG/$name.log" 2>&1
    local rc=$?
    if [ $rc = 0 ]; then echo "DONE rc=0" > "$LOG/$name.rc"; else echo "FAILED rc=$rc" > "$LOG/$name.rc"; fi
    echo "$(date '+%F %T') $name rc=$rc $(tr '\r' '\n' < "$LOG/$name.log" | grep -o 'step [0-9]*: train loss.*' \
        | tail -1 | cut -c1-330)" | tee -a $LOG/$TAG.log
    return $rc
}

pair() {  # pair NAME -> train / val options of its v0 or v1 stores
    echo "--csv_path=store:$PAIRS/$1 --val_csv_path=store:$PAIRS/$1"
}

declare -A SPEC
SPEC[g_v0]="$(pair galaxy_v0)"
SPEC[g_v1]="$(pair galaxy_v1)"
SPEC[g_grid]="$(pair galaxy_v1) ${GRID[*]}"
SPEC[g_pedal]="$(pair galaxy_v1) ${GRID[*]} --v1_duration=pedal"
SPEC[g_v1len]="$(pair galaxy_v1len)"
SPEC[m_v0]="$(pair gigamidi_v0)"
SPEC[m_v1]="$(pair gigamidi_v1)"
SPEC[m_grid]="$(pair gigamidi_v1) ${GRID[*]}"
ALL="g_v0 g_v1 g_grid g_pedal g_v1len m_v0 m_v1 m_grid"
for a in ${ARMS:-$ALL}; do
    store=$(echo "${SPEC[$a]}" | grep -oE 'store:[^ ]+' | head -1 | sed 's/^store://')
    if [ ! -d "${store}_train" ]; then
        echo "skip ${TAG}_$a (no ${store}_train)" | tee -a $LOG/$TAG.log
        continue
    fi
    # shellcheck disable=SC2086
    run "$a" ${SPEC[$a]}
done
echo "B END $(date '+%F %T')" | tee -a $LOG/$TAG.log
