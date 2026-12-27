#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Pilot A4 (2026-12-20): per-file attribute vectors added at every position (MusicConfig.n_tab, train.py --tables).
# Same recipe as pilot A2 (10x384, 160M notes of the Aria piano store in random windows, no window conditions); the
# baseline without tables is A2's arm e. Tables from tools/pilots/build_tables.py: genre = one-hot of the Aria
# metadata genre (61% of the files, zeros = unknown), key = probabilities over the 24 keys from the notes.
#   g    genre only        k    key only        gk   genre + key
# Read in the last evaluation line of each log: CE with the file's own vector, "tab gain" = CE with another file's
# vector minus that, "vs none" = CE with zeros minus that (CE with zeros = tab_none CE: compare with A2's e), and
# the same over the first 128 notes of a piece ("early").
#   systemd-run --user --unit=pilot-a4 --collect -p ManagedOOMPreference=avoid --working-directory="$PWD" \
#       systemd-inhibit --what=handle-lid-switch:sleep:idle --who=pilot-a4 --why="pilot a4" tools/pilots/a4_tables.sh
# WAIT_UNIT=pilot-a2: start only when that user unit has ended. SMOKE=1: 10 steps, tiny model, CPU.
set -uo pipefail
cd "$(dirname "$0")/../.."
MAIN="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
PY=${PY:-.venv-cuda/bin/python}
[ -x "$PY" ] || PY="$MAIN/.venv-cuda/bin/python"
if [ -n "${WAIT_UNIT:-}" ]; then
    while systemctl --user is-active -q "$WAIT_UNIT"; do sleep 30; done
fi
ITERS=${ITERS:-4883}                    # x 32,768 notes = 160M
TAG=a4
SIZE=(--n_layer=10 --n_embd=384 --n_head=6 --batch_size=4 --gradient_accumulation_steps=4 --fp8=False --compile=True)
if [ "${SMOKE:-0}" = 1 ]; then
    ITERS=10; TAG=a4smoke
    export CUDA_VISIBLE_DEVICES=
    SIZE=(--n_layer=2 --n_embd=64 --n_head=2 --block_size=256 --batch_size=2 --gradient_accumulation_steps=1
          --device=cpu --fp8=False --compile=False --muon_bf16=False --eval_iters=2 --num_workers=2 --warmup_iters=2)
fi
LOG=logs/pilots
mkdir -p $LOG
COMMON=(config/pretrain/scale_ladder.py --csv_path=store:data/cache/aria --val_csv_path=store:data/cache/ariafrac
        --train_file_frac=0.98 --pack_short=False --pad_short=True --boundary_frac=0.5 --cond_inst=False --n_density=0
        "${SIZE[@]}" --always_save_checkpoint=True --max_iters="$ITERS" --lr_decay_iters="$ITERS"
        --eval_interval=$((ITERS / 4)) --tables=data/labels)
for arm in "g genre" "k key" "gk genre,key"; do
    read -r id names <<< "$arm"
    name=${TAG}_$id
    if grep -q '^DONE' "$LOG/$name.rc" 2>/dev/null; then
        echo "skip $name (done)" | tee -a $LOG/$TAG.log
        continue
    fi
    echo "=== $(date '+%F %T') $name" | tee -a $LOG/$TAG.log
    "$PY" train.py "${COMMON[@]}" --table_names="$names" --out_dir="checkpoints/pilot_$name" > "$LOG/$name.log" 2>&1
    rc=$?
    if [ $rc = 0 ]; then echo "DONE rc=0" > "$LOG/$name.rc"; else echo "FAILED rc=$rc" > "$LOG/$name.rc"; fi
    echo "$(date '+%F %T') $name rc=$rc $(tr '\r' '\n' < "$LOG/$name.log" | grep -o 'step [0-9]*: train loss.*' \
        | tail -1 | cut -c1-330)" | tee -a $LOG/$TAG.log
done
echo "A4 END $(date '+%F %T')" | tee -a $LOG/$TAG.log
