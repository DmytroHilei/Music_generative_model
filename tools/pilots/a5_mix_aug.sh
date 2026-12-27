#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Pilot A5 (2026-12-20), 10x384 (19.8M), 160M notes per run, recipe of config/pretrain/scale_ladder.py.
# Part 1, piano share of the mixture: GigaMIDI replay store (multi-instrument, 168M notes) + Aria piano store, random
# windows; scored on the GigaMIDI held-out set (main) and on the held-out piano files ("piano" in the log line).
#   mix_p0   GigaMIDI only        mix_p30   30% of the windows from piano        mix_p60   60%
# Part 2, the two augmentations of the November study on fresh data (they were measured on repeated data only): one
# pass over the GigaMIDI replay store.
#   aug_ctrl   none     aug_dyn   velocity shift per window     aug_family   instruments permuted within their
#   GM family     aug_both   the two together
#   systemd-run --user --unit=pilot-a5 --collect -p ManagedOOMPreference=avoid --working-directory="$PWD" \
#       systemd-inhibit --what=handle-lid-switch:sleep:idle --who=pilot-a5 --why="pilot a5" tools/pilots/a5_mix_aug.sh
# WAIT_UNIT=pilot-a4: start only when that user unit has ended. SMOKE=1: 10 steps, tiny model, CPU.
set -uo pipefail
cd "$(dirname "$0")/../.."
MAIN="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
PY=${PY:-.venv-cuda/bin/python}
[ -x "$PY" ] || PY="$MAIN/.venv-cuda/bin/python"
if [ -n "${WAIT_UNIT:-}" ]; then
    while systemctl --user is-active -q "$WAIT_UNIT"; do sleep 30; done
fi
ITERS=${ITERS:-4883}                    # x 32,768 notes = 160M
TAG=a5
SIZE=(--n_layer=10 --n_embd=384 --n_head=6 --batch_size=4 --gradient_accumulation_steps=4 --fp8=False --compile=True)
if [ "${SMOKE:-0}" = 1 ]; then
    ITERS=10; TAG=a5smoke
    export CUDA_VISIBLE_DEVICES=
    SIZE=(--n_layer=2 --n_embd=64 --n_head=2 --block_size=256 --batch_size=2 --gradient_accumulation_steps=1
          --device=cpu --fp8=False --compile=False --muon_bf16=False --eval_iters=2 --num_workers=2 --warmup_iters=2)
fi
LOG=logs/pilots
mkdir -p $LOG
GIGA=store:data/cache/gigamidi_replay
COMMON=(config/pretrain/scale_ladder.py --val_csv_path=store:data/cache/gigamidi_heldout "${SIZE[@]}"
        --always_save_checkpoint=True --max_iters="$ITERS" --lr_decay_iters="$ITERS" --eval_interval=$((ITERS / 4)))
PIANO_VAL=(--val_extra=piano=store:data/cache/ariafrac)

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

run mix_p0 --csv_path=$GIGA "${PIANO_VAL[@]}"
run mix_p30 --csv_path=$GIGA,store:data/cache/aria --source_weights=0.7,0.3 --train_file_frac=1,0.98 "${PIANO_VAL[@]}"
run mix_p60 --csv_path=$GIGA,store:data/cache/aria --source_weights=0.4,0.6 --train_file_frac=1,0.98 "${PIANO_VAL[@]}"
ONE=(--csv_path=$GIGA --one_pass=True --boundary_frac=0)
run aug_ctrl "${ONE[@]}"
run aug_dyn "${ONE[@]}" --hypothesis=aug_dyn:shift=4
run aug_family "${ONE[@]}" --hypothesis=aug_family:rows=0.5
run aug_both "${ONE[@]}" "--hypothesis=stack:parts=aug_dyn/shift=4;aug_family/rows=0.5"
echo "A5 END $(date '+%F %T')" | tee -a $LOG/$TAG.log
