#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Pilot A1 (2026-12-20): depth vs width at equal size. Three shapes of ~19.8M parameters (width / depth 38, 64, 80),
# each one pass over 160M notes of the Aria piano store on the laptop GPU (BF16, ~27 min per run), scored on a
# held-out 2% of the store's files (data/cache/ariaheld_validation, left out of training by the skip list).
#   systemd-run --user --unit=pilot-a1 --collect -p ManagedOOMPreference=avoid --working-directory="$PWD" \
#       systemd-inhibit --what=handle-lid-switch:sleep:idle --who=pilot-a1 --why="pilot a1" tools/pilots/a1_depth_width.sh
# Logs: logs/pilots/a1.log (one line per run), logs/pilots/a1_<shape>.log; a finished arm is skipped on a restart.
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-.venv-cuda/bin/python}
# in a git worktree the environment lives in the main checkout
[ -x "$PY" ] || PY="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv-cuda/bin/python"
LOG=logs/pilots
mkdir -p $LOG
ITERS=${ITERS:-4883}                    # x 32,768 notes = 160M
COMMON=(config/pretrain/scale_ladder.py --csv_path=store:data/cache/aria --val_csv_path=store:data/cache/ariaheld
        --one_pass=True --one_pass_skip=data/cache/aria_pilot_skip.txt --boundary_frac=0 --batch_size=4
        --gradient_accumulation_steps=4 --max_iters="$ITERS" --lr_decay_iters="$ITERS"
        --eval_interval=$((ITERS / 8)) --fp8=False --compile=True --always_save_checkpoint=True)
for arm in "10 384 6" "7 448 7" "6 480 8"; do      # layers, width, heads: 19.79M / 19.78M / ~19.6M
    read -r L D H <<< "$arm"
    name=a1_${L}x${D}
    if grep -q '^DONE' "$LOG/$name.rc" 2>/dev/null; then
        echo "skip $name (done)" | tee -a $LOG/a1.log
        continue
    fi
    echo "=== $(date '+%F %T') $name" | tee -a $LOG/a1.log
    "$PY" train.py "${COMMON[@]}" --n_layer="$L" --n_embd="$D" --n_head="$H" --out_dir="checkpoints/pilot_$name" \
        > "$LOG/$name.log" 2>&1
    rc=$?
    if [ $rc = 0 ]; then echo "DONE rc=0" > "$LOG/$name.rc"; else echo "FAILED rc=$rc" > "$LOG/$name.rc"; fi
    echo "$(date '+%F %T') $name rc=$rc $(grep -o 'step [0-9]*: train loss.*' "$LOG/$name.log" | tail -1 | cut -c1-170)" \
        | tee -a $LOG/a1.log
done
echo "A1 END $(date '+%F %T')" | tee -a $LOG/a1.log
