#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Pilot B read-out: each finished arm of tools/pilots/b_vocab.sh evaluated (train.py --eval_only, its own token format
# and inputs) on the validation files with a credible grid (grid_share >= 0.8: the timing inputs are known) and on the
# rest, from tools/v1/grid_val_split.py. One row per arm and part in logs/pilots/b_eval.tsv: CE total and per stream.
#   CKPTS=<folder with the pilot_b_* runs> tools/pilots/b_eval.sh
# ARMS picks arms (default: every arm with a checkpoint); rows already in the tsv are skipped. SMOKE=1: CPU, 2 batches,
# writes b_eval_smoke.tsv.
set -uo pipefail
cd "$(dirname "$0")/../.."
MAIN="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
PY=${PY:-.venv-cuda/bin/python}
[ -x "$PY" ] || PY="$MAIN/.venv-cuda/bin/python"
PAIRS=${PAIRS:-$MAIN/data/datasets/b_pairs}
CKPTS=${CKPTS:-checkpoints}
LOG=logs/pilots
mkdir -p $LOG
SIZE=(--n_layer=10 --n_embd=384 --n_head=6 --batch_size=4 --fp8=False --compile=False)
OUT=$LOG/b_eval.tsv
if [ "${SMOKE:-0}" = 1 ]; then
    export CUDA_VISIBLE_DEVICES=
    SIZE+=(--device=cpu --eval_iters=2 --num_workers=2 --muon_bf16=False)
    OUT=$LOG/b_eval_smoke.tsv
fi
[ -s $OUT ] || printf 'arm\tpart\tce\tpit\tvel\tdur\tdel\n' > $OUT
GRID="--grid=beat,bar,tempo,meter,pedal"
declare -A STORE EXTRA
STORE[g_v0]=galaxy_v0; STORE[g_v1]=galaxy_v1; STORE[g_grid]=galaxy_v1; STORE[g_pedal]=galaxy_v1
STORE[g_v1len]=galaxy_v1len
STORE[m_v0]=gigamidi_v0; STORE[m_v1]=gigamidi_v1; STORE[m_grid]=gigamidi_v1
EXTRA[g_grid]="$GRID"; EXTRA[g_pedal]="$GRID --v1_duration=pedal"; EXTRA[m_grid]="$GRID"
for a in ${ARMS:-g_v0 g_v1 g_grid g_pedal g_v1len m_v0 m_v1 m_grid}; do
    ck=$CKPTS/pilot_b_$a/model_bf16.pt
    [ -f "$ck" ] || { echo "skip $a (no $ck)"; continue; }
    store=${STORE[$a]}
    pair=${store%_v*}
    fmt=${store##*_}
    for part in grid free; do
        sub=$PAIRS/${pair}_${fmt}${part}
        [ -d "${sub}_validation" ] || { echo "skip $a $part (no ${sub}_validation: tools/v1/grid_val_split.py)"; continue; }
        grep -q "^$a	$part	" $OUT && { echo "skip $a $part (in $OUT)"; continue; }
        log=$LOG/b_eval_${a}_$part.log
        # shellcheck disable=SC2086
        "$PY" train.py config/pretrain/scale_ladder.py "${SIZE[@]}" --init_from=finetune --init_ckpt="$ck" \
            --eval_only=True --csv_path="store:$PAIRS/$store" --val_csv_path="store:$sub" ${EXTRA[$a]:-} \
            --out_dir=checkpoints/b_eval_tmp > "$log" 2>&1
        rc=$?
        line=$(tr '\r' '\n' < "$log" | grep -o 'step 0: train loss.*' | tail -1)
        row=$(echo "$line" | sed -nE 's/.* CE ([0-9.]+) \(pit ([0-9.]+) vel ([0-9.]+) dur ([0-9.]+) del ([0-9.]+)\).*/\1\t\2\t\3\t\4\t\5/p')
        if [ $rc != 0 ] || [ -z "$row" ]; then
            echo "FAILED $a $part rc=$rc (see $log)"
            continue
        fi
        printf '%s\t%s\t%s\n' "$a" "$part" "$row" | tee -a $OUT
    done
done
rm -rf checkpoints/b_eval_tmp
column -t $OUT
