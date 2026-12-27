#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Pilot A2 (2026-12-20): when and how the caption enters a model trained from scratch. 10x384 (19.8M), 160M notes of
# the Aria piano store in random windows (half at piece starts, short files padded), no window conditions, frozen
# CLaMP 3 text tower. Held-out set: data/cache/ariafrac_validation (tools/pilots/prep_aria_frac.py).
#   e    no text at all (baseline)
#   a    16 caption slots with captions from step 0
#   c0   16 slots, always the null caption (what the slots alone cost)
#   c    c0 up to the cooldown start, captions switched on for the cooldown (last 20%)
#   b    e's final weights + a caption phase of 977 it (AdamW 1e-4, adapter 10x): today's path, 120% of the compute
#   d    pooled caption vector added at every position from step 0 (T1, centered)
# Read in the last evaluation line of each log: CE with the own caption, text gain vs a shuffled caption, vs none,
# and the early gain (first 128 notes). CE without a caption = CE + "vs none".
#   systemd-run --user --unit=pilot-a2 --collect -p ManagedOOMPreference=avoid --working-directory="$PWD" \
#       systemd-inhibit --what=handle-lid-switch:sleep:idle --who=pilot-a2 --why="pilot a2" tools/pilots/a2_caption_slots.sh
# WAIT_UNIT=pilot-a1: start only when that user unit has ended (one training job on the GPU at a time).
# SMOKE=1: every arm for 10 steps with a tiny model on the CPU (checks the flags and the two-stage arms).
set -uo pipefail
cd "$(dirname "$0")/../.."
MAIN="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
PY=${PY:-.venv-cuda/bin/python}
[ -x "$PY" ] || PY="$MAIN/.venv-cuda/bin/python"
# .venv-cuda has no transformers: the text packages come from the CPU environment (logs/gen_search/textpkgs)
export PYTHONPATH="$MAIN/logs/gen_search/textpkgs${PYTHONPATH:+:$PYTHONPATH}"
export MUSICAR_CACHE="${MUSICAR_CACHE:-$PWD/data/cache/musicar_cache}" HF_HUB_OFFLINE=1
if [ -n "${WAIT_UNIT:-}" ]; then
    while systemctl --user is-active -q "$WAIT_UNIT"; do sleep 30; done
fi
ITERS=${ITERS:-4883}                    # x 32,768 notes = 160M
PHASE=$((ITERS / 5))                    # caption phase of arm b = the length of the cooldown
TAG=a2
SIZE=(--n_layer=10 --n_embd=384 --n_head=6 --batch_size=4 --gradient_accumulation_steps=4 --fp8=False --compile=True)
if [ "${SMOKE:-0}" = 1 ]; then
    ITERS=10; PHASE=4; TAG=a2smoke
    export CUDA_VISIBLE_DEVICES=
    SIZE=(--n_layer=2 --n_embd=64 --n_head=2 --block_size=256 --batch_size=2 --gradient_accumulation_steps=1
          --device=cpu --fp8=False --compile=False --muon_bf16=False --eval_iters=2 --num_workers=2 --warmup_iters=2)
fi
LOG=logs/pilots
mkdir -p $LOG
COMMON=(config/pretrain/scale_ladder.py --csv_path=store:data/cache/aria --val_csv_path=store:data/cache/ariafrac
        --train_file_frac=0.98 --pack_short=False --pad_short=True --boundary_frac=0.5 --cond_inst=False --n_density=0
        "${SIZE[@]}" --always_save_checkpoint=True)
FULL=(--max_iters="$ITERS" --lr_decay_iters="$ITERS" --eval_interval=$((ITERS / 4)))
TEXT=(--text_encoder=clamp3 --captions=data/labels)

run() {  # run NAME ARGS...: one train.py run; skipped when it finished before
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

run e "${FULL[@]}"
run a "${FULL[@]}" "${TEXT[@]}" --text_prefix=16 --caption_dropout=0.15
run c0 "${FULL[@]}" "${TEXT[@]}" --text_prefix=16 --caption_dropout=1.0 --save_pre_cooldown=True
if [ -f "checkpoints/pilot_${TAG}_c0/pre_cooldown.pt" ]; then
    mkdir -p "checkpoints/pilot_${TAG}_c"
    cp "checkpoints/pilot_${TAG}_c0/pre_cooldown.pt" "checkpoints/pilot_${TAG}_c/ckpt.pt"
    run c "${FULL[@]}" "${TEXT[@]}" --text_prefix=16 --caption_dropout=0.15 --init_from=resume
    rm -f "checkpoints/pilot_${TAG}_c/ckpt.pt"
else
    echo "c skipped: c0 left no pre_cooldown.pt" | tee -a $LOG/$TAG.log
fi
if [ -f "checkpoints/pilot_${TAG}_e/model_bf16.pt" ]; then
    run b "${TEXT[@]}" --text_prefix=16 --caption_dropout=0.15 --init_from=finetune \
        --init_ckpt="checkpoints/pilot_${TAG}_e/model_bf16.pt" --optimizer_name=adamw --learning_rate=1e-4 \
        --text_lr_mult=10 --warmup_iters=$((PHASE / 20 + 1)) --cooldown_frac=0.3 --max_iters="$PHASE" \
        --lr_decay_iters="$PHASE" --eval_interval=$((PHASE / 2))
else
    echo "b skipped: e left no model_bf16.pt" | tee -a $LOG/$TAG.log
fi
run d "${FULL[@]}" "${TEXT[@]}" --caption_dropout=0.15 --text_center=True
echo "A2 END $(date '+%F %T')" | tee -a $LOG/$TAG.log
