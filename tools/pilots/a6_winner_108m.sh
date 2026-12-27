#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Pilot A6 (planned 2026-12-20): do the A2 / A4 / A5 winners hold at 108M? Two runs of 14x768 (107M), 320M notes each
# (3 notes / parameter, ~3.5 h per run on the laptop GPU without FP8), on the A5 mixture (GigaMIDI replay store +
# Aria piano), random windows (half at piece starts, short files padded: captions and tables need one file per window).
#   base   the recipe without the winners
#   win    the same + every winner of A2 / A4 / A5 at once (a failure here is split in R2)
# Main val = the GigaMIDI held-out set; "piano" = the held-out Aria files. Read: both CE, and for the win arm also
# nocond / text_none / tab_none CE (the model without its inputs). Pass: the win arm's gain >= ~0.017 (the 108M
# threshold of the November study) and not smaller than at 20M.
# The winners are written after reading A2 / A4 / A5 into logs/pilots/a6_winners.env (sourced), e.g.
#   PIANO=0.3                                  # source weight of the piano store (both arms)
#   BASE_ARGS=""                               # extra train.py options of the base arm
#   WIN_ARGS="--tables=data/labels --table_names=genre,key --text_encoder=clamp3 --captions=data/labels \
#             --text_prefix=16 --hypothesis=aug_dyn:shift=4"
# Without that file A6 refuses to start. GPU memory (8 GB laptop) is untested at 107M with the text encoder on the
# GPU: if the win arm runs out, add --text_encoder_device=cpu to WIN_ARGS. Tables of the stores: tools/pilots/build_tables.py (gigamidi_replay_train,
# gigamidi_heldout_validation, aria_train, ariafrac_validation, all with --classes-from aria_train.tables.json).
#   systemd-run --user --unit=pilot-a6 --collect -p ManagedOOMPreference=avoid -p MemoryMax=20G \
#       --working-directory="$PWD" systemd-inhibit --what=handle-lid-switch:sleep:idle --who=pilot-a6 \
#       --why="pilot a6" tools/pilots/a6_winner_108m.sh
# PILOT_ROOT: the checkout whose data/, logs/ and checkpoints/ to use (default: this script's repo).
# WAIT_UNIT: start only when that user unit has ended. SMOKE=1: 10 steps, tiny model, CPU.
set -uo pipefail
cd "${PILOT_ROOT:-$(dirname "$0")/../..}"
MAIN="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
PY=${PY:-.venv-cuda/bin/python}
[ -x "$PY" ] || PY="$MAIN/.venv-cuda/bin/python"
export PYTHONPATH="$MAIN/logs/gen_search/textpkgs${PYTHONPATH:+:$PYTHONPATH}"
export MUSICAR_CACHE="${MUSICAR_CACHE:-$PWD/data/cache/musicar_cache}" HF_HUB_OFFLINE=1
LOG=logs/pilots
WINNERS=${WINNERS:-$LOG/a6_winners.env}
[ -f "$WINNERS" ] || { echo "no $WINNERS: write the A2 / A4 / A5 winners first (see the header)" >&2; exit 2; }
PIANO=0.3; BASE_ARGS=""; WIN_ARGS=""
# shellcheck disable=SC1090
source "$WINNERS"
if [ -n "${WAIT_UNIT:-}" ]; then
    while systemctl --user is-active -q "$WAIT_UNIT"; do sleep 30; done
fi
ITERS=${ITERS:-9766}                    # x 32,768 notes = 320M
TAG=a6
SIZE=(--n_layer=14 --n_embd=768 --n_head=12 --batch_size=4 --gradient_accumulation_steps=4 --fp8=False --compile=True)
if [ "${SMOKE:-0}" = 1 ]; then
    ITERS=10; TAG=a6smoke
    export CUDA_VISIBLE_DEVICES=
    SIZE=(--n_layer=2 --n_embd=64 --n_head=2 --block_size=256 --batch_size=2 --gradient_accumulation_steps=1
          --device=cpu --fp8=False --compile=False --muon_bf16=False --eval_iters=2 --num_workers=2 --warmup_iters=2)
fi
mkdir -p $LOG
GIGA_W=$(python3 -c "print(round(1 - $PIANO, 4))")
COMMON=(config/pretrain/scale_ladder.py --csv_path=store:data/cache/gigamidi_replay,store:data/cache/aria
        --source_weights="$GIGA_W,$PIANO" --train_file_frac=1,0.98 --pack_short=False --pad_short=True
        --boundary_frac=0.5 --val_csv_path=store:data/cache/gigamidi_heldout --val_extra=piano=store:data/cache/ariafrac
        "${SIZE[@]}" --always_save_checkpoint=True --max_iters="$ITERS" --lr_decay_iters="$ITERS"
        --eval_interval=$((ITERS / 4)))

run() {  # run NAME ARGS...
    local name=${TAG}_$1; shift
    if grep -q '^DONE' "$LOG/$name.rc" 2>/dev/null; then
        echo "skip $name (done)" | tee -a $LOG/$TAG.log
        return 0
    fi
    echo "=== $(date '+%F %T') $name: $*" | tee -a $LOG/$TAG.log
    "$PY" train.py "${COMMON[@]}" "$@" --out_dir="checkpoints/pilot_$name" > "$LOG/$name.log" 2>&1
    local rc=$?
    if [ $rc = 0 ]; then echo "DONE rc=0" > "$LOG/$name.rc"; else echo "FAILED rc=$rc" > "$LOG/$name.rc"; fi
    echo "$(date '+%F %T') $name rc=$rc $(tr '\r' '\n' < "$LOG/$name.log" | grep -o 'step [0-9]*: train loss.*' \
        | tail -1 | cut -c1-420)" | tee -a $LOG/$TAG.log
    return $rc
}

# shellcheck disable=SC2086
run base $BASE_ARGS
# shellcheck disable=SC2086
run win $WIN_ARGS
echo "A6 END $(date '+%F %T')" | tee -a $LOG/$TAG.log
