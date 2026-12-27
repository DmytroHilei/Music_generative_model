#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# DPO sweep 1 (laptop GPU, 8 GB): build the pairs from never-trained GigaMIDI validation pieces (rl/select_pieces.py
# lists), evaluate the reference, then train + drift-evaluate each (beta, lr) arm on the 40 / 40 / 20 mix
# (self-play no caption / self-play with the piece's MidiCaps caption / caption-check pairs), continuation 512 notes.
# Steps whose output exists are skipped (rerun = resume). Arm checkpoints are deleted after their eval (disk);
# the winner is retrained (~30 min). ARMS="b10_lr1e-6 ..." picks arms.
#
#   systemd-run --user --scope -p MemoryMax=14G -p ManagedOOMPreference=avoid bash rl/sweep.sh
set -u
cd "$(dirname "$0")/.."
REPO=/home/dmytro-hilei/pythonProjects/MusicAutoregresiveModel
PY=$REPO/.venv-cuda/bin/python
export PYTHONPATH=.:$REPO/logs/gen_search/textpkgs:${AOPKGS:-$REPO/logs/rl/aopkgs}
D=${DPO_DIR:-/media/dmytro-hilei/40B0-A677/musicar/data/dpo}
L=$D/lists
CK=${CK_DIR:-$REPO/checkpoints/dpo}
LOG=$D/sweep1.log
mkdir -p "$CK"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
step() {  # step <done-file> <cmd...>
  local done=$1; shift
  if [ -e "$done" ]; then say "skip $(basename "$(dirname "$done")")/$(basename "$done")"; return 0; fi
  say "run $*"
  "$@" >> "$LOG.detail" 2>&1; local rc=$?
  say "rc $rc"
  return $rc
}

step $D/eval/pairs.npz $PY rl/real_cont_pairs.py --files $L/eval.jsonl --n-prompts 200 --samples 1 --no-caption \
  --seed 1 --out $D/eval || exit 1
step $D/sp_nocap/pairs.npz $PY rl/real_cont_pairs.py --files $L/pool_nocap.jsonl --n-prompts 1000 --samples 2 \
  --seed 2 --out $D/sp_nocap || exit 1
step $D/sp_cap/pairs.npz $PY rl/real_cont_pairs.py --files $L/pool_cap.jsonl --n-prompts 1000 --samples 2 \
  --seed 3 --out $D/sp_cap || exit 1
step $D/cap_check/pairs.npz $PY rl/caption_pairs.py --captions $L/check_captions.jsonl --n 1250 --samples 4 \
  --seed 4 --out $D/cap_check || exit 1

step $D/sweep1/ref/eval.json $PY rl/eval_dpo.py --model musicar-L-caption --pairs $D/eval --out $D/sweep1/ref

PAIRS=$D/sp_nocap:2000,$D/sp_cap:2000,$D/cap_check:1000
for arm in ${ARMS:-b10_lr1e-6 b30_lr1e-6 b100_lr1e-6 b10_lr3e-6 b30_lr3e-6 b100_lr3e-6}; do
  beta=${arm#b}; beta=${beta%%_*}; lr=${arm#*_lr}
  out=$CK/$arm
  step $D/sweep1/$arm/train.done bash -c "$PY rl/train_dpo.py --pairs $PAIRS --beta $beta --lr $lr --alpha 1 \
    --batch 32 --epochs 1 --eval-every 40 --out $out && mkdir -p $D/sweep1/$arm && cp $out/log.jsonl $out/args.json \
    $D/sweep1/$arm/ && touch $D/sweep1/$arm/train.done" || continue
  step $D/sweep1/$arm/eval.json $PY rl/eval_dpo.py --model $out --pairs $D/eval --out $D/sweep1/$arm
  [ -e $D/sweep1/$arm/eval.json ] && rm -f $out/model_bf16.pt
done
$PY rl/sweep_summary.py $D/sweep1 | tee -a "$LOG"
say "sweep done"
