#!/bin/bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# The model-card evals of musicar-L-caption v2 (2026-12-10) that cloud/campaigns/encoders/enc_all.sh does not run, started next to
# it: waits for the arm's weights, then in parallel (1) the text head-to-head (28 captions x 16 pieces, --system f1 at
# 60 s, as published for v1) scored with every stored system, (2) length control at 30 / 60 / 120 s, 32 rows each.
# Outputs in results/key_run/card, uploaded to <user>/key-results.
#   setsid nohup bash bench/models/key_card_evals.sh > logs/key_card_evals.log 2>&1 < /dev/null &
# env: ARM (clamp3_t2_key), OUT (results/key_run)
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
ARM=${ARM:-clamp3_t2_key}
OUT=${OUT:-results/key_run}
D=checkpoints/enc_$ARM
C=$OUT/card
mkdir -p $C
export HF_HUB_DISABLE_XET=1
step() { echo "=== [card $(date +%T)] $*" | tee -a $C/steps.log; }

step "waiting for $OUT/$ARM/model_bf16.pt (enc_all.sh links it when the phase ends)"
until [ -s $OUT/$ARM/model_bf16.pt ]; do sleep 60; done
step "weights there: text head-to-head and length control in parallel"

$PY eval/compare/head2head.py ours --system f1 --task text --name f1v2 --samples 16 --set checkpoint=$D > $C/text_gen.log 2>&1 &
P1=$!
$PY eval/compare/length_follow.py --checkpoints $D --lengths 30,60,120 --rows 32 --out $C/length_follow \
    > $C/length_follow.log 2>&1 &
P2=$!
wait $P1; step "text head-to-head generation: exit $?"
$PY eval/compare/head2head.py score --task text --out scores_text_v2 > $C/text_score.log 2>&1
step "text score: exit $?"
cp results/head2head/scores_text_v2.* $C/ 2>/dev/null
grep -E "^\| (system|f1v2|f1|midi_llm|text2midi) \|" $C/scores_text_v2.md 2>/dev/null | sed 's/^/    /' | tee -a $C/steps.log
wait $P2; step "length control: exit $?"
tail -12 $C/length_follow.log | sed 's/^/    /' | tee -a $C/steps.log
$PY cloud/sync/ckpt.py results --run key --post-run-dir $OUT >> $C/upload.log 2>&1
step "uploaded: exit $?"
