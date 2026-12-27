#!/bin/bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Healing pass of musicar-L-caption v2 (config/f1/f1_heal.py: 300 it at block 2048 from enc_clamp3_t2_key), then the
# card evals: held-out CE at block 2048, text gain per position, text_eval cfg 1 / 2 and length control (the decision
# point), then the MidiCaps test captions (first 200) and the 28-caption text head-to-head (16 pieces each).
# Results in results/key_run/clamp3_t2_heal (+ text_eval / midicaps / heal_card), uploaded with ckpt.py --run key.
# env: MICRO (4; 2 after a CUDA OOM)
cd ~/music
PY=.venv/bin/python
export HF_HUB_DISABLE_XET=1
OUT=results/key_run; A=clamp3_t2_heal; D=checkpoints/enc_$A; R=$OUT/$A; C=$OUT/heal_card
mkdir -p $R $C
step() { echo "=== [heal $(date +%T)] $*" | tee -a $OUT/steps.log; }
upload() { $PY cloud/sync/ckpt.py results --run key --post-run-dir $OUT >> $C/upload.log 2>&1; }

train() {
    $PY train.py config/f1/f1.py config/f1/f1_cap.py config/f1/f1_enc.py config/f1/f1_heal.py --text_encoder=clamp3 \
        --text_train_layers=2 --batch_size=$1 --gradient_accumulation_steps=$((32 / $1)) --act_ckpt=0 \
        --eval_iters=$(( (100 + $1 - 1) / $1 )) > $R/train.log 2>&1
}
MICRO=${MICRO:-4}
step "$A: 300 it at block 2048 from checkpoints/enc_clamp3_t2_key, micro $MICRO"
train $MICRO; code=$?
if [ $code != 0 ] && grep -q "CUDA OOM\|OutOfMemory" $R/train.log; then
    MICRO=2; step "CUDA OOM: micro 2"; rm -rf $D; train 2; code=$?
fi
step "train: exit $code"
tr '\r' '\n' < $R/train.log | grep -E "^step [0-9]+:" | cut -c1-600 > $R/steps.txt
cut -c1-300 $R/steps.txt | sed 's/^/    /' | tee -a $OUT/steps.log
[ -s $D/model_bf16.pt ] || { step "no weights"; upload; exit 1; }
ln -f $D/model_bf16.pt $R/model_bf16.pt

step "$A: held-out CE at block 2048"
$PY train.py config/f1/f1.py --init_ckpt=$D/model_bf16.pt --text_encoder=clamp3 --eval_only=True --batch_size=8 \
    --act_ckpt=0 --wandb_log=False --save_every=0 --save_pre_cooldown=False --ckpt_interval_min=0 \
    --out_dir=checkpoints/enc_eval2048 > $R/eval2048.log 2>&1
step "eval2048: exit $?"
tr '\r' '\n' < $R/eval2048.log | grep -E "^step 0:" | cut -c1-300 | sed 's/^/    /' | tee -a $OUT/steps.log

step "$A: text gain per position, text_eval cfg 1 / 2 and length control"
$PY eval/probes/opening_gain.py $D --windows 200 --device cuda > $R/opening_gain.txt 2>&1
grep -E "^ *0-31 " $R/opening_gain.txt | sed 's/^/    0-31: /' | tee -a $OUT/steps.log
$PY eval/compare/length_follow.py --checkpoints $D --lengths 30,60,120 --rows 32 --out $C/length_follow \
    > $C/length_follow.log 2>&1 &
P1=$!
$PY eval/compare/text_eval.py --checkpoints $D --cfg 1,2 --out $OUT/text_eval > $R/text_eval.log 2>&1
step "text_eval: exit $?"
grep -E "^\| enc_$A " $OUT/text_eval/summary.md | head -2 | sed 's/^/    /' | tee -a $OUT/steps.log
wait $P1; step "length control: exit $?"
tail -6 $C/length_follow.log | sed 's/^/    /' | tee -a $OUT/steps.log
upload; step "decision evals uploaded"

step "$A: MidiCaps test captions (first 200) and the text head-to-head (16 per caption)"
$PY eval/compare/head2head.py ours --system f1 --task text --name f1v2h --samples 16 --set checkpoint=$D \
    > $C/text_gen.log 2>&1 &
P2=$!
$PY eval/compare/head2head.py ours --system f1 --task midicaps --name enc_$A --prompts 200 --set checkpoint=$D \
    > $R/midicaps_gen.log 2>&1
step "midicaps generation: exit $?"
wait $P2; step "text generation: exit $?"
$PY eval/compare/h2h_midicaps.py score --first 200 --draws 2000 > $R/midicaps_score.log 2>&1
cp results/head2head/midicaps/scores_first200.* $OUT/ 2>/dev/null
mkdir -p $OUT/midicaps && cp -r results/head2head/midicaps/enc_$A $OUT/midicaps/ 2>/dev/null
grep -E "^\| (enc_$A|enc_clamp3_t2_key|f1|midi_llm) \|" $OUT/scores_first200.md | head -4 | cut -c1-250 \
    | sed 's/^/    /' | tee -a $OUT/steps.log
$PY eval/compare/head2head.py score --task text --out scores_text_v2h > $C/text_score.log 2>&1
cp results/head2head/scores_text_v2h.* $C/ 2>/dev/null
grep -E "^\| (f1|f1v2|f1v2h|midi_llm) \|" $C/scores_text_v2h.md | sed 's/^/    /' | tee -a $OUT/steps.log
upload; step "done, uploaded"
