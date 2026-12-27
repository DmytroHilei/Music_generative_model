#!/bin/bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Encoder comparison of the F1 caption phase on one instance (2026-12-09; config/f1/f1_enc.py). The same caption phase
# from the long run's final weights without transposition (the key fix) per arm, then the evals per arm, results
# uploaded to <user>/enc-results after every arm. Needs: setup_instance.sh with the F1 stores, then from the laptop
# cloud/run/f1_ship.sh code and cloud/run/enc_ship.sh (checkpoints/f1/model_bf16.pt + the MidiCaps eval files).
#   setsid nohup bash cloud/campaigns/encoders/enc_all.sh > logs/enc_all.log 2>&1 < /dev/null &
# Arms (ARMS, in order):
#   labse      frozen LaBSE (every run so far): the key fix alone
#   labse_t2   LaBSE, top 2 of 12 layers trained
#   clamp3_t2  CLaMP 3 C2's text tower (XLM-R base, trained against MIDI), top 2 of 12 trained
#   qwen3e_t3  Qwen3-Embedding-0.6B, top 3 of 28 trained
#   <arm>_key  (not in the default list) labse_key / labse_t2_key / clamp3_t2_key / qwen3e_t3_key: the same with
#              transposition +-5 and, since 2026-12-10, the key name moved with it (StoreCaptions.caption_shifted);
#              labse_key runs 1,200 it whatever ITERS is (vs labse: the key fix alone at equal length)
# New encoders start from adapters distilled to the LaBSE ones (tools/text/adapter_distill.py, ~10 min each).
# Evals per arm: held-out CE at block 2048, text gain per position after BOS (opening_gain), text_eval cfg 1 / 2,
# the first H2H_PROMPTS MidiCaps test captions (tempo / key / instruments; scores_first<N> with the released f1_cap,
# MIDI-LLM, Text2midi on the same rows). A step that fails is logged and the next one runs.
# env: ARMS, ITERS (1200), H2H_PROMPTS (200), MICRO (skips the micro-batch probe), OUT (results/enc_cmp), RUN (enc:
# the Hub results repo <user>/<RUN>-results), AUTO_STOP=1 (cloud/secrets.env): stop the instance at the end.
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
OUT=${OUT:-results/enc_cmp}
RUN=${RUN:-enc}
mkdir -p $OUT logs
[ -f cloud/secrets.env ] && { set -a; source cloud/secrets.env; set +a; }
export HF_HUB_DISABLE_XET=1  # xet fails on big files (2026-10-27, 11-21)
ARMS=${ARMS:-"labse labse_t2 clamp3_t2 qwen3e_t3"}
ITERS=${ITERS:-1200}
H2H=${H2H_PROMPTS:-200}
F1=checkpoints/f1/model_bf16.pt
step() { echo "=== [enc $(date +%T)] $*" | tee -a $OUT/steps.log; }
ended() { echo "    exit $1 $(date +%T)" | tee -a $OUT/steps.log; }
upload() { $PY cloud/sync/ckpt.py results --run $RUN --post-run-dir $OUT >> $OUT/upload.log 2>&1; }

spec() {  # arm -> ENC LAYERS INIT EXTRA IT
    EXTRA=""
    IT=$ITERS
    case ${1%_key} in
        labse)     ENC=sentence-transformers/LaBSE; LAYERS=0; INIT=$F1 ;;
        labse_t2)  ENC=sentence-transformers/LaBSE; LAYERS=2; INIT=$F1 ;;
        clamp3_t2) ENC=clamp3; LAYERS=2; INIT=checkpoints/f1_clamp3/model_bf16.pt ;;
        qwen3e_t3) ENC=Qwen/Qwen3-Embedding-0.6B; LAYERS=3; INIT=checkpoints/f1_qwen3e/model_bf16.pt ;;
        *) echo "unknown arm $1"; return 1 ;;
    esac
    [[ $1 == *_key ]] && EXTRA="--aug_transpose=-5,5"
    [ "$1" = labse_key ] && IT=1200
    return 0
}

[ -s $F1 ] || { step "no $F1 (cloud/run/enc_ship.sh)"; exit 1; }
[ -s results/head2head/midicaps/prompts.json ] || step "no results/head2head/midicaps: the MidiCaps eval will fail"
step "arms: $ARMS, $ITERS it each, MidiCaps eval on the first $H2H captions"

# 1. adapters for the new encoders
for a in $ARMS; do
    spec $a || continue
    [ "$INIT" = "$F1" ] && continue
    [ -s $INIT ] && { step "distill $a: $INIT exists"; continue; }
    step "distill $a: adapters for $ENC"
    $PY tools/text/adapter_distill.py config/f1/f1.py config/f1/f1_cap.py --init $F1 --encoder $ENC --out $INIT \
        --steps 2000 --batch 64 > $OUT/distill_$a.log 2>&1
    ended $?
    grep -E "held-out|step 2000" $OUT/distill_$a.log | sed 's/^/    /' | tee -a $OUT/steps.log
done

# 2. the micro-batch: the largest that runs 10 steps of the heaviest arm (all arms use it: same batches)
HEAVY=$(for a in qwen3e_t3 clamp3_t2 labse_t2 labse; do [[ " ${ARMS//_key/} " == *" $a "* ]] && { echo $a; break; }; done)
spec $HEAVY
MICRO=${MICRO:-}
for m in $([ -z "$MICRO" ] && echo 32 16 8 4); do
    log=$OUT/probe_m$m.log
    rm -rf checkpoints/enc_probe
    $PY train.py config/f1/f1.py config/f1/f1_cap.py config/f1/f1_enc.py --init_ckpt=$INIT --text_encoder=$ENC \
        --text_train_layers=$LAYERS --out_dir=checkpoints/enc_probe --batch_size=$m --gradient_accumulation_steps=$((128 / m)) \
        --act_ckpt=0 --max_iters=10 --lr_decay_iters=10 --warmup_iters=2 --eval_interval=100000 --eval_iters=1 \
        --save_every=0 --ckpt_interval_min=0 --always_save_checkpoint=False --wandb_log=False > $log 2>&1
    code=$?
    rm -rf checkpoints/enc_probe
    if [ $code = 0 ] && ! grep -q "CUDA OOM" $log; then MICRO=$m; break; fi
    step "probe micro $m ($HEAVY): exit $code$(grep -q 'CUDA OOM' $log && echo ', CUDA OOM')"
done
[ -n "$MICRO" ] || { step "no micro-batch ran ($OUT/probe_m*.log)"; upload; exit 1; }
step "micro $MICRO x $((128 / MICRO)) ($HEAVY: $(tr '\r' '\n' 2>/dev/null < $OUT/probe_m$MICRO.log | grep -oE 'ms=[0-9]+' | tail -1))"

# 3. per arm: the phase, then its evals
for a in $ARMS; do
    spec $a || continue
    D=checkpoints/enc_$a
    mkdir -p $OUT/$a
    if [ ! -s $D/model_bf16.pt ] || ! grep -q "^step $((IT - 1)):" $OUT/$a/steps.txt 2>/dev/null; then
        rm -rf $D
        step "$a: $ENC, top $LAYERS layers trained, $IT it from $INIT $EXTRA"
        $PY train.py config/f1/f1.py config/f1/f1_cap.py config/f1/f1_enc.py --init_ckpt=$INIT --text_encoder=$ENC \
            --text_train_layers=$LAYERS --out_dir=$D --wandb_run_name=enc-$a --max_iters=$IT --lr_decay_iters=$IT \
            --batch_size=$MICRO --gradient_accumulation_steps=$((128 / MICRO)) --act_ckpt=0 \
            --eval_iters=$(( (400 + MICRO - 1) / MICRO )) $EXTRA > $OUT/$a/train.log 2>&1
        ended $?
        tr '\r' '\n' < $OUT/$a/train.log | grep -E "^step [0-9]+:" | cut -c1-600 > $OUT/$a/steps.txt
        cut -c1-300 $OUT/$a/steps.txt | sed 's/^/    /' | tee -a $OUT/steps.log
    fi
    [ -s $D/model_bf16.pt ] || { step "$a: no weights, evals skipped"; upload; continue; }
    ln -f $D/model_bf16.pt $OUT/$a/model_bf16.pt

    step "$a: held-out CE at block 2048"
    $PY train.py config/f1/f1.py --init_ckpt=$D/model_bf16.pt --text_encoder=$ENC --eval_only=True --batch_size=8 \
        --act_ckpt=0 --wandb_log=False --save_every=0 --save_pre_cooldown=False --ckpt_interval_min=0 \
        --out_dir=checkpoints/enc_eval2048 > $OUT/$a/eval2048.log 2>&1
    ended $?
    tr '\r' '\n' < $OUT/$a/eval2048.log | grep -E "^step 0:" | cut -c1-300 | sed 's/^/    /' | tee -a $OUT/steps.log

    step "$a: text gain per position after BOS"
    $PY eval/probes/opening_gain.py $D --windows 200 --device cuda > $OUT/$a/opening_gain.txt 2>&1
    ended $?
    grep -E "^ *0-31 " $OUT/$a/opening_gain.txt | sed 's/^/    0-31: /' | tee -a $OUT/steps.log

    step "$a: text_eval cfg 1 / 2"
    $PY eval/compare/text_eval.py --checkpoints $D --cfg 1,2 --out $OUT/text_eval > $OUT/$a/text_eval.log 2>&1
    ended $?

    step "$a: MidiCaps test captions, first $H2H"
    $PY eval/compare/head2head.py ours --system f1 --task midicaps --name enc_$a --prompts $H2H \
        --set checkpoint=$D > $OUT/$a/midicaps_gen.log 2>&1
    ended $?
    $PY eval/compare/h2h_midicaps.py score --first $H2H --draws 2000 > $OUT/$a/midicaps_score.log 2>&1
    cp results/head2head/midicaps/scores_first$H2H.* $OUT/ 2>/dev/null
    mkdir -p $OUT/midicaps && cp -r results/head2head/midicaps/enc_$a $OUT/midicaps/ 2>/dev/null
    grep -E "^\| (enc_$a|f1|midi_llm) \|" $OUT/scores_first$H2H.md 2>/dev/null | head -3 | cut -c1-250 \
        | sed 's/^/    /' | tee -a $OUT/steps.log
    upload
done

step "done"
touch $OUT/DONE
upload
[ "${AUTO_STOP:-0}" = 1 ] && $PY cloud/sync/ckpt.py results --run $RUN --auto-stop >> $OUT/upload.log 2>&1
