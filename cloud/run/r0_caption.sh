#!/bin/bash
# Plan R0 (context/retrain/gh200_retrain.md "R0", 2026-12-20): caption path and encoder arms on one rented 5090, the
# harness of cloud/run/enc_all.sh. Every arm = the F1 caption phase (config/f1/f1_cap.py + f1_enc.py: block 512, half
# the windows at piece starts, own WSD decay, 128 windows per step) for ITERS iterations from the long run's weights with
# CLaMP 3 adapters (checkpoints/f1_clamp3, distilled here if missing), the key fix (transposition +-5 with the key name
# moved), then the evals of enc_all.sh + the slot-distance probe. Results to <user>/<RUN>-results after every arm.
#   setsid nohup bash cloud/run/r0_caption.sh > logs/r0.log 2>&1 < /dev/null &
# Needs (as enc_all.sh): setup_instance.sh with the F1 stores (gigamidi / aria train, gigamidi_heldout, gigamidi_clean,
# aria validation, their labels), cloud/run/f1_ship.sh code, F1_WEIGHTS=hub cloud/run/enc_ship.sh (the MidiCaps eval
# files + results/caption_head/head.pt for c4); the F1 weights are pulled from the Hub here (sha256 checked).
# Runbook: cloud/README.md "R0".
# Arms (ARMS, in order; tier 1 = c0 c1 c3a c4, + c2 once written):
#   c0    the v2 recipe at ITERS: encoder top 2 trained, trunk trains (baseline)
#   c1    + the caption slots' own LoRA (rank 16) in every block, trunk frozen (MusicConfig.slot_lora)
#   c1b   c1 with the trunk trainable
#   c2    distance-free prefix attention: NOT WRITTEN; the slot-distance probe of musicar-L-caption v2 (2026-12-20)
#         read as redundancy, not distance (context/retrain/gh200_retrain.md "R0")
#   c3a   encoder top 6 trained
#   c3b   + 4 gated transformer layers over the caption tokens in the adapter (text_prefix_layers)
#   c4    + genre / key tables (zero init), tables of the stores built here (tools/pilots/build_tables.py
#         --classes-from aria); the caption -> table head next to the weights for the MidiCaps eval (text_eval
#         generates without tables: unknown there)
#   c5    32 caption slots instead of 16
#   c6    + hypothesis open_cf (counterfactual hinge on the first 128 notes): not runnable with trained encoder layers
#         (train.py refuses hypotheses there); needs eager encoding in that path first
#   cw    the winners: WIN_EXTRA (train.py options) and WIN_LAYERS (encoder layers trained, default 2)
# env: ARMS, ITERS (1200), H2H_PROMPTS (200), MICRO, OUT (results/r0), RUN (r0), AUTO_STOP=1, LORA_RANK (16).
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
OUT=${OUT:-results/r0}
RUN=${RUN:-r0}
mkdir -p $OUT logs
[ -f cloud/secrets.env ] && { set -a; source cloud/secrets.env; set +a; }
export HF_HUB_DISABLE_XET=1  # xet fails on big files (2026-10-27, 11-21)
ARMS=${ARMS:-"c0 c1 c3a c4"}
ITERS=${ITERS:-1200}
H2H=${H2H_PROMPTS:-200}
R=${LORA_RANK:-16}
F1=checkpoints/f1/model_bf16.pt
INIT=checkpoints/f1_clamp3/model_bf16.pt
TABLES="--tables=data/labels --table_names=genre,key"
step() { echo "=== [r0 $(date +%T)] $*" | tee -a $OUT/steps.log; }
ended() { echo "    exit $1 $(date +%T)" | tee -a $OUT/steps.log; }
upload() { $PY cloud/sync/ckpt.py results --run $RUN --post-run-dir $OUT >> $OUT/upload.log 2>&1; }

spec() {  # arm -> LAYERS EXTRA EVAL_EXTRA
    LAYERS=2; EXTRA="--aug_transpose=-5,5"; EVAL_EXTRA=""
    case $1 in
        c0)  ;;
        c1)  EXTRA+=" --slot_lora=$R --freeze_trunk=True --freeze_trunk_keep=transformer.text_prefix,transformer.section_prefix" ;;
        c1b) EXTRA+=" --slot_lora=$R" ;;
        c2)  echo "c2 is not written yet (waits for the slot-distance probe)"; return 1 ;;
        c3a) LAYERS=6 ;;
        c3b) EXTRA+=" --text_prefix_layers=4" ;;
        c4)  EXTRA+=" $TABLES"; EVAL_EXTRA="$TABLES" ;;
        c5)  EXTRA+=" --text_prefix=32" ;;
        c6)  echo "c6 can't run: train.py refuses hypotheses with trained encoder layers (deferred encoding)"; return 1 ;;
        cw)  EXTRA+=" ${WIN_EXTRA:?cw needs WIN_EXTRA}"; LAYERS=${WIN_LAYERS:-2}
             [[ $WIN_EXTRA == *--tables=* ]] && EVAL_EXTRA="$TABLES" ;;
        *)   echo "unknown arm $1"; return 1 ;;
    esac
    return 0
}

F1_SHA=984480006c80d1a18c1d7024d2c13251c8d86e334ae42d7558f8f0d4560c9f79  # the long run's end: f1-ckpt-a, iter 31098
if [ ! -s $F1 ]; then
    step "the long run's weights from the Hub -> $F1"
    $PY cloud/sync/ckpt.py pull --run f1 --out-dir checkpoints/f1 >> $OUT/pull.log 2>&1
    ended $?
    rm -f checkpoints/f1/ckpt.pt  # its optimizer state: not used here
fi
[ "$(sha256sum $F1 2>/dev/null | cut -c1-64)" = $F1_SHA ] || { step "$F1 missing or not the long run's (sha256)"; exit 1; }
[ -s results/head2head/midicaps/prompts.json ] || step "no results/head2head/midicaps: the MidiCaps eval will fail"
step "arms: $ARMS, $ITERS it each, MidiCaps eval on the first $H2H captions"

# 0. the CLaMP 3 adapters (as enc_all.sh step 1) and, for the table arms, the stores' tables
if [ ! -s $INIT ]; then
    step "distill the adapters for clamp3 -> $INIT"
    $PY tools/text/adapter_distill.py config/f1/f1.py config/f1/f1_cap.py --init $F1 --encoder clamp3 --out $INIT \
        --steps 2000 --batch 64 > $OUT/distill.log 2>&1
    ended $?
fi
if [[ " $ARMS " == *" c4 "* || ${WIN_EXTRA:-} == *--tables=* ]]; then
    [ -s results/caption_head/head.pt ] || step "no results/caption_head/head.pt: c4's MidiCaps eval runs with unknown tables"
    # every store train.py loads with config/f1/f1.py (train, val, val2, val_extra clean: no labels -> genre unknown)
    for s in gigamidi_train aria_train gigamidi_heldout_validation aria_validation gigamidi_clean_validation; do
        [ -s data/labels/$s.tables.npz ] && continue
        step "tables of $s"
        $PY tools/pilots/build_tables.py --store data/cache/$s --labels data/labels --classes-from aria \
            >> $OUT/tables.log 2>&1
        ended $?
    done
fi

# 1. the micro-batch: the largest that runs 10 steps of the heaviest arm (all arms use it: same batches)
HEAVY=$(for a in c3a c3b c1b c4 c0; do [[ " $ARMS " == *" $a "* ]] && { echo $a; break; }; done)
spec ${HEAVY:-c0}
MICRO=${MICRO:-}
for m in $([ -z "$MICRO" ] && echo 32 16 8 4); do
    log=$OUT/probe_m$m.log
    rm -rf checkpoints/r0_probe
    $PY train.py config/f1/f1.py config/f1/f1_cap.py config/f1/f1_enc.py --init_ckpt=$INIT --text_encoder=clamp3 \
        --text_train_layers=$LAYERS --out_dir=checkpoints/r0_probe --batch_size=$m --gradient_accumulation_steps=$((128 / m)) \
        --act_ckpt=0 --max_iters=10 --lr_decay_iters=10 --warmup_iters=2 --eval_interval=100000 --eval_iters=1 \
        --save_every=0 --ckpt_interval_min=0 --always_save_checkpoint=False --wandb_log=False $EXTRA > $log 2>&1
    code=$?
    rm -rf checkpoints/r0_probe
    if [ $code = 0 ] && ! grep -q "CUDA OOM" $log; then MICRO=$m; break; fi
    step "probe micro $m (${HEAVY:-c0}): exit $code$(grep -q 'CUDA OOM' $log && echo ', CUDA OOM')"
done
[ -n "$MICRO" ] || { step "no micro-batch ran ($OUT/probe_m*.log)"; upload; exit 1; }
step "micro $MICRO x $((128 / MICRO)) (${HEAVY:-c0}: $(tr '\r' '\n' 2>/dev/null < $OUT/probe_m$MICRO.log | grep -oE 'ms=[0-9]+' | tail -1))"

# 2. per arm: the phase, then its evals
for a in $ARMS; do
    spec $a || { step "$a skipped"; continue; }
    D=checkpoints/r0_$a
    mkdir -p $OUT/$a
    if [ ! -s $D/model_bf16.pt ] || ! grep -q "^step $((ITERS - 1)):" $OUT/$a/steps.txt 2>/dev/null; then
        rm -rf $D
        step "$a: encoder top $LAYERS, $ITERS it from $INIT, $EXTRA"
        # shellcheck disable=SC2086
        $PY train.py config/f1/f1.py config/f1/f1_cap.py config/f1/f1_enc.py --init_ckpt=$INIT --text_encoder=clamp3 \
            --text_train_layers=$LAYERS --out_dir=$D --wandb_run_name=r0-$a --max_iters=$ITERS --lr_decay_iters=$ITERS \
            --batch_size=$MICRO --gradient_accumulation_steps=$((128 / MICRO)) --act_ckpt=0 \
            --eval_iters=$(( (400 + MICRO - 1) / MICRO )) $EXTRA > $OUT/$a/train.log 2>&1
        ended $?
        tr '\r' '\n' < $OUT/$a/train.log | grep -E "^step [0-9]+:" | cut -c1-600 > $OUT/$a/steps.txt
        cut -c1-300 $OUT/$a/steps.txt | sed 's/^/    /' | tee -a $OUT/steps.log
    fi
    [ -s $D/model_bf16.pt ] || { step "$a: no weights, evals skipped"; upload; continue; }
    ln -f $D/model_bf16.pt $OUT/$a/model_bf16.pt
    if [ -n "$EVAL_EXTRA" ] && [ -s results/caption_head/head.pt ]; then
        $PY tools/caption_head/attach.py $D --head results/caption_head/head.pt \
            --tables data/labels/gigamidi_train.tables.npz --table-names genre,key >> $OUT/$a/attach.log 2>&1
    fi

    step "$a: held-out CE at block 2048"
    # shellcheck disable=SC2086
    $PY train.py config/f1/f1.py --init_ckpt=$D/model_bf16.pt --text_encoder=clamp3 --eval_only=True --batch_size=8 \
        --act_ckpt=0 --wandb_log=False --save_every=0 --save_pre_cooldown=False --ckpt_interval_min=0 \
        --out_dir=checkpoints/r0_eval2048 $EVAL_EXTRA > $OUT/$a/eval2048.log 2>&1
    ended $?
    tr '\r' '\n' < $OUT/$a/eval2048.log | grep -E "^step 0:" | cut -c1-300 | sed 's/^/    /' | tee -a $OUT/steps.log

    step "$a: text gain per position after BOS"
    $PY eval/probes/opening_gain.py $D --windows 200 --device cuda > $OUT/$a/opening_gain.txt 2>&1
    ended $?
    grep -E "^ *0-31 " $OUT/$a/opening_gain.txt | sed 's/^/    0-31: /' | tee -a $OUT/steps.log

    step "$a: caption-slot attention and influence by distance"
    $PY eval/probes/slot_distance.py $D --device cuda --windows 16 --notes 2048 --name r0_$a \
        > $OUT/$a/slot_distance.txt 2>&1
    ended $?
    cp results/probes/slot_distance_r0_$a.json $OUT/$a/ 2>/dev/null
    grep -E "^slot attention, own|^KL own" $OUT/$a/slot_distance.txt | sed 's/^/    /' | tee -a $OUT/steps.log

    step "$a: text_eval cfg 1 / 2"
    $PY eval/compare/text_eval.py --checkpoints $D --cfg 1,2 --out $OUT/text_eval > $OUT/$a/text_eval.log 2>&1
    ended $?

    step "$a: MidiCaps test captions, first $H2H"
    $PY eval/compare/head2head.py ours --system f1 --task midicaps --name r0_$a --prompts $H2H \
        --set checkpoint=$D > $OUT/$a/midicaps_gen.log 2>&1
    ended $?
    $PY eval/compare/h2h_midicaps.py score --first $H2H --draws 2000 > $OUT/$a/midicaps_score.log 2>&1
    cp results/head2head/midicaps/scores_first$H2H.* $OUT/ 2>/dev/null
    mkdir -p $OUT/midicaps && cp -r results/head2head/midicaps/r0_$a $OUT/midicaps/ 2>/dev/null
    grep -E "^\| (r0_$a|f1|midi_llm) \|" $OUT/scores_first$H2H.md 2>/dev/null | head -3 | cut -c1-250 \
        | sed 's/^/    /' | tee -a $OUT/steps.log
    upload
done

step "done"
touch $OUT/DONE
upload
[ "${AUTO_STOP:-0}" = 1 ] && $PY cloud/sync/ckpt.py results --run $RUN --auto-stop >> $OUT/upload.log 2>&1
