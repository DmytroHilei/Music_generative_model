#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# On the GPU machine: the table sweep (README.md), then the two-ending no-Haiku V3 retrain in the same queue.
#   bash cloud/campaigns/table_sweep/run.sh data       # data/sweep from the Hub (tools/table_sweep/hub_data.py), verified
#   bash cloud/campaigns/table_sweep/run.sh smoke      # speed, stop / resume, one caption phase step, a few generations (~15 min)
#   bash cloud/campaigns/table_sweep/run.sh start      # T0..T4 in the background, then cloud/campaigns/v3_nohaiku (QUEUE_V3=0: not)
#   bash cloud/campaigns/table_sweep/run.sh status
#   bash cloud/campaigns/table_sweep/run.sh report     # the caption scores, paired, as the rules read them
# env: ARMS (t0 t1 t2 t3 t4), MICRO (pretraining micro-batch, 16 = no accumulation), MICRO_CAP (32), FIRST (0 = every eval caption),
# PRICE (USD/h, for the cost line), AUTO_STOP (1: stop the instance after the queue), SMOKE=1 (a tiny CPU model, for the laptop's
# end-to-end test, README.md "Laptop test"), NOTIFY_URL in cloud/secrets.env (optional: a line per scored arm,
# curl -d to that URL; nothing is sent without it).
set -uo pipefail
cd "$(dirname "$0")/../../.."
MODE=${1:-status}
[ -f cloud/secrets.env ] && { set -a; source cloud/secrets.env; set +a; }
export HF_HUB_DISABLE_XET=1
PY=${PY:-.venv/bin/python}
OUT=${OUT:-results/table_sweep}
S=${SWEEP_DIR:-data/sweep}
ARMS=${ARMS:-"t0 t1 t2 t3 t4"}
NOTE=loudness,pace,register,texture,expression
declare -A TAB=([t0]="" [t1]=genre [t2]=genre,key [t3]=genre,key,tempo,named [t4]=genre,key,tempo,named,$NOTE [t2s2]=genre,key)
declare -A SEED=([t2s2]=2)           # the other arms: the configs' 1337 (cloud/campaigns/table_sweep/seed2.sh runs t2s2)
REPORT=${REPORT:-report.md}
CAP_TABLES=genre,key,tempo,named     # every arm's caption phase: V3's four (T0 adds them all here, as musicar-L did)
HEAD=$S/caption_head/head18.pt       # caption -> table head with the classifier's 18 genres (tools/caption_head/train.py --genres classifier)
PROMPTS="$S/eval/midicaps_test.json $S/eval/rare_test.json"
MICRO=${MICRO:-16}
MICRO_CAP=${MICRO_CAP:-32}
PRE=(config/pretrain/long_450m.py config/pretrain/cap108.py config/table_sweep/pre108.py)
# the stores of $S (the configs name data/sweep; SWEEP_DIR moves them, e.g. the laptop's end-to-end test)
DATA=(--csv_path=store:$S/stores/sweepgiga,store:$S/stores/sweepgalaxy --val_csv_path=store:$S/stores/sweepgiga
      --val2_csv_path=store:$S/stores/sweepgalaxy)
CAP=(config/f1/f1.py config/f1/f1_cap.py config/f1/f1_enc.py config/table_sweep/cap.py)
SIZE=(); CAP_SIZE=(); GEN=(); EVAL_IT=25; CAP_IT=""; PRE_IT=""
if [ "${SMOKE:-0}" = 1 ]; then  # the laptop's end-to-end test: every step, a 2-layer model, CPU, a few iterations
    export CUDA_VISIBLE_DEVICES=
    SIZE=(--n_layer=2 --n_embd=64 --n_head=2 --block_size=256 --device=cpu --fp8=False --compile=False --muon_bf16=False
          --num_workers=0 --warmup_iters=2 --eval_interval=1000000 --lr_decay_iters=25 --max_iters=21)
    CAP_SIZE=(--block_size=256 --device=cpu --fp8=False --compile=False --num_workers=0 --warmup_iters=2 --eval_interval=1000000
              --max_iters=4 --lr_decay_iters=4 --text_encoder_device=cpu)
    GEN=(--batch 4); MICRO=4; MICRO_CAP=2; EVAL_IT=2; FIRST=${FIRST:-4}
fi
mkdir -p $OUT logs
step() { echo "=== [ts $(date +%T)] $*" | tee -a $OUT/steps.log; }
ended() { echo "    exit $1 $(date +%T)" | tee -a $OUT/steps.log; }
mark() { echo "$2 $(date +%s)" >> $OUT/$1/state; }
notify() { [ -n "${NOTIFY_URL:-}" ] && curl -s -m 10 -d "table sweep: $*" "$NOTIFY_URL" > /dev/null 2>&1; return 0; }
upload() { [ "${SMOKE:-0}" = 1 ] || $PY cloud/sync/ckpt.py results --run table-sweep --post-run-dir $OUT >> $OUT/upload.log 2>&1; }
tabs() { [ -n "$1" ] && echo "--tables=$S/labels --table_names=$1" || echo "--tables= --table_names="; }
cap_data() { echo "${DATA[*]} --captions=$S/labels --tables=$S/labels"; }

status() {
    local now=$(date +%s) started=$(cat $OUT/started 2>/dev/null || date +%s) a st ts last
    printf 'table sweep | %s | started %s ago' "$(date +%H:%M)" "$(( (now - started) / 3600 ))h$(( (now - started) % 3600 / 60 ))"
    [ -n "${PRICE:-}" ] && awk -v p="$PRICE" -v s=$((now - started)) 'BEGIN { printf " | $%.2f so far", p * s / 3600 }'
    echo
    for a in $ARMS; do
        st=pending; [ -s $OUT/$a/state ] && read -r st ts < <(tail -1 $OUT/$a/state)
        last=$(tr '\r' '\n' < $OUT/$a/pre.log 2>/dev/null | grep -oE '^step [0-9]+: train loss [0-9.]+' | tail -1)
        printf '%-3s %-14s %-36s %s\n' $a "$st" "${last:-}" "$(grep -h 'zeroed' $OUT/$a/base.txt 2>/dev/null | head -1)"
    done
    [ -s $OUT/report.md ] && sed -n 1,40p $OUT/report.md
}

checks() {  # the data is the shipped one, no Haiku caption; the sweep's free captions linked where the loader reads them
    local ok=1 s f
    mkdir -p data/captions/train
    for f in $S/captions/*.free.jsonl; do [ -e "$f" ] && ln -sfn "$(realpath "$f")" data/captions/train/; done
    for s in sweepgiga_train sweepgiga_validation sweepgalaxy_train sweepgalaxy_validation; do
        [ -s $S/stores/${s}/tokens.u16 ] || { echo "no $S/stores/$s"; ok=0; }
        [ -s $S/labels/$s.tables.npz ] || { echo "no $S/labels/$s.tables.npz"; ok=0; }
    done
    [ -s $HEAD ] || { echo "no $HEAD"; ok=0; }
    for f in $PROMPTS; do [ -s $f ] || { echo "no $f"; ok=0; }; done
    if ls data/captions/train/sweep*.free.jsonl > /dev/null 2>&1; then
        ! grep -lq '"by": "haiku' data/captions/train/sweep*.free.jsonl || { echo "Haiku captions in data/captions/train"; ok=0; }
    else echo "no data/captions/train/sweep*.free.jsonl (the sweep's free captions)"; ok=0; fi
    [ $ok = 1 ]
}

pretrain() {  # arm -> checkpoints/ts_<arm>/pre_cooldown.pt
    local a=$1 D=checkpoints/ts_$1 start=() code
    [ -s $D/pre_cooldown.pt ] && { step "$a: pre_cooldown.pt there"; return 0; }
    [ -s $D/ckpt.pt ] && start=(--init_from=resume)
    mark $a pretrain
    step "$a: pretraining, tables '${TAB[$a]:-none}'${start:+ (resumed)}"
    # shellcheck disable=SC2046
    $PY train.py "${PRE[@]}" "${DATA[@]}" --out_dir=$D --wandb_run_name=ts-$a $(tabs "${TAB[$a]}") --batch_size=$MICRO \
        --gradient_accumulation_steps=$((16 / MICRO)) "${start[@]}" "${SIZE[@]}" ${PRE_IT} ${SEED[$a]:+--seed=${SEED[$a]}} >> $OUT/$a/pre.log 2>&1
    code=$?; ended $code
    [ $code = 0 ] && [ -s $D/pre_cooldown.pt ] && rm -f $D/ckpt.pt
    [ -s $D/pre_cooldown.pt ]
}

base_eval() {  # held-out loss per source at pre_cooldown, own tables vs zeros (train.py's tab_gain_none = CE(zeros) - CE(own))
    local a=$1 D=checkpoints/ts_$1 src line
    : > $OUT/$a/base.txt
    for src in sweepgiga sweepgalaxy; do
        # shellcheck disable=SC2046
        $PY train.py "${PRE[@]}" "${DATA[@]}" --init_from=finetune --init_ckpt=$D/pre_cooldown.pt --eval_only=True \
            --val_csv_path=store:$S/stores/$src --val_name=$src --val2_csv_path= --out_dir=checkpoints/ts_eval $(tabs "${TAB[$a]}") \
            --batch_size=$MICRO --eval_iters=$EVAL_IT --save_pre_cooldown=False --ckpt_interval_min=0 "${SIZE[@]}" \
            > $OUT/$a/base_$src.log 2>&1
        line=$(tr '\r' '\n' < $OUT/$a/base_$src.log | grep -E '^step 0:' | tail -1)
        echo "$src: $line" >> $OUT/$a/base.txt
    done
    $PY - $OUT/$a/base.txt <<'PYEOF' >> $OUT/$a/base.txt
import re, sys
for line in open(sys.argv[1]):
    src = line.split(':')[0]
    v = re.search(r'val loss ([0-9.]+)', line)
    g = re.search(r'vs none ([+-][0-9.]+)', line)
    if v:
        own = float(v.group(1))
        print(f"{src} own tables {own:.4f}, zeroed {own + (float(g.group(1)) if g else 0):.4f}")
PYEOF
    sed 's/^/    /' $OUT/$a/base.txt | cut -c1-260 | tee -a $OUT/steps.log
}

caption_phase() {  # pre_cooldown.pt -> checkpoints/ts_<arm>_cap: the m-arms' 3,600 it with the no-Haiku captions and V3's tables
    local a=$1 D=checkpoints/ts_$1_cap names=$CAP_TABLES code
    [ $a = t4 ] && names+=,$NOTE
    if [ ! -s $D/model_bf16.pt ]; then
        rm -rf $D
        mark $a caption
        step "$a: caption phase from pre_cooldown.pt, tables $names"
        # shellcheck disable=SC2046
        $PY train.py "${CAP[@]}" $(cap_data) --init_ckpt=checkpoints/ts_$a/pre_cooldown.pt --text_encoder=clamp3 --text_train_layers=2 \
            --out_dir=$D --table_names=$names --batch_size=$MICRO_CAP \
            --gradient_accumulation_steps=$((128 / MICRO_CAP)) --act_ckpt=0 --eval_iters=$EVAL_IT "${CAP_SIZE[@]}" ${CAP_IT} ${SEED[$a]:+--seed=${SEED[$a]}} \
            > $OUT/$a/cap.log 2>&1
        code=$?; ended $code
        [ $code = 0 ] && rm -f $D/ckpt.pt
        tr '\r' '\n' < $OUT/$a/cap.log | grep -E "^step [0-9]+:" | cut -c1-400 > $OUT/$a/cap_steps.txt
        tail -1 $OUT/$a/cap_steps.txt | cut -c1-300 | sed 's/^/    /' | tee -a $OUT/steps.log
    fi
    [ -s $D/model_bf16.pt ] || return 1
    $PY tools/caption_head/attach.py $D --head $HEAD --tables $S/labels/sweepgiga_train.tables.npz --table-names $names \
        >> $OUT/$a/attach.log 2>&1
}

scores() {  # caption following on the held-out captions (MidiCaps test + rare, EN / UK); T4: the note tables too
    local a=$1 D=checkpoints/ts_$1_cap
    mark $a caption_eval
    step "$a: caption_eval${FIRST:+ (first $FIRST of every set)}"
    $PY eval/compare/caption_eval.py run --checkpoint $D --prompts $PROMPTS --out $OUT/caption_eval/ts_$a --preset f1 \
        --first ${FIRST:-0} "${GEN[@]}" > $OUT/$a/caption_eval.log 2>&1
    ended $?
    if [ $a = t4 ]; then
        mark $a note_follow
        step "$a: note tables as the caption asks (174 captions)"
        $PY eval/compare/note_follow.py --checkpoint $D --out $OUT/note_follow/ts_$a --batch 32 > $OUT/$a/note_follow.log 2>&1
        ended $?
    fi
}

report() {  # every arm against T0 and against the arm before it, paired (caption_eval.py report), + the base losses
    local done_arms="" a prev="" models
    for a in $ARMS; do [ -d $OUT/caption_eval/ts_$a ] && done_arms+=" ts_$a"; done
    {
        echo "# Table sweep, $(date +%F' '%H:%M)"; echo
        echo "## Base loss at pre_cooldown (own tables / zeroed)"; echo
        for a in $ARMS; do grep -h "own tables" $OUT/$a/base.txt 2>/dev/null | sed "s/^/- $a /"; done
        echo; echo "## Caption scores, every arm against T0"; echo
        [ -n "$done_arms" ] && $PY eval/compare/caption_eval.py report --prompts $PROMPTS --out $OUT/caption_eval \
            --models $done_arms --first ${FIRST:-0} 2>&1
        for a in $done_arms; do
            [ -n "$prev" ] && { echo; echo "## $a against $prev"; echo
                $PY eval/compare/caption_eval.py report --prompts $PROMPTS --out $OUT/caption_eval --models $prev $a \
                    --first ${FIRST:-0} 2>&1; }
            prev=$a
        done
        [ -s $OUT/note_follow/ts_t4/summary.md ] && { echo; echo "## T4 note tables"; cat $OUT/note_follow/ts_t4/summary.md; }
    } > $OUT/$REPORT
}

run() {
    [ -s $OUT/started ] || date +%s > $OUT/started
    echo $$ > $OUT/runner.pid
    checks || { step "checks failed"; exit 1; }
    for a in $ARMS; do
        mkdir -p $OUT/$a
        [ "$(tail -1 $OUT/$a/state 2>/dev/null | cut -d' ' -f1)" = done ] && { step "$a: done before"; continue; }
        pretrain $a || { step "$a: pretraining failed"; mark $a failed; notify "$a pretraining failed"; upload; continue; }
        base_eval $a
        caption_phase $a || { step "$a: caption phase failed"; mark $a failed; notify "$a caption phase failed"; upload; continue; }
        scores $a
        mark $a done
        report
        notify "$a scored: $(grep -h own $OUT/$a/base.txt | head -1)"
        upload
    done
    report
    step "sweep done"
    touch $OUT/DONE
    upload
    notify "sweep done"
}

case $MODE in
    data) $PY tools/table_sweep/hub_data.py download --dir $S ;;  # the sweep's data folder from the Hub, sha256 checked
    status) status ;;
    report) report; cat $OUT/report.md ;;
    smoke)  # (med_ms: the median ms=, as the last step's carries the stop and save)
        med_ms() { tr '\r' '\n' < "$1" | grep -oE 'ms=[0-9]+' | cut -d= -f2 | sort -n | awk '{ v[NR] = $1 } END { if (NR) print v[int((NR + 1) / 2)] }'; }
            # on the rented machine: the real model, T3's tables, 300 it with a stop / resume at ~150, then 20 caption-phase it
        OUT=results/table_sweep_smoke; mkdir -p $OUT/t3; checks || exit 1
        rm -rf checkpoints/ts_smoke checkpoints/ts_smoke_cap
        step "smoke: 150 it, stop, resume to 300"
        $PY train.py "${PRE[@]}" "${DATA[@]}" --out_dir=checkpoints/ts_smoke $(tabs "${TAB[t3]}") --batch_size=$MICRO \
            --gradient_accumulation_steps=$((16 / MICRO)) --max_iters=150 --eval_interval=100000 > $OUT/smoke_a.log 2>&1; ended $?
        $PY train.py "${PRE[@]}" "${DATA[@]}" --out_dir=checkpoints/ts_smoke $(tabs "${TAB[t3]}") --batch_size=$MICRO --init_from=resume \
            --gradient_accumulation_steps=$((16 / MICRO)) --max_iters=300 --eval_interval=100000 > $OUT/smoke_b.log 2>&1; ended $?
        ms=$(med_ms $OUT/smoke_b.log)
        cp checkpoints/ts_smoke/ckpt.pt checkpoints/ts_smoke/pre_cooldown.pt
        step "smoke: caption phase 20 it"
        # shellcheck disable=SC2046
        $PY train.py "${CAP[@]}" $(cap_data) --init_ckpt=checkpoints/ts_smoke/pre_cooldown.pt --text_encoder=clamp3 --text_train_layers=2 \
            --out_dir=checkpoints/ts_smoke_cap --table_names=$CAP_TABLES --batch_size=$MICRO_CAP \
            --gradient_accumulation_steps=$((128 / MICRO_CAP)) --act_ckpt=0 --max_iters=20 --lr_decay_iters=20 \
            --eval_interval=100000 > $OUT/smoke_cap.log 2>&1; ended $?
        cms=$(med_ms $OUT/smoke_cap.log)
        $PY tools/caption_head/attach.py checkpoints/ts_smoke_cap --head $HEAD --tables $S/labels/sweepgiga_train.tables.npz \
            --table-names $CAP_TABLES > $OUT/attach.log 2>&1
        $PY eval/compare/caption_eval.py run --checkpoint checkpoints/ts_smoke_cap --prompts $PROMPTS --out $OUT/caption_eval/smoke \
            --preset f1 --first 32 > $OUT/smoke_eval.log 2>&1; ended $?
        echo "pretraining ${ms:-?} ms/it, caption phase ${cms:-?} ms/it" | tee -a $OUT/steps.log
        awk -v m="${ms:-0}" -v c="${cms:-0}" -v p="${PRICE:-0.49}" 'BEGIN {
            pre = 36621 * m / 3.6e6; cap = 3600 * c / 3.6e6
            printf "per arm: pretraining %.1f h, caption phase %.1f h; 5 arms %.1f h = $%.2f before the evals\n", pre, cap, 5 * (pre + cap), 5 * (pre + cap) * p }' \
            | tee -a $OUT/steps.log ;;
    start)
        checks || exit 1
        setsid nohup bash -c "bash $0 fg; if [ \"\${QUEUE_V3:-1}\" = 1 ]; then env -u ARMS -u MICRO -u OUT -u FIRST AUTO_STOP=\${AUTO_STOP:-1} bash cloud/campaigns/v3_nohaiku/run.sh fg; fi" \
            > logs/table_sweep.log 2>&1 < /dev/null &
        echo "started: bash $0 status" ;;
    fg) run ;;
    *) sed -n 2,11p "$0"; exit 2 ;;
esac
