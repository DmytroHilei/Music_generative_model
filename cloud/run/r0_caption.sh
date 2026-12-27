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
#   cwl   cw for ITERS_LONG iterations (default 3600, v2's caption phase)
#   c0s2  c0 with another seed (data order): the arm-to-arm noise floor
#   c7    c4 + the Haiku / Qwen free-text captions (data/captions/<store>.free.jsonl from
#         data_prep/labels/census_captions.py) at --caption_free=FREE_SHARE (0.75) where a file has one
# Arms from the plain base (context/retrain/caption_phase_todo.md, 2026-12-22): musicar-L, no F1 stage, a fresh text adapter, as
# Polyhymnia's caption phase will start. All: ITERS_LONG iterations, encoder top 2, EOS of the piece-end windows at a
# random row (--end_row_min=64)
#   p0    the recipe;  p0s2  another seed;  p0l  ITERS_XL iterations (default 7200)
#   pw    + captions that fit the window's own notes (--caption_window)
#   pf    pw + the cleaned Haiku / Qwen free-text captions at FREE_SHARE (data/captions/train, cloud/run/enc_ship.sh copies them)
#   pt    + genre / key tables;  ptw = pt + pw's window captions;  ptf = pt + pf's window + free-text captions
#   pc    the winners together (PLAIN_EXTRA, PLAIN_ITERS, default ITERS_LONG);  pcs2  another seed
#   px    ptf + a tempo table (the tempo of the notes; at generation from the caption's words), tables in data/tables_tempo
#   pxl   px at ITERS_XL iterations (default 7200)
#   pi    ptf + the 'named' table: the instruments the caption names, read from its text in training and generation
#   piw   pi + the instrument weights (--caption_rare=True --rare_files=2)
#   pe6   ptf with the top 6 layers of the text encoder trained instead of 2
#   pfin  the final recipe at ITERS_XL: ptf + FIN_TABLES (default genre,key), FIN_LAYERS (2), FIN_EXTRA (the instrument weights
#         --caption_rare=True --rare_files=2);  pfins2  another seed
#   pfinh the finishing pass (config/f1/f1_heal.py) on pfin's weights at block 8192;  pfinh2k  at 2048 (FIN_* as for pfin)
#   pfinl the longer ending of pfin (two endings, cloud/campaigns/v3_nohaiku): resumes pfin's copy at BRANCH_IT (5,040, where pfin's
#         7,200-it schedule starts its cooldown; pfin keeps it when BRANCH_IT is set) with LONG_ITERS (11,600): constant LR to 8,120,
#         then its own cooldown; the LR at every step is the one an unbroken 11,600-it run has.  pfinhl  the finishing pass on it
#   pn    pfin + the note tables (loudness, pace, register, texture, expression: read from each window's own notes, at generation from
#         the caption's words; musicar/text/note_tables.py), FIN_TABLES default genre,key,tempo,named;  pnh  the finishing pass on pn at 8192
#   ph    the finishing pass (config/f1/f1_heal.py: 300 it at block 2048, low LR) from the weights of arm HEAL_FROM (default pc,
#         trained before it, same OUT), with PLAIN_EXTRA; micro-batch MICRO_HEAL (4)
# Arms on the 108M base (config/pretrain/cap108.py -> checkpoints/m108, trained first): ptf's options, when does the caption phase start?
#   ma    after the base's own cooldown (model_bf16.pt), 3,600 it: two cooldowns, as every arm above
#   mb    from the state before the cooldown (pre_cooldown.pt), 3,600 it: one cooldown
#   mc    as mb with ma's total notes: 12,500 it (0.58B of the base's cooldown + 0.24B)
#   mv    mc with V3's four tables and the instrument weights: V3's recipe at 108M (cloud/campaigns/s_caption);  mvh  the finishing pass
#         (config/f1/f1_heal.py) on it at block 8192
#   mt    ma with V3's four tables and the instrument weights;  mn  mt + the note tables: the small, cheap pair of pfin against pn
# LONG_CONTEXT=1: the pfinh* arms and mvh also get eval/probes/long_context.py (loss by position to 8,192 notes).
# p0l also keeps its weights at SNAP_ITS (2400,4800; constant LR) and scores them on the first 200 MidiCaps captions
# ($OUT/scores_snaps.md): is the key still rising? The other p* arms keep no snapshots.
# env: ARMS, ITERS (1200), H2H_PROMPTS (200), MICRO, OUT (results/r0), RUN (r0), AUTO_STOP=1, LORA_RANK (16),
# PRICE (USD per hour of the instance: the dashboard's cost line), ITERS_LONG (3600, arm cwl), FREE_SHARE (0.75, c7),
# SKIP_DONE=1 (arms whose state is done are skipped, evals included: a later run with more arms in the same OUT).
# WEIGHTS: whose weights (~1 GB each) go to the Hub: best (default: the one arm with the highest mean of exact key,
# instrument recall and caption match, uploaded at the end), best2 (the top two) ..., all (every arm, right after its evals), none,
# or arm names ("cw c4"). The other arms' weights stay on the instance in checkpoints/r0_<arm>.
#   bash cloud/run/r0_caption.sh best [n]        # prints the best n arms so far
# Dashboard (another SSH session; the run itself also writes it to $OUT/dashboard.txt every minute, and uploads it):
#   bash cloud/run/r0_caption.sh status          # once
#   bash cloud/run/r0_caption.sh watch [secs]    # refreshes every secs (default 30) until Ctrl-C
set -uo pipefail
cd "$(dirname "$0")/../.."
MODE=${1:-run}
PY=${R0_PY:-.venv/bin/python}
OUT=${OUT:-results/r0}
RUN=${RUN:-r0}
mkdir -p $OUT logs
[ -f cloud/secrets.env ] && { set -a; source cloud/secrets.env; set +a; }
export HF_HUB_DISABLE_XET=1  # xet fails on big files (2026-10-27, 11-21)
ARMS=${ARMS:-"c0 c1 c3a c4"}
ITERS=${ITERS:-1200}
H2H=${H2H_PROMPTS:-200}
R=${LORA_RANK:-16}
WEIGHTS=${WEIGHTS:-best}
SNAP_ITS=${SNAP_ITS:-2400,4800}
F1=checkpoints/f1/model_bf16.pt
INIT=checkpoints/f1_clamp3/model_bf16.pt
PLAIN=checkpoints/musicar-L/model_bf16.pt  # the public musicar-L, base of the p* arms
TABLES="--tables=data/labels --table_names=genre,key"
# the block-2048 eval reads config/f1/f1.py alone (section splices on), and the tables loader refuses splices; the
# eval set does not use them, so they go off for the eval only
TAB_EVAL="$TABLES --section_splice_frac=0"
NOTE_TABLES=loudness,pace,register,texture,expression
TABLES_T="--tables=data/tables_tempo --table_names=genre,key,tempo"  # arm px
step() { echo "=== [r0 $(date +%T)] $*" | tee -a $OUT/steps.log; }
ended() { echo "    exit $1 $(date +%T)" | tee -a $OUT/steps.log; }
upload() { snap; $PY cloud/sync/ckpt.py results --run $RUN --post-run-dir $OUT >> $OUT/upload.log 2>&1; }
mark() { echo "$2 $(date +%s)" >> $OUT/$1/state; }  # an arm's state lines: <state> <epoch>, the last one is current

# ---- dashboard -------------------------------------------------------------------------------------------------------
hm() { local s=$(( $1 > 0 ? $1 : 0 )); printf '%dh%02d' $((s / 3600)) $((s % 3600 / 60)); }
num() { grep -oE "$1 [+-]?[0-9.]+" | head -1 | awk '{print $NF}'; }  # stdin: a log line; $1: the label before it
cell() { local f=$1 a=$2 col=$3; grep -E "^\| $a \|" "$f" 2>/dev/null | head -1 | awk -F'|' -v c=$col '{split($c, v, " "); print v[1]}'; }
dashboard() {
    local now arms started price pid run_state a d st ts last prog n tot t0 cur_start=0 avg sum=0 n_done=0 pending=0 left
    now=$(date +%s)
    arms=$(cat $OUT/arms 2>/dev/null || echo "$ARMS")
    started=$(cat $OUT/started 2>/dev/null || echo $now)
    price=${PRICE:-$(cat $OUT/price 2>/dev/null)}
    pid=$(cat $OUT/runner.pid 2>/dev/null)
    if [ -e $OUT/DONE ]; then run_state=finished
    elif [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then run_state=running
    else run_state="NOT RUNNING"; fi
    printf 'R0 caption arms | %s | runner %s | started %s, %s ago' "$(date +%H:%M)" "$run_state" \
        "$(date -d @$started +'%a %H:%M')" "$(hm $((now - started)))"
    [ -n "$price" ] && awk -v p="$price" -v s=$((now - started)) 'BEGIN { printf " | $%.2f so far at $%s/h", p * s / 3600, p }'
    echo
    if command -v nvidia-smi > /dev/null; then
        nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv,noheader,nounits \
            | head -1 | awk -F', *' '{ printf "GPU %s%% | %.1f / %.1f GB | %.0f W", $1, $2 / 1024, $3 / 1024, $4 }'
    else
        printf 'GPU: no nvidia-smi'
    fi
    printf ' | disk %s free' "$(df -h --output=avail . | tail -1 | tr -d ' ')"
    grep -oE 'micro [0-9]+ x [0-9]+' $OUT/steps.log 2>/dev/null | tail -1 | sed 's/^/ | /' | tr -d '\n'
    echo
    echo "last step: $(grep '^=== ' $OUT/steps.log 2>/dev/null | tail -1 | sed 's/^=== \[r0 //; s/\]//' | cut -c1-110)"
    echo
    printf '%-4s %-19s %7s %8s %8s %8s %7s %8s %7s %6s %6s %6s\n' arm state 'CE val' 'txt gain' 'early' 'tab gain' \
        'CE 2048' 'gain 0-31' 'KL 0-32' 'F cfg2' 'MC CK' 'MC match'
    for a in $arms; do
        d=$OUT/$a; st=pending; ts=$now
        [ -s $d/state ] && read -r st ts < <(tail -1 $d/state)
        last=$(tr '\r' '\n' 2>/dev/null < $d/train.log | grep -E '^step [0-9]+:' | tail -1)
        case $st in
            done)
                # arms trained in this run only (a re-evaluated arm's training line is from an earlier run)
                t0=$(awk -v s=$started '$1 == "training" && $2 >= s { t = $2 } END { print t }' $d/state)
                [ -n "$t0" ] && { sum=$((sum + ts - t0)); n_done=$((n_done + 1)); } ;;
            pending) pending=$((pending + 1)) ;;
            skipped|failed) ;;
            *)
                cur_start=$(awk -v s=$started '$2 >= s { print $2; exit }' $d/state); cur_start=${cur_start:-$ts}
                if [ "$st" = training ]; then
                    prog=$(tr '\r' '\n' 2>/dev/null < $d/train.log | grep -oE '[0-9]+/[0-9]+ \[[0-9:]+<[0-9:?]+' | tail -1)
                    if [ -n "$prog" ]; then
                        n=${prog%%/*}; tot=${prog#*/}; tot=${tot%% *}
                        st="train $((100 * n / tot))% -${prog#*<}"
                    fi
                fi
                [ "$run_state" = running ] || st="stopped: $st" ;;
        esac
        printf '%-4s %-19s %7s %8s %8s %8s %7s %8s %7s %6s %6s %6s\n' "$a" "${st:0:19}" \
            "$(num 'heldout_labeled CE' <<< "$last")" "$(num 'text gain' <<< "$last")" \
            "$(grep -oE '\| early [+-][0-9.]+' <<< "$last" | head -1 | awk '{print $NF}')" "$(num 'tab gain' <<< "$last")" \
            "$(tr '\r' '\n' 2>/dev/null < $d/eval2048.log | grep -E '^step 0:' | num 'heldout_labeled CE')" \
            "$(grep -E '^ *0-31 ' $d/opening_gain.txt 2>/dev/null | awk -F'|' '{ gsub(/ /, "", $3); print $3 }')" \
            "$(grep -E '^KL own' $d/slot_distance.txt 2>/dev/null | sed 's/^KL own || other caption *//' \
                | awk -F'|' '{ gsub(/ /, "", $1); print $1 }')" \
            "$(grep -E "^\| r0_$a \| cfg2 " $OUT/text_eval/summary.md 2>/dev/null | awk -F'|' '{ gsub(/ /, "", $5); print $5 }')" \
            "$(cell $OUT/scores_first$H2H.md r0_$a 6)" "$(cell $OUT/scores_first$H2H.md r0_$a 11)"
    done
    for a in f1 midi_llm; do
        [ -n "$(cell $OUT/scores_first$H2H.md $a 6)" ] && printf '%-4s %-19s %71s %6s %6s\n' ref "$a (MidiCaps)" '' \
            "$(cell $OUT/scores_first$H2H.md $a 6)" "$(cell $OUT/scores_first$H2H.md $a 11)"
    done
    avg=$(( n_done > 0 ? sum / n_done : 8400 ))  # 2 h 20 per arm until one has finished
    left=$(( pending * avg + (cur_start > 0 ? (avg - (now - cur_start) > 0 ? avg - (now - cur_start) : 0) : 0) ))
    echo
    if [ "$run_state" = finished ]; then
        echo "all arms finished: hf download <user>/$RUN-results --local-dir $OUT, then destroy the instance"
    elif [ "$run_state" != running ]; then
        echo "the runner is not running (tail logs/r0.log); the launch command again continues (trained arms are kept)"
    else
        printf 'left: ~%s (%s pending, %s per arm%s), done ~%s' "$(hm $left)" $pending "$(hm $avg)" \
            "$([ $n_done = 0 ] && echo ' estimated')" "$(date -d @$((now + left)) +'%a %H:%M')"
        [ -n "$price" ] && awk -v p="$price" -v s=$((now - started + left)) 'BEGIN { printf " | total ~$%.2f", p * s / 3600 }'
        echo
    fi
    echo "columns: val CE / text, early (first 128 notes), table gains of the last training eval | held-out CE at"
    echo "block 2048 | text gain at notes 0-31 | caption KL at notes 0-32 | text_eval F at cfg 2 | MidiCaps key / caption match"
}
best() {  # the n best arms by the mean of key, instrument recall and caption match; arms without scores are left out
    $PY - "$OUT/scores_first$H2H.json" "${1:-1}" $(cat $OUT/arms 2>/dev/null || echo "$ARMS") <<'PYEOF'
import json, sys
rows = json.load(open(sys.argv[1]))['scores']
mean = {a: sum(rows[k]['rows'][f'r0_{a}']['mean'] for k in ('ck', 'recall', 'match')) / 3
        for a in dict.fromkeys(sys.argv[3:]) if f'r0_{a}' in rows['ck']['rows']}
print(*sorted(mean, key=mean.get, reverse=True)[:int(sys.argv[2])])
PYEOF
}
keep_weights() {  # links the chosen arms' weights into $OUT (what upload sends), drops the other links; "all" is done per arm
    local keep a d
    case $WEIGHTS in
        all) return ;;
        none) keep="" ;;
        best*) keep=$(best "${WEIGHTS#best}") || { step "best arm not found: no weights uploaded, they stay in checkpoints/"; keep=""; } ;;
        *) keep=$WEIGHTS ;;
    esac
    for a in $ARMS; do
        d=checkpoints/r0_$a/model_bf16.pt
        if [[ " $keep " == *" $a "* ]]; then [ -s $d ] && ln -f $d $OUT/$a/model_bf16.pt
        elif [ $d -ef $OUT/$a/model_bf16.pt ]; then rm $OUT/$a/model_bf16.pt; fi  # a second link: the file itself stays
    done
    step "weights to the Hub: ${keep:-none}"
}
snap() { dashboard > $OUT/dashboard.tmp 2>&1; mv -f $OUT/dashboard.tmp $OUT/dashboard.txt; }

case $MODE in
    status) dashboard; exit 0 ;;
    best) best "${2:-1}"; exit ;;
    watch) while :; do clear; dashboard; sleep "${2:-30}"; done ;;
    run) ;;
    *) sed -n '/^# Dashboard/,/^#   bash.*watch/p' "$0"; exit 1 ;;
esac
echo $$ > $OUT/runner.pid
rm -f $OUT/DONE
[ -s $OUT/started ] || date +%s > $OUT/started
echo "$ARMS" > $OUT/arms
[ -n "${PRICE:-}" ] && echo "$PRICE" > $OUT/price
( while kill -0 $$ 2>/dev/null; do snap; sleep 60; done ) &

free_captions() {  # the free-text captions are there (flat or under captions/train/)
    [ -s data/captions/gigamidi_train.free.jsonl ] || [ -s data/captions/train/gigamidi_train.free.jsonl ] \
        || { echo "$1: no free captions"; return 1; }
}
spec() {  # arm -> BASE LAYERS EXTRA EVAL_EXTRA AI, CFG (one more config file), WIN (windows per step), MB (micro-batch), EVW (eval windows)
    LAYERS=2; EXTRA="--aug_transpose=-5,5"; EVAL_EXTRA=""; AI=$ITERS  # AI: this arm's iterations
    TAB_DIR=data/labels; TAB_NAMES=genre,key; BASE=$INIT; CFG=""; WIN=128; MB=${MICRO:-32}; EVW=400; RESUME=""
    [[ $1 == p* ]] && { BASE=$PLAIN; AI=${ITERS_LONG:-3600}; EXTRA+=" --end_row_min=64 --save_every=0"; }
    [[ $1 == m[abc] ]] && { AI=3600; BASE=checkpoints/m108/pre_cooldown.pt; EVAL_EXTRA="$TAB_EVAL"
        EXTRA+=" --end_row_min=64 --save_every=0 --caption_window=True --caption_free=${FREE_SHARE:-0.75} $TABLES"; }
    case $1 in
        ma)  free_captions $1 || return 1; BASE=checkpoints/m108/model_bf16.pt ;;
        mb)  free_captions $1 || return 1 ;;
        mc)  free_captions $1 || return 1; AI=12500 ;;
        mt|mn) free_captions $1 || return 1; AI=3600; BASE=checkpoints/m108/model_bf16.pt; TAB_DIR=data/tables_tempo
             TAB_NAMES=genre,key,tempo,named; [ $1 = mn ] && TAB_NAMES+=,$NOTE_TABLES
             EVAL_EXTRA="--tables=$TAB_DIR --table_names=$TAB_NAMES --section_splice_frac=0"
             EXTRA+=" --end_row_min=64 --save_every=0 --caption_window=True --caption_free=${FREE_SHARE:-0.75} --caption_rare=True --rare_files=2"
             EXTRA+=" --tables=$TAB_DIR --table_names=$TAB_NAMES" ;;
        mv)  spec mt || return 1; AI=12500; BASE=checkpoints/m108/pre_cooldown.pt ;;
        mvh) spec mv || return 1; BASE=checkpoints/r0_mv/model_bf16.pt; CFG=config/f1/f1_heal.py; AI=300  # 65,536 notes per step, as mv
             WIN=8; MB=1; EVW=25; EXTRA+=" --block_size=8192" ;;
        p0)  ;;
        p0s2) EXTRA+=" --seed=1338" ;;
        p0l) AI=${ITERS_XL:-7200}; EXTRA+=" --save_iters=$SNAP_ITS" ;;
        pw)  EXTRA+=" --caption_window=True" ;;
        pf)  free_captions $1 || return 1
             EXTRA+=" --caption_window=True --caption_free=${FREE_SHARE:-0.75}" ;;
        pt)  EXTRA+=" $TABLES"; EVAL_EXTRA="$TAB_EVAL" ;;
        ptw|ptf) spec p${1#pt} || return 1
             EXTRA+=" $TABLES"; EVAL_EXTRA="$TAB_EVAL" ;;
        pc|pcs2) EXTRA+=" ${PLAIN_EXTRA:?$1 needs PLAIN_EXTRA}"; AI=${PLAIN_ITERS:-${ITERS_LONG:-3600}}
             [[ $PLAIN_EXTRA != *--caption_free=* ]] || free_captions $1 || return 1
             [[ $PLAIN_EXTRA == *--tables=* ]] && EVAL_EXTRA="$TAB_EVAL"
             [ $1 = pcs2 ] && EXTRA+=" --seed=1338" ;;
        px)  spec pf || return 1
             EXTRA+=" $TABLES_T"; EVAL_EXTRA="$TABLES_T --section_splice_frac=0"; TAB_DIR=data/tables_tempo; TAB_NAMES=genre,key,tempo ;;
        pxl) spec px || return 1
             AI=${ITERS_XL:-7200} ;;
        pi)  spec pf || return 1; TAB_NAMES=genre,key,named
             EXTRA+=" --tables=$TAB_DIR --table_names=$TAB_NAMES"; EVAL_EXTRA="--tables=$TAB_DIR --table_names=$TAB_NAMES --section_splice_frac=0" ;;
        piw) spec pi || return 1; EXTRA+=" --caption_rare=True --rare_files=2" ;;
        pe6) spec ptf || return 1; LAYERS=6 ;;
        pfin|pfins2) spec pf || return 1; AI=${ITERS_XL:-7200}; LAYERS=${FIN_LAYERS:-2}; TAB_NAMES=${FIN_TABLES:-genre,key}
             [[ $TAB_NAMES == *tempo* ]] && TAB_DIR=data/tables_tempo
             EXTRA+=" --tables=$TAB_DIR --table_names=$TAB_NAMES ${FIN_EXTRA---caption_rare=True --rare_files=2}"
             EVAL_EXTRA="--tables=$TAB_DIR --table_names=$TAB_NAMES --section_splice_frac=0"
             [ $1 = pfins2 ] && EXTRA+=" --seed=1338"
             [ $1 = pfin ] && [ -n "${BRANCH_IT:-}" ] && [ -z "${NO_BRANCH:-}" ] && EXTRA+=" --save_state_iters=$BRANCH_IT" ;;
        pfinl) NO_BRANCH=1 spec pfin || return 1; AI=${LONG_ITERS:-11600}
             RESUME=checkpoints/r0_pfin/state_it${BRANCH_IT:-5040}.pt; BASE=$RESUME ;;
        pn)  FIN_TABLES=${FIN_TABLES:-genre,key,tempo,named},$NOTE_TABLES spec pfin || return 1 ;;
        pfinh|pfinh2k|pnh|pfinhl) local from=pfin; [ $1 = pnh ] && from=pn; [ $1 = pfinhl ] && from=pfinl
             spec $from || return 1  # the same notes per step at either length
             RESUME=""  # from pfinl: its branch state is not this pass's start (2026-12-26: pfinhl resumed at 5,040 of 300 it)
             BASE=checkpoints/r0_$from/model_bf16.pt; CFG=config/f1/f1_heal.py; AI=300
             local block=8192; [ $1 = pfinh2k ] && block=2048
             WIN=$((65536 / block)); MB=$((8192 / block)); EVW=$((204800 / block)); EXTRA+=" --block_size=$block" ;;
        ph)  BASE=checkpoints/r0_${HEAL_FROM:-pc}/model_bf16.pt; CFG=config/f1/f1_heal.py; AI=300; WIN=32; MB=${MICRO_HEAL:-4}; EVW=100
             EXTRA+=" ${PLAIN_EXTRA:-}"
             [[ ${PLAIN_EXTRA:-} != *--caption_free=* ]] || free_captions $1 || return 1
             [[ ${PLAIN_EXTRA:-} == *--tables=* ]] && EVAL_EXTRA="$TAB_EVAL" ;;
        c0)  ;;
        c0s2) EXTRA+=" --seed=1338" ;;
        c1)  EXTRA+=" --slot_lora=$R --freeze_trunk=True --freeze_trunk_keep=transformer.text_prefix,transformer.section_prefix" ;;
        c1b) EXTRA+=" --slot_lora=$R" ;;
        c2)  echo "c2 is not written yet (waits for the slot-distance probe)"; return 1 ;;
        c3a) LAYERS=6 ;;
        c3b) EXTRA+=" --text_prefix_layers=4" ;;
        c4)  EXTRA+=" $TABLES"; EVAL_EXTRA="$TAB_EVAL" ;;
        c5)  EXTRA+=" --text_prefix=32" ;;
        c6)  echo "c6 can't run: train.py refuses hypotheses with trained encoder layers (deferred encoding)"; return 1 ;;
        cw)  EXTRA+=" ${WIN_EXTRA:?cw needs WIN_EXTRA}"; LAYERS=${WIN_LAYERS:-2}
             [[ $WIN_EXTRA == *--tables=* ]] && EVAL_EXTRA="$TAB_EVAL" ;;
        cwl) spec cw || return 1; AI=${ITERS_LONG:-3600} ;;
        c7)  spec c4 || return 1
             free_captions $1 || return 1
             EXTRA+=" --caption_free=${FREE_SHARE:-0.75}" ;;
        *)   echo "unknown arm $1"; return 1 ;;
    esac
    return 0
}

F1_SHA=${F1_SHA:-984480006c80d1a18c1d7024d2c13251c8d86e334ae42d7558f8f0d4560c9f79}  # long run's end: f1-ckpt-a, it 31098
need_f1=0; need_plain=0
for a in $ARMS; do case $a in p*) need_plain=1 ;; m*) ;; *) need_f1=1 ;; esac; done
if [ $need_plain = 1 ] && [ ! -s $PLAIN ]; then
    step "musicar-L from the Hub -> $PLAIN"
    $PY cloud/sync/ckpt.py weights --repo musicar-L >> $OUT/pull.log 2>&1  # checks the sha256
    ended $?
    [ -s $PLAIN ] || { step "$PLAIN missing ($OUT/pull.log)"; exit 1; }
fi
if [ $need_f1 = 1 ] && [ ! -s $F1 ]; then
    step "the long run's weights from the Hub -> $F1"
    $PY cloud/sync/ckpt.py pull --run f1 --out-dir checkpoints/f1 >> $OUT/pull.log 2>&1
    ended $?
    rm -f checkpoints/f1/ckpt.pt  # its optimizer state: not used here
fi
[ $need_f1 = 0 ] || [ "$(sha256sum $F1 2>/dev/null | cut -c1-64)" = $F1_SHA ] || { step "$F1 missing or not the long run's (sha256)"; exit 1; }
[ -s results/head2head/midicaps/prompts.json ] || step "no results/head2head/midicaps: the MidiCaps eval will fail"
step "arms: $ARMS, MidiCaps eval on the first $H2H captions"

# 0. the CLaMP 3 adapters (as enc_all.sh step 1) and, for the table arms, the stores' tables
if [ $need_f1 = 1 ] && [ ! -s $INIT ]; then
    step "distill the adapters for clamp3 -> $INIT"
    $PY tools/text/adapter_distill.py config/f1/f1.py config/f1/f1_cap.py --init $F1 --encoder clamp3 --out $INIT \
        --steps 2000 --batch 64 > $OUT/distill.log 2>&1
    ended $?
fi
if [[ " $ARMS " == *" c4 "* || " $ARMS " == *" c7 "* || " $ARMS " == *" pt"* || " $ARMS " == *" pi"* || " $ARMS " == *" pe6 "* || " $ARMS " == *" pfin"* || " $ARMS " == *" pn"* || " $ARMS " == *" m"[abctnv]* || "${WIN_EXTRA:-}${PLAIN_EXTRA:-}" == *--tables=* ]]; then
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

if [[ " $ARMS " == *" px"* || " $ARMS " == *" pn"* || " $ARMS " == *" m"[tnv]* || ${FIN_TABLES:-} == *tempo* ]]; then
    for s in gigamidi_train aria_train gigamidi_heldout_validation aria_validation gigamidi_clean_validation; do
        [ -s data/tables_tempo/$s.tables.npz ] && continue
        step "tables of $s, with tempo"
        $PY tools/pilots/build_tables.py --store data/cache/$s --labels data/labels --classes-from aria --tempo --out data/tables_tempo \
            >> $OUT/tables.log 2>&1
        ended $?
    done
fi

# 1. the micro-batch: the largest that runs 10 steps of the heaviest arm (all arms use it: same batches)
HEAVY=$(for a in pe6 pfin pfins2 pfinl piw pi px pxl mv ma mb mc c3a c3b c1b c4 c0 ptf ptw pt pc pw pf p0 p0s2 p0l pcs2; do [[ " $ARMS " == *" $a "* ]] && { echo $a; break; }; done)
[ -n "$HEAVY" ] || HEAVY=$([ $need_f1 = 1 ] && echo c0 || echo p0)
spec ${HEAVY:-c0} || { step "${HEAVY:-c0}: can't start"; exit 1; }
MICRO=${MICRO:-}
for m in $([ -z "$MICRO" ] && echo 32 16 8 4); do
    log=$OUT/probe_m$m.log
    rm -rf checkpoints/r0_probe
    $PY train.py config/f1/f1.py config/f1/f1_cap.py config/f1/f1_enc.py --init_ckpt=$BASE --text_encoder=clamp3 \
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
    if [ "${SKIP_DONE:-0}" = 1 ] && [ "$(tail -1 $OUT/$a/state 2>/dev/null | cut -d' ' -f1)" = done ]; then
        step "$a: done before (SKIP_DONE)"; continue
    fi
    spec $a || { step "$a skipped"; mkdir -p $OUT/$a; mark $a skipped; continue; }
    D=checkpoints/r0_$a
    mkdir -p $OUT/$a
    [ -s $BASE ] || { step "$a: no $BASE"; mark $a failed; continue; }
    if [ ! -s $D/model_bf16.pt ] || ! grep -q "^step $((AI - 1)):" $OUT/$a/steps.txt 2>/dev/null; then
        rm -rf $D
        mark $a training
        step "$a: encoder top $LAYERS, $AI it from $BASE, $EXTRA"
        START=(--init_ckpt=$BASE)
        if [ -n "$RESUME" ]; then  # a branch: the copied state goes on with this arm's schedule (train.py save_state_iters)
            mkdir -p $D && cp $RESUME $D/ckpt.pt && START=(--init_from=resume)
        fi
        # shellcheck disable=SC2086
        $PY train.py config/f1/f1.py config/f1/f1_cap.py config/f1/f1_enc.py $CFG "${START[@]}" --text_encoder=clamp3 \
            --text_train_layers=$LAYERS --out_dir=$D --wandb_run_name=r0-$a --max_iters=$AI --lr_decay_iters=$AI \
            --batch_size=$MB --gradient_accumulation_steps=$((WIN / MB)) --act_ckpt=0 \
            --eval_iters=$(( (EVW + MB - 1) / MB )) $EXTRA > $OUT/$a/train.log 2>&1
        code=$?; ended $code
        [ $code = 0 ] && rm -f $D/ckpt.pt  # the finished run's optimizer state (~3 GB): nothing reads it
        tr '\r' '\n' < $OUT/$a/train.log | grep -E "^step [0-9]+:" | cut -c1-600 > $OUT/$a/steps.txt
        cut -c1-300 $OUT/$a/steps.txt | sed 's/^/    /' | tee -a $OUT/steps.log
    fi
    [ -s $D/model_bf16.pt ] || { step "$a: no weights, evals skipped"; mark $a failed; upload; continue; }
    [ "$WEIGHTS" = all ] && ln -f $D/model_bf16.pt $OUT/$a/model_bf16.pt
    if [ -n "$EVAL_EXTRA" ] && [ -s results/caption_head/head.pt ]; then
        $PY tools/caption_head/attach.py $D --head results/caption_head/head.pt \
            --tables $TAB_DIR/gigamidi_train.tables.npz --table-names $TAB_NAMES >> $OUT/$a/attach.log 2>&1
    fi

    if [[ $TAB_NAMES == *named* ]] && [ -s $D/caption_table_head.pt ]; then
        mark $a note_follow
        step "$a: loudness, pace, register, texture, expression as the caption asks (174 captions)"
        $PY eval/compare/note_follow.py --checkpoint $D --out $OUT/note_follow/r0_$a --batch 32 > $OUT/$a/note_follow.log 2>&1
        ended $?
        grep -E "^\| " $OUT/$a/note_follow.log 2>/dev/null | sed 's/^/    /' | tee -a $OUT/steps.log
    fi

    mark $a eval2048
    step "$a: held-out CE at block 2048"
    # shellcheck disable=SC2086
    $PY train.py config/f1/f1.py --init_ckpt=$D/model_bf16.pt --text_encoder=clamp3 --eval_only=True --batch_size=8 \
        --act_ckpt=0 --wandb_log=False --save_every=0 --save_pre_cooldown=False --ckpt_interval_min=0 \
        --out_dir=checkpoints/r0_eval2048 $EVAL_EXTRA > $OUT/$a/eval2048.log 2>&1
    ended $?
    tr '\r' '\n' < $OUT/$a/eval2048.log | grep -E "^step 0:" | cut -c1-300 | sed 's/^/    /' | tee -a $OUT/steps.log

    if [ "${LONG_CONTEXT:-0}" = 1 ] && [[ $a == pfinh* || $a == mvh ]]; then  # the two endings' long pieces: loss by position to 8,192 notes
        mark $a long_context
        step "$a: held-out loss by position, contexts 2,048 / 4,096 / 8,192 (32 files)"
        $PY eval/probes/long_context.py --checkpoints $D --blocks 2048,4096,8192 --files 32 --batch 2 \
            --out $OUT/$a/long_context > $OUT/$a/long_context.log 2>&1
        ended $?
        grep -E "^\| " $OUT/$a/long_context/summary.md 2>/dev/null | head -12 | sed 's/^/    /' | tee -a $OUT/steps.log
    fi

    mark $a length
    step "$a: length control (30 / 60 / 120 s and none, 128 pieces each)"
    $PY eval/compare/length_follow.py --checkpoints $D --lengths 30,60,120 --rows 128 --batch 32 \
        --out $OUT/$a/length_follow \
        > $OUT/$a/length_follow.log 2>&1
    ended $?
    grep -E "^\| (checkpoint|r0_$a) " $OUT/$a/length_follow/summary.md 2>/dev/null | sed 's/^/    /' | tee -a $OUT/steps.log

    mark $a opening_gain
    step "$a: text gain per position after BOS"
    $PY eval/probes/opening_gain.py $D --windows 200 --device cuda > $OUT/$a/opening_gain.txt 2>&1
    ended $?
    grep -E "^ *0-31 " $OUT/$a/opening_gain.txt | sed 's/^/    0-31: /' | tee -a $OUT/steps.log

    mark $a slot_distance
    step "$a: caption-slot attention and influence by distance"
    $PY eval/probes/slot_distance.py $D --device cuda --windows 16 --notes 2048 --name r0_$a \
        > $OUT/$a/slot_distance.txt 2>&1
    ended $?
    cp results/probes/slot_distance_r0_$a.json $OUT/$a/ 2>/dev/null
    grep -E "^slot attention, own|^KL own" $OUT/$a/slot_distance.txt | sed 's/^/    /' | tee -a $OUT/steps.log

    mark $a text_eval
    step "$a: text_eval cfg 1 / 2"
    $PY eval/compare/text_eval.py --checkpoints $D --cfg 1,2 --out $OUT/text_eval > $OUT/$a/text_eval.log 2>&1
    ended $?

    mark $a midicaps
    step "$a: MidiCaps test captions, first $H2H"
    $PY eval/compare/head2head.py ours --system f1 --task midicaps --name r0_$a --prompts $H2H \
        --set checkpoint=$D > $OUT/$a/midicaps_gen.log 2>&1
    ended $?
    $PY eval/compare/h2h_midicaps.py score --first $H2H --draws 2000 > $OUT/$a/midicaps_score.log 2>&1
    cp results/head2head/midicaps/scores_first$H2H.* $OUT/ 2>/dev/null
    mkdir -p $OUT/midicaps && cp -r results/head2head/midicaps/r0_$a $OUT/midicaps/ 2>/dev/null
    grep -E "^\| (r0_$a|f1|midi_llm) \|" $OUT/scores_first$H2H.md 2>/dev/null | head -3 | cut -c1-250 \
        | sed 's/^/    /' | tee -a $OUT/steps.log
    if [ $a = p0l ]; then
        mark $a snapshots
        names=""
        for i in ${SNAP_ITS//,/ }; do
            [ -s $D/model_bf16_it$i.pt ] || { step "$a: no weights at it $i"; continue; }
            step "$a: it $i, first 200 MidiCaps captions"
            $PY eval/compare/head2head.py ours --system f1 --task midicaps --name r0_${a}_it$i --prompts 200 \
                --set checkpoint=$D/model_bf16_it$i.pt > $OUT/$a/midicaps_it$i.log 2>&1
            ended $?
            names+=" r0_${a}_it$i"
        done
        if [ -n "$names" ]; then
            $PY eval/compare/h2h_midicaps.py score --first 200 --stem scores_snaps --systems $names r0_$a --draws 2000 \
                > $OUT/$a/snaps_score.log 2>&1
            mv results/head2head/midicaps/scores_snaps.* $OUT/ 2>/dev/null
            for n in $names; do  # out of the folder the later arms' scores read: these have 200 files, not $H2H
                rm -rf $OUT/midicaps/$n; mv results/head2head/midicaps/$n $OUT/midicaps/
            done
            grep -E "^\| (r0_|real )" $OUT/scores_snaps.md 2>/dev/null | head -4 | cut -c1-250 | sed 's/^/    /' | tee -a $OUT/steps.log
        fi
    fi
    mark $a done
    upload
done

keep_weights
step "done"
touch $OUT/DONE
upload
if [ "${AUTO_STOP:-0}" = 1 ]; then
    $PY cloud/sync/ckpt.py results --run $RUN --auto-stop >> $OUT/upload.log 2>&1
fi
exit 0
