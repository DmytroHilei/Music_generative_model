#!/bin/bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Release evals of musicar-L-caption version 3 (the build without Haiku captions) on the laptop, one model on the GPU at a
# time, every step under a RAM cap. Repeats the measurements behind the version-2 numbers in README.md and
# docs/model_cards/musicar-L-caption.md with the same prompts and scorers, then the two fixed rules of
# cloud/campaigns/v3_nohaiku/README.md:
#   pair     raw f1 preset, first 500 MidiCaps test captions (495 scored), both endings -> bench/models/v3_pair.py:
#            ending rule (pfinhl vs pfinh) and the Haiku rule (no-Haiku vs Haiku r0_pfinh, results/cap1/midicaps/r0_pfinh)
#   pos      loss by position to 8,192 notes, 32 held-out files, no captions (bench/models/pos_probe.py): the ending
#            rule's long-loss condition (notes 4,096-8,192 of B no worse than A)
#   pick     checkpoints/v3 -> the ending the rules pick (or PICK=pfinh|pfinhl)
#   mc200    shipped presets (caption_v2 + caption_v3, gap caps on) on the MidiCaps first 200, scored like the card
#            (h2h_midicaps.py score --first 200 --draws 2000), plus the silence table
#   text     28 captions x 16 pieces at 60 s (head2head.py --task text), scored with every stored system
#   te       text_eval: 16 x 512 notes per caption, shipped settings and guidance 2 ("What the caption changes")
#   length   length_follow.py at 30 / 60 / 120 s, 32 rows (model alone)
#   ce       held-out loss at 2,048 notes (train.py --eval_only) - only if EVAL_CE=1 (needs the training stores)
# Outputs in results/v3_release/ (and results/head2head/<task>/<name>); finished pieces are skipped, so a stopped run
# goes on where it was. Nothing is uploaded.
#   setsid systemd-inhibit --what=sleep:idle:handle-lid-switch --why="v3 release evals" \
#     bash bench/models/v3_release_evals.sh >> logs/v3_release_evals.log 2>&1 < /dev/null &
# Another build under the same settings (steps mc200 text te length), scored next to v3 and version 2:
#   NAME=v3b MODEL=/data/musicar_checkpoints/v3nh_pfinhl STEPS="mc200 text te length" bash bench/models/v3_release_evals.sh
# env: NAME (v3: names checkpoints/<NAME>, the output folders and results/<NAME>_release), MODEL (linked as checkpoints/<NAME>),
# STEPS (pair pos pick mc200 text te length), PICK, MEM (5G per step), CK_DIR (/data/musicar_checkpoints)
set -u
cd "$(dirname "$0")/../.." || exit 1
MAIN=$(git rev-parse --path-format=absolute --git-common-dir 2>/dev/null | sed 's#/\.git$##')
MAIN=${MAIN:-$HOME/pythonProjects/MusicAutoregresiveModel}
STEPS=${STEPS:-pair pos pick mc200 text te length}
MEM=${MEM:-5G}
CK_DIR=${CK_DIR:-/data/musicar_checkpoints}
A=$CK_DIR/v3nh_pfinh          # ending A (healed 7,200-step run)
B=$CK_DIR/v3nh_pfinhl         # ending B (healed 11,600-step run)
HAIKU=$CK_DIR/r0_pfinh        # the first V3 build (Haiku captions), reference only
NAME=${NAME:-v3}
O=results/${NAME}_release
H=results/head2head
PY=$MAIN/.venv-cuda/bin/python
export PYTHONPATH="$MAIN/logs/gen_search/textpkgs${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
mkdir -p $O logs
step() { echo "=== [v3rel $(date +%T)] $*" | tee -a $O/steps.log; }
has() { [[ " $STEPS " == *" $1 "* ]]; }
capped() { systemd-run --user --scope -q -p MemoryMax=$MEM -p MemorySwapMax=0 "$@"; }

# the comparison folders of the main checkout, linked read-only; new outputs are written here
link() { [ -e "$2" ] || [ ! -e "$1" ] || { mkdir -p "$(dirname "$2")"; ln -s "$1" "$2"; }; }
for t in midicaps text; do
  for f in prompts.json prompts eligible.json real real_all midi_llm text2midi caption_v2 f1 enc_clamp3_t2_key; do
    link $MAIN/$H/$t/$f $H/$t/$f
  done
done
link $MAIN/data/datasets/music-stores data/datasets/music-stores
link $MAIN/data/labels data/labels
link "$(readlink -f $MAIN/checkpoints/caption_v2)" checkpoints/caption_v2

gpu_free() {  # waits until no other process holds the GPU (the public engine unloads after its idle time)
  local n=0
  while [ $n -lt 3 ]; do
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; then n=$((n + 1)); else n=0; fi
    sleep 20
  done
}
need() { until [ -s "$1/model_bf16.pt" ] && [ -s "$1/caption_table_head.pt" ]; do sleep 120; done; }

if has pair || has pos; then
  step "waiting for both endings in $CK_DIR (v3nh-fetch)"
  need $A; need $B
  step "both endings there"
fi

if has pair; then
  for e in pfinh pfinhl; do
    gpu_free; step "raw f1, MidiCaps first 500: nh_$e"
    capped $PY eval/compare/head2head.py ours --system f1 --task midicaps --prompts 500 --name nh_$e \
      --set checkpoint=$CK_DIR/v3nh_$e > $O/gen_nh_$e.log 2>&1
    step "nh_$e: exit $?, $(ls $H/midicaps/nh_$e/*.mid 2>/dev/null | wc -l) files"
  done
  capped $PY bench/models/v3_pair.py --prompts $H/midicaps/prompts.json \
    --system nh_pfinh=$H/midicaps/nh_pfinh --system nh_pfinhl=$H/midicaps/nh_pfinhl \
    --system haiku_pfinh=$MAIN/results/cap1/midicaps/r0_pfinh \
    --rule ending:nh_pfinhl:nh_pfinh --rule haiku:nh_pfinh:haiku_pfinh --rule haiku:nh_pfinhl:haiku_pfinh \
    --out $O/pair.md 2>&1 | grep -viE "warn" > $O/pair.log
  step "pair: $(grep -E '^- ' $O/pair.md | tr '\n' ' ')"
fi

if has pos; then
  gpu_free; step "loss by position to 8,192 notes, 32 files"
  capped $PY bench/models/pos_probe.py - 8192 32 $O/pos.json \
    "nh_pfinh=$A,nh_pfinhl=$B,haiku_pfinh=$HAIKU" "nh_pfinhl:nh_pfinh,nh_pfinh:haiku_pfinh,nh_pfinhl:haiku_pfinh" \
    2>&1 | grep -viE "warn|register_constant" > $O/pos.log
  step "pos: exit ${PIPESTATUS[0]}"; grep -E " - " $O/pos.log | sed 's/^/    /' | tee -a $O/steps.log
fi

if has pick; then
  if [ -z "${PICK:-}" ]; then
    for e in pfinh pfinhl; do  # the rules need both endings in full: 495+ files each, the pair table and the position losses
      n=$(ls $H/midicaps/nh_$e/*.mid 2>/dev/null | wc -l)
      [ "$n" -ge 495 ] || { step "pick: nh_$e has $n files, stopping (rerun, or set PICK)"; exit 1; }
    done
    grep -q "^- ending rule" $O/pair.md 2>/dev/null && [ -s $O/pos.json ] || { step "pick: pair.md or pos.json missing, stopping"; exit 1; }
    PICK=pfinh
    long=$($PY - <<'PY' 2>/dev/null
import json, numpy as np
r = json.load(open('results/v3_release/pos.json'))['res']
print(f"{np.mean(r['nh_pfinhl']['long'][-1]) - np.mean(r['nh_pfinh']['long'][-1]):+.4f}")
PY
)
    [ -n "$long" ] || { step "pick: no position loss for both endings, stopping"; exit 1; }
    if grep -q "nh_pfinhl REPLACES" $O/pair.md 2>/dev/null && [ -n "$long" ] && [[ "$long" != +* || "$long" == "+0.0000" ]]; then
      PICK=pfinhl
    fi
    step "rule pick: $PICK (B - A loss at notes 4,096-8,192: ${long:-not measured})"
  fi
  ln -sfn $CK_DIR/v3nh_$PICK checkpoints/v3
  echo $PICK > $O/pick.txt
  step "checkpoints/v3 -> $(readlink checkpoints/v3)"
fi
if [ -n "${MODEL:-}" ]; then
  [ "$NAME" != v3 ] || { step "MODEL needs its own NAME (v3 is the picked ending)"; exit 1; }
  need $MODEL; ln -sfn $MODEL checkpoints/$NAME; step "checkpoints/$NAME -> $(readlink checkpoints/$NAME)"
fi
[ -L checkpoints/$NAME ] || { step "no checkpoints/$NAME (run the pick step or set PICK)"; exit 1; }

if has mc200; then
  gpu_free; step "shipped presets, MidiCaps first 200"
  capped $PY eval/compare/head2head.py ours --system v3 --name $NAME --set checkpoint=checkpoints/$NAME --task midicaps --prompts 200 > $O/mc200_gen.log 2>&1
  step "generation: exit $?"
  capped $PY eval/compare/h2h_midicaps.py score --first 200 --draws 2000 --stem ${NAME}_first200 > $O/mc200_score.log 2>&1
  step "score: exit $?"; cp $H/midicaps/${NAME}_first200.* $O/ 2>/dev/null
  capped $PY - $NAME <<'PY' 2>&1 | grep -vi warn > $O/silences.md
import json, sys
from pathlib import Path
import numpy as np, pretty_midi
d = Path('results/head2head/midicaps')
P = json.loads((d / 'prompts.json').read_text())['prompts'][:200]
names = [('real', 'real files'), (sys.argv[1], sys.argv[1] + ', shipped presets'), ('caption_v2', 'v2, caption_v2 0.3.10'), ('midi_llm', 'MIDI-LLM'),
         ('text2midi', 'Text2midi')]
print('# Silences in the MidiCaps first 200 (pretty_midi note times, whole files)\n')
print('| system | files | opening > 1 s | opening > 3 s | inside gap > 4 s | inside gap > 8 s | longest inside gap (median) |')
print('|---|---|---|---|---|---|---|')
for n, label in names:
    first, gmax = [], []
    for p in P:
        f = d / n / f"{p['id']}_0.mid"
        if not f.exists():
            continue
        try:
            notes = sorted((x.start, x.end) for i in pretty_midi.PrettyMIDI(str(f)).instruments for x in i.notes)
        except Exception:
            continue
        if not notes:
            continue
        reach, g = notes[0][1], 0.0
        for s, e in notes[1:]:
            g = max(g, s - reach); reach = max(reach, e)
        first.append(notes[0][0]); gmax.append(g)
    if first:
        first, gmax = np.array(first), np.array(gmax)
        print(f'| {label} | {len(first)} | {np.mean(first > 1):.2f} | {np.mean(first > 3):.2f} | {np.mean(gmax > 4):.2f} | '
              f'{np.mean(gmax > 8):.2f} | {np.median(gmax):.2f} s |')
PY
  step "silences: exit ${PIPESTATUS[0]}"
fi

if has text; then
  gpu_free; step "text head-to-head, 28 captions x 16"
  capped $PY eval/compare/head2head.py ours --system v3 --name $NAME --set checkpoint=checkpoints/$NAME --task text --samples 16 --batch 8 > $O/text_gen.log 2>&1
  step "generation: exit $?"
  capped $PY eval/compare/head2head.py score --task text --out scores_text_$NAME > $O/text_score.log 2>&1
  step "score: exit $?"; cp $H/scores_text_$NAME.* $O/ 2>/dev/null
  grep -E "^\| (system|v3|$NAME|caption_v2|f1|midi_llm|text2midi) \|" $O/scores_text_$NAME.md 2>/dev/null | sed 's/^/    /' | tee -a $O/steps.log
fi

if has te; then
  # the shipped settings: caption_v2's (v2_fix10.sh GPTF) with caption_v3's changes; eos-ramp and keep-style do not
  # apply at a fixed 512 notes
  V3S="cfg=4.0,cfg_notes=32,temperature=1.1,top_p=0.96,dry=1.0,dry_key=pitch_class,dry_allowed=16,runaway=40,push=5,tempo_lock=4,tempo_notes=64,tempo_beat=2,first_gap=1,max_gap=4"
  gpu_free; step "text_eval: shipped settings and guidance 2"
  capped $PY eval/compare/text_eval.py --checkpoints checkpoints/$NAME --out $O/text_eval --rows 16 --notes 512 --midi 2 \
    --setting "v3:$V3S" --setting "cfg2:cfg=2" > $O/text_eval.log 2>&1
  step "text_eval: exit $?"; head -20 $O/text_eval/summary.md 2>/dev/null | sed 's/^/    /' | tee -a $O/steps.log
fi

if has length; then
  gpu_free; step "length control at 30 / 60 / 120 s"
  capped $PY eval/compare/length_follow.py --checkpoints checkpoints/$NAME --lengths 30,60,120 --rows 32 --batch 16 \
    --out $O/length_follow > $O/length_follow.log 2>&1
  step "length: exit $?"; tail -12 $O/length_follow.log | sed 's/^/    /' | tee -a $O/steps.log
fi

if [ "${EVAL_CE:-0}" = 1 ]; then
  gpu_free; step "held-out loss at 2,048 notes"
  capped $PY train.py config/f1/f1.py --eval_only=True --init_from=resume --out_dir=checkpoints/$NAME > $O/ce.log 2>&1
  step "ce: exit $?"; grep -iE "val|loss" $O/ce.log | tail -4 | sed 's/^/    /' | tee -a $O/steps.log
fi
step "done"
