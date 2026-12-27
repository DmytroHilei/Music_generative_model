#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# The table sweep's data folder (cloud/campaigns/table_sweep/README.md "Data"), on the laptop, step by step; a step whose output is
# there is skipped. Run every step under a RAM cap (~/.claude/CLAUDE.md):
#   systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 tools/table_sweep/build.sh
# env: OUT (the data folder, then uploaded by tools/table_sweep/hub_data.py), GIGA_TRAIN / GIGA_VAL (folders of <md5>.mid from
# fetch_gigamidi.py) + GIGA_TRAIN_LIST / GIGA_VAL_LIST (md5 lists), GALAXY (the v1 galaxy_new store with sources.zlib) +
# GALAXY_TRAIN_INDEX / GALAXY_VAL_INDEX (its index cut to the lists) + GALAXY_TRAIN_LIST / GALAXY_VAL_LIST, FINAL (final list folder:
# genre_table.npz), HELD (md5 lists / prompt files that must not be in any training store, space separated), CAPTIONS (the no-Haiku
# captions: <store>.free.jsonl), SOURCE_LABELS (label rows with md5), SETS (caption sets' files.jsonl glob), HEAD_DATA (the caption
# head's texts.jsonl + emb.npy, no Haiku), EVAL_PROMPTS (caption_eval prompt files), WORKERS, MIN_FREE_GB, DELETE_MIDI=1 (remove
# GIGA_TRAIN once its store is complete: disk for the Galaxy store), GENRE_PY (+ GENRE_PYTHONPATH): step 3b.
set -euo pipefail
cd "$(dirname "$0")/../.."
MAIN="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
PY=${PY:-$MAIN/.venv/bin/python}
export PYTHONPATH=$PWD
: "${OUT:?OUT: the sweep data folder}"
: "${GIGA_TRAIN:?}" "${GIGA_VAL:?}" "${GIGA_TRAIN_LIST:?}" "${GIGA_VAL_LIST:?}"
: "${GALAXY:?}" "${GALAXY_TRAIN_INDEX:?}" "${GALAXY_VAL_INDEX:?}" "${GALAXY_TRAIN_LIST:?}" "${GALAXY_VAL_LIST:?}"
: "${FINAL:?}" "${HELD:?}" "${CAPTIONS:?}" "${SOURCE_LABELS:?}" "${HEAD_DATA:?}" "${EVAL_PROMPTS:?}"
SETS=${SETS:-$MAIN/results/caption_census*/files.jsonl}
WORKERS=${WORKERS:-4}
MIN_FREE_GB=${MIN_FREE_GB:-6}
ST=$OUT/stores LAB=$OUT/labels CAP=$OUT/captions
mkdir -p $ST $LAB $CAP $OUT/eval $OUT/caption_head
say() { echo "=== [build $(date +%T)] $*"; }

# 1. v1 stores (v1_stream resumes from its done.txt; FINISHED = complete)
store() {  # name mode input list [index]
    local name=$1 mode=$2 input=$3 list=$4 index=${5:-}
    [ -e $ST/$name/FINISHED ] && return 0
    say "store $name ($mode)"
    $PY data_prep/retrain_dataset/v1_stream.py $mode --input $input --out $ST/$name --keep-list $list \
        ${index:+--index $index} --min-free-gb $MIN_FREE_GB --no-keep-midi
    rm -rf $ST/$name/_scratch
}
store sweepgiga_validation archive $GIGA_VAL $GIGA_VAL_LIST
store sweepgalaxy_validation zlib $GALAXY $GALAXY_VAL_LIST $GALAXY_VAL_INDEX
store sweepgiga_train archive $GIGA_TRAIN $GIGA_TRAIN_LIST
[ "${DELETE_MIDI:-0}" = 1 ] && [ -e $ST/sweepgiga_train/FINISHED ] && [ -d $GIGA_TRAIN ] && { say "removing $GIGA_TRAIN (stored)"; rm -rf $GIGA_TRAIN; }
store sweepgalaxy_train zlib $GALAXY $GALAXY_TRAIN_LIST $GALAXY_TRAIN_INDEX
NAMES="sweepgiga_train sweepgiga_validation sweepgalaxy_train sweepgalaxy_validation"

# 2. no held-out song in a training store, no training song in a validation store
$PY - $ST "$HELD" <<'PYEOF'
import csv, sys
from pathlib import Path
sys.path.insert(0, 'tools/table_sweep')
from labels import md5_list
st = Path(sys.argv[1])
held = set().union(*(md5_list(p) for p in sys.argv[2].split()))
md5 = {n: {r['md5'] for r in csv.DictReader(open(st / n / 'files.csv'))}
       for n in ('sweepgiga_train', 'sweepgiga_validation', 'sweepgalaxy_train', 'sweepgalaxy_validation')}
train = md5['sweepgiga_train'] | md5['sweepgalaxy_train']
val = md5['sweepgiga_validation'] | md5['sweepgalaxy_validation']
bad = (train & held, train & val)
for n, s in md5.items():
    print(f'{n}: {len(s):,} files')
assert not bad[0], f'{len(bad[0])} held-out songs in a training store'
assert not bad[1], f'{len(bad[1])} songs in both a training and a validation store'
print(f'held-out check: 0 of {len(held):,} held-out songs and 0 validation songs in training')
PYEOF

# 3. per-file features (instruments, tempo, key) and the tables: classifier genre (by md5), key, tempo, named
for s in $NAMES; do
    [ -s $LAB/computed/$s.features.npz ] || { say "features $s"; $PY data_prep/labels/computed/song_features.py --stores $ST/$s --out-dir $LAB --workers $WORKERS; }
    [ -s $LAB/$s.tables.npz ] || { say "tables $s"; $PY tools/pilots/build_tables.py --store $ST/$s --labels $LAB \
        --genre-npz $FINAL/genre_table.npz --named --tempo; }
done

# 3b. held-out GigaMIDI files are "unknown" in genre_table.npz: their genre from the classifier itself (a CUDA python with musicar_tok:
# GENRE_PY, GENRE_PYTHONPATH), on the MIDI in GIGA_VAL
if [ -n "${GENRE_PY:-}" ] && grep -q '"genre_known": 0.0' $LAB/sweepgiga_validation.tables.json; then
    say "genre of sweepgiga_validation from the classifier"
    PYTHONPATH=$PWD:${GENRE_PYTHONPATH:-} $GENRE_PY tools/table_sweep/genre_heldout.py --store $ST/sweepgiga_validation --labels $LAB --midi $GIGA_VAL
fi
grep -q '"genre_known": 0.0' $LAB/sweepgiga_validation.tables.json && echo "WARNING: sweepgiga_validation has no genre (set GENRE_PY)"

# 4. source labels and the no-Haiku free captions, moved to the stores' file indices by md5
EXC=(); for h in $HELD; do EXC+=(--exclude $h); done
for s in sweepgiga_train sweepgalaxy_train sweepgiga_validation sweepgalaxy_validation; do
    [ -s $CAP/$s.free.jsonl ] && continue
    say "labels and captions $s"
    case $s in *_train) ex=("${EXC[@]}") ;; *) ex=() ;; esac
    $PY tools/table_sweep/labels.py --store $ST/$s --labels-out $LAB --captions-out $CAP --source-labels $SOURCE_LABELS \
        --free gigamidi_train=$CAPTIONS/gigamidi_train.free.jsonl --free galaxy_sample_full=$CAPTIONS/galaxy_sample_full.free.jsonl \
        --caption-sets "$SETS" "${ex[@]}"
done
! grep -lq '"by": "haiku' $CAP/*.free.jsonl || { echo "Haiku captions in $CAP"; exit 1; }

# 5. the caption -> table head with the classifier's 18 genres (no Haiku texts), key templates from the training tables
if [ ! -s $OUT/caption_head/head18.pt ]; then
    say "caption head, 18 genres"
    $PY tools/caption_head/train.py --dir $HEAD_DATA --key-table $LAB/sweepgiga_train.tables.npz --genres classifier \
        --out $OUT/caption_head/head18.pt ${HEAD_ARGS:-}
fi

# 6. the eval captions
for f in $EVAL_PROMPTS; do [ -e $OUT/eval/$(basename $f) ] || cp $f $OUT/eval/; done
say "done: $(du -sh $OUT | cut -f1) in $OUT"
