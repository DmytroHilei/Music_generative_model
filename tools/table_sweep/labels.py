# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Caption inputs of a table-sweep store (a v1 store with files.csv md5s, cloud/campaigns/table_sweep): the rows of other
stores' label and caption tables moved to this store's file indices by md5.

    python tools/table_sweep/labels.py --store <dir>/sweepgiga_train --labels-out <labels> --captions-out <captions> \
        --source-labels data/labels/gigamidi_train.jsonl \
        --free gigamidi_train=data/captions_nohaiku/train/gigamidi_train.free.jsonl \
        --free galaxy_sample_full=data/captions_nohaiku/train/galaxy_sample_full.free.jsonl \
        --exclude /data/polyhymnia_captions/heldout_captioned.txt --exclude /data/polyhymnia_captions/midicaps_test.json

Writes <labels-out>/<store>.jsonl (source labels: gigamidi meta, midicaps caption; 'file' = this store's index) and
<captions-out>/<store>.free.jsonl (free-text captions). A free-caption row of store S, file i finds its md5 through the
caption sets' files.jsonl (results/caption_census*/files.jsonl: store, file, md5); rows without an md5 there are skipped.
Refuses (exit 1) when a file of the store has an md5 of an --exclude list (held-out songs) or a caption row is by Haiku.
"""
import argparse
import csv
import glob
import json
import sys
from collections import Counter
from pathlib import Path


def md5_list(path):
    """md5s of a text list (one per line) or a prompt json ({'prompts': [{'md5': ...}]} / [{'md5': ...}])."""
    p = Path(path)
    if p.suffix == '.json':
        d = json.loads(p.read_text())
        rows = d.get('prompts', d.get('rows', [])) if isinstance(d, dict) else d
        return {r['md5'] for r in rows if isinstance(r, dict) and r.get('md5')}
    return set(p.read_text().split())


def caption_md5(sets_glob):
    """(store, file) -> md5 of every caption-set file row that states its md5."""
    out = {}
    for fj in sorted(glob.glob(sets_glob)):
        for line in open(fj):
            r = json.loads(line)
            if r.get('md5'):
                out[(r['store'], int(r['file']))] = r['md5']
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--store', required=True)
    p.add_argument('--labels-out', required=True)
    p.add_argument('--captions-out', required=True)
    p.add_argument('--source-labels', action='append', default=[], help='a <store>.jsonl with md5 per row')
    p.add_argument('--free', action='append', default=[], metavar='STORE=PATH', help="a store's .free.jsonl")
    p.add_argument('--caption-sets', default='results/caption_census*/files.jsonl')
    p.add_argument('--exclude', action='append', default=[], help='md5 list (.txt) or prompt file (.json) of held-out songs')
    a = p.parse_args(argv)
    store = Path(a.store)
    with open(store / 'files.csv') as f:
        md5s = [r['md5'] for r in csv.DictReader(f)]
    index = {m: i for i, m in enumerate(md5s)}
    name, n = store.name, Counter()
    held = set().union(*(md5_list(x) for x in a.exclude)) if a.exclude else set()
    bad = held & set(index)
    if bad:
        print(f'{name}: {len(bad)} held-out files in the store, e.g. {sorted(bad)[:3]}', file=sys.stderr)
        sys.exit(1)

    rows = {}
    for path in a.source_labels:
        for line in open(path):
            r = json.loads(line)
            i = index.get(r.get('md5'))
            if i is None or i in rows:
                continue
            rows[i] = dict(r, file=i)
            n['source label rows'] += 1
    Path(a.labels_out).mkdir(parents=True, exist_ok=True)
    (Path(a.labels_out) / f'{name}.jsonl').write_text(''.join(json.dumps(rows[i], ensure_ascii=False) + '\n'
                                                              for i in sorted(rows)))

    key2md5 = caption_md5(a.caption_sets) if a.free else {}
    free = {}
    for spec in a.free:
        src, path = spec.split('=', 1)
        for line in open(path):
            r = json.loads(line)
            if str(r.get('by', '')).startswith('haiku'):
                print(f'{path}: a Haiku caption row (file {r["file"]})', file=sys.stderr)
                sys.exit(1)
            m = key2md5.get((src, int(r['file'])))
            if m is None:
                n[f'{src}: caption rows without an md5'] += 1
                continue
            i = index.get(m)
            if i is None or i in free:
                continue
            free[i] = dict(r, file=i, from_store=src)
            n[f'free captions from {src}'] += 1
    Path(a.captions_out).mkdir(parents=True, exist_ok=True)
    (Path(a.captions_out) / f'{name}.free.jsonl').write_text(''.join(json.dumps(free[i], ensure_ascii=False) + '\n'
                                                                     for i in sorted(free)))
    by = Counter(r.get('by') for r in free.values())
    print(f'{name}: {len(md5s):,} files, {len(rows):,} with source labels, {len(free):,} with free captions '
          f'({", ".join(f"{k} {v:,}" for k, v in sorted(by.items(), key=str))}); {dict(n)}', flush=True)


if __name__ == '__main__':
    main()
