# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Pin list: the files of the caption sets as md5s of the final list, so that no later dedup or selection step drops them.

    .venv/bin/python data_prep/retrain_dataset/caption_pins.py \
        --sets results/caption_pilot results/caption_census results/caption_census2 results/caption_census3 [--all]

A row of a set's files.jsonl is pinned when it has a caption (its id is in the set's haiku.jsonl or qwen.jsonl; --all:
every row).
Each row is resolved to its file in final_list's files.npz:
  census_row    the row of the census store of the same name -> that store's files.csv md5
  md5           as it is (Galaxy: the MIDI file's md5; GigaMIDI pilot rows)
  aria_train    old store file -> its loose hash (census/hashes/aria_deduped.npz, checked against the local tokens)
                -> the census file kept with that hash (Aria sits inside Discover almost completely)
Writes next to the final lists:
  pinned_captioned.txt     md5 per line (the keep-list format); final_list.py --pin reads it
  pinned_captioned.jsonl   md5, source, split, set, id, via, and whether each rule keeps the file without the pin
Rows that resolve to no file of the final list are counted by reason and left out.
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root: data_prep.* / musicar.* imports
from data_prep.common.hashes import all_hashes  # noqa: E402
from data_prep.dedup.minhash_full import SOURCES  # noqa: E402


def kept_by_loose(census, sources):
    """{loose hash: md5} of the files the census keeps (first copy at the loose level), first source wins."""
    out = {}
    for s in sources:
        path = Path(census) / 'census' / 'manifests' / f'{s}.csv'
        if not path.exists():
            continue
        with open(path) as f:
            r = csv.reader(f)
            head = next(r)
            md5, status, loose = head.index('md5'), head.index('status'), head.index('loose')
            for row in r:
                if row[status] == 'kept':
                    out.setdefault(int(row[loose], 16), row[md5])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sets', nargs='+', required=True, help='caption folders (files.jsonl + haiku.jsonl / qwen.jsonl)')
    ap.add_argument('--all', action='store_true', help='pin every row of files.jsonl, captioned or not')
    ap.add_argument('--census-work', default='/media/dmytro-hilei/40B0-A677/musicar/data/datasets/census')
    ap.add_argument('--final-list', default='/media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1/final_list')
    ap.add_argument('--aria-store', default='/media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1/probe/store/aria_train')
    ap.add_argument('--out-dir', default=None, help='default: --final-list')
    args = ap.parse_args()
    out = Path(args.out_dir or args.final_list)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for d in map(Path, args.sets):
        done = None
        if not args.all:
            done = set()                               # captioned by Haiku or by the local Qwen
            for name in ('haiku.jsonl', 'qwen.jsonl'):
                if (d / name).exists():
                    done |= {json.loads(line)['id'] for line in open(d / name) if line.strip()}
        n = 0
        for line in open(d / 'files.jsonl'):
            row = json.loads(line)
            if done is None or row['id'] in done:
                rows.append(dict(row, set=d.name))
                n += 1
        print(f'{d}: {n:,} rows to pin', flush=True)

    census_md5 = {}                                    # census store -> md5 column of its files.csv
    for store in {r['store'] for r in rows if 'census_row' in r}:
        with open(Path(args.census_work) / 'cache' / store / 'files.csv') as f:
            census_md5[store] = [r['md5'] for r in csv.DictReader(f)]
    aria = [r for r in rows if r['store'] == 'aria_train' and not r.get('md5') and 'census_row' not in r]
    if aria:
        z = np.load(Path(args.census_work) / 'census' / 'hashes' / 'aria_deduped.npz')
        loose = z['loose'][z['store'] == 0]            # store 0 = the deduped tier's train split = the old aria_train
        idx = z['idx'][z['store'] == 0]
        assert np.array_equal(idx, np.arange(len(idx)))
        st = Path(args.aria_store)
        if (st / 'tokens.u16').exists():               # the table's rows are the old store's files: same hashes
            off = np.load(st / 'offsets.npy')
            assert len(off) - 1 == len(loose), (len(off) - 1, len(loose))
            tok = np.memmap(st / 'tokens.u16', np.uint16, 'r', shape=(int(off[-1]), 4))
            for r in aria[:200]:
                a, b = int(off[r['file']]), int(off[r['file'] + 1])
                h = all_hashes(np.asarray(tok[a:b]), np.zeros(b - a, np.uint8))[1]
                assert int(h) == int(loose[r['file']]), f"aria_train file {r['file']}: hash table differs from the tokens"
            print(f'aria: hash table equals the local tokens on {min(len(aria), 200)} files', flush=True)
        kept = kept_by_loose(args.census_work, SOURCES)
        print(f'census: {len(kept):,} kept files by loose hash', flush=True)

    f = np.load(out / 'files.npz' if (out / 'files.npz').exists() else Path(args.final_list) / 'files.npz')
    md5 = f['md5']
    order = np.argsort(md5)
    smd5 = md5[order]
    names, src, split = [str(s) for s in f['source_names']], f['source'], f['split']
    keeps = {k[5:]: f[k] for k in f.files if k.startswith('keep_')}

    why, seen, pins = Counter(), set(), []
    for r in rows:
        if 'census_row' in r:
            m, via = census_md5[r['store']][r['census_row']], 'census_row'
        elif r.get('md5'):
            m, via = r['md5'], 'md5'
        elif r['store'] == 'aria_train':
            m, via = kept.get(int(loose[r['file']])), 'aria loose hash'
            if m is None:
                why['aria file: no census file kept with its loose hash'] += 1
                continue
        else:
            why[f"{r['store']}: no md5 or census row"] += 1
            continue
        k = np.searchsorted(smd5, m.encode())
        if k == len(smd5) or smd5[k] != m.encode():
            why[f'{via}: md5 not in the final list table'] += 1
            continue
        p = int(order[k])
        if split[p] != 0:
            why['held-out file (validation / test)'] += 1
            continue
        if m in seen:
            why['same file as an earlier row'] += 1
            continue
        seen.add(m)
        pins.append(dict(md5=m, source=names[src[p]], set=r['set'], id=r['id'], via=via,
                         **{f'keep_{k_}': bool(v[p]) for k_, v in keeps.items()}))
    (out / 'pinned_captioned.txt').write_text(''.join(p['md5'] + '\n' for p in pins))
    with open(out / 'pinned_captioned.jsonl', 'w') as fo:
        for p in pins:
            fo.write(json.dumps(p) + '\n')
    print(f'pinned {len(pins):,} of {len(rows):,} rows -> {out}/pinned_captioned.txt')
    for k, v in why.items():
        print(f'  left out: {v:,}  {k}')
    by = Counter((p['source'], p['via']) for p in pins)
    for (s, via), v in sorted(by.items()):
        print(f'  {s:9s} via {via:16s} {v:>7,}')
    for k_ in keeps:
        print(f'  kept by {k_} without the pin: {sum(p["keep_" + k_] for p in pins):,}')


if __name__ == '__main__':
    main()
