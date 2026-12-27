# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Held-out piano set for the laptop pilots that sample random windows (captions, tables, mixtures).

Runs with --train_file_frac=0.98 train on the files loader.file_subset('aria_train', n, 0.98) keeps; the other 2% of
data/cache/aria_train become the store data/cache/ariafrac_validation, with their rows of the label tables, so
captions, genre and key exist for the held-out files too.

    .venv-cuda/bin/python tools/pilots/prep_aria_frac.py --labels <main checkout>/data/labels

Writes: data/cache/ariafrac_validation/{tokens.u16, offsets.npy, meta.json, source_index.npy} and, in data/labels/,
links to the aria_train label files plus ariafrac_validation.{features.npz, jsonl}.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from musicar.data.loader import file_subset  # noqa: E402

FRAC = 0.98


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--labels', required=True, help='folder with aria_train.features.npz and aria_train.jsonl')
    p.add_argument('--store', default='data/cache/aria_train')
    p.add_argument('--out', default='data/cache/ariafrac_validation')
    p.add_argument('--labels-out', default='data/labels')
    a = p.parse_args()
    src, dst, lab, lab_out = Path(a.store), Path(a.out), Path(a.labels), Path(a.labels_out)
    off = np.load(src / 'offsets.npy')
    n = len(off) - 1
    held = np.flatnonzero(~file_subset(src.name, n, FRAC))
    lens = np.diff(off)
    cols = int(round(os.path.getsize(src / 'tokens.u16') / 2 / off[-1]))
    tok = np.memmap(src / 'tokens.u16', dtype=np.uint16, mode='r').reshape(-1, cols)
    dst.mkdir(parents=True, exist_ok=True)
    out = np.memmap(dst / 'tokens.u16', dtype=np.uint16, mode='w+', shape=(int(lens[held].sum()), cols))
    o, pos = [0], 0
    for i in held:
        s, e = int(off[i]), int(off[i + 1])
        out[pos:pos + e - s] = tok[s:e]
        pos += e - s
        o.append(pos)
    out.flush()
    np.save(dst / 'offsets.npy', np.array(o, dtype=off.dtype))
    np.save(dst / 'source_index.npy', held)
    (dst / 'meta.json').write_text(json.dumps({
        'n_files': len(held), 'n_notes': pos, 'n_empty_or_failed': 0,
        'source': f'{src.name}: the files outside file_subset({src.name!r}, n, {FRAC})'}))
    print(f'{dst}: {len(held):,} files, {pos:,} notes ({pos / off[-1]:.2%}), '
          f'{int((lens[held] >= 2047).sum()):,} files of 2,047+ notes')

    lab_out.mkdir(parents=True, exist_ok=True)
    for name in (f'{src.name}.features.npz', f'{src.name}.jsonl'):
        link = lab_out / name
        if not link.exists():
            link.symlink_to((lab / name).resolve())
    feats = np.load(lab / f'{src.name}.features.npz')
    assert all(len(feats[k]) == n for k in feats.files), 'label table and store disagree on the file count'
    np.savez(lab_out / f'{dst.name}.features.npz', **{k: feats[k][held] for k in feats.files})
    new = {int(f): i for i, f in enumerate(held)}
    rows = []
    for line in (lab / f'{src.name}.jsonl').read_text().splitlines():
        row = json.loads(line)
        if int(row['file']) in new:
            row['file'] = type(row['file'])(new[int(row['file'])])
            rows.append(json.dumps(row, ensure_ascii=False))
    (lab_out / f'{dst.name}.jsonl').write_text('\n'.join(rows) + '\n')
    print(f'{lab_out}: {len(rows):,} of {len(held):,} held-out files have a metadata row')


if __name__ == '__main__':
    main()
