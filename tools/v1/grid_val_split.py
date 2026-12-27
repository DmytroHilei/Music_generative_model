# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Validation sub-stores of a pilot-B pair (tools/v1/pair_stores.py) by the v1 files' grid_share, the same files in v0
and v1, so the grid arms' gain can be read where their timing inputs are known (grid_share >= threshold) and where
they are 'unknown':

    <pairs>/<name>_{v0,v1}_validation  ->  <pairs>/<name>_{v0,v1}grid_validation   grid_share >= threshold
                                           <pairs>/<name>_{v0,v1}free_validation   the rest
Every per-note file of the store (tokens.u16, programs.u8, the v1 columns) is cut the same way; files.csv rows and
meta.json follow. Evaluate with train.py --eval_only --val_csv_path=store:<pairs>/<name>_v1grid (tools/pilots/b_eval.sh).
    PYTHONPATH=. .venv/bin/python tools/v1/grid_val_split.py --pairs data/datasets/b_pairs --name galaxy
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

DTYPES = {'.u16': np.uint16, '.u8': np.uint8}


def cut(src, dst, keep):
    """Write the files of store src where keep (per file, store order) is True to dst."""
    offsets = np.load(src / 'offsets.npy')
    n = int(offsets[-1])
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    spans = [(int(a), int(b)) for a, b, k in zip(offsets[:-1], offsets[1:], keep) if k]
    for f in sorted(src.iterdir()):
        if f.suffix not in DTYPES:
            continue
        dt = DTYPES[f.suffix]
        width = f.stat().st_size // (n * np.dtype(dt).itemsize)
        assert width * n * np.dtype(dt).itemsize == f.stat().st_size, f'{f}: size is not n_notes x width'
        a = np.memmap(f, dtype=dt, mode='r', shape=(n, width) if width > 1 else (n,))
        with open(dst / f.name, 'wb') as out:
            for s, e in spans:
                out.write(np.ascontiguousarray(a[s:e]).tobytes())
    lens = [e - s for s, e in spans]
    np.save(dst / 'offsets.npy', np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))
    with open(src / 'files.csv') as f:
        rows = list(csv.reader(f))
    with open(dst / 'files.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(rows[0])
        w.writerows(r for r, k in zip(rows[1:], keep) if k)
    meta = json.loads((src / 'meta.json').read_text())
    meta.update(n_files=len(lens), n_notes=int(sum(lens)), cut_from=str(src))
    (dst / 'meta.json').write_text(json.dumps(meta, indent=1))
    return len(lens), int(sum(lens))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--threshold', type=float, default=0.8)
    a = ap.parse_args()
    pairs = Path(a.pairs)
    with open(pairs / f'{a.name}_v1_validation' / 'files.csv') as f:
        rows = list(csv.DictReader(f))
    grid = np.array([float(r['grid_share']) >= a.threshold for r in rows])
    with open(pairs / f'{a.name}_v0_validation' / 'files.csv') as f:
        md5_v0 = [r['md5'] for r in csv.DictReader(f)]
    assert md5_v0 == [r['md5'] for r in rows], 'v0 and v1 validation stores hold different files'
    for fmt in ('v0', 'v1'):
        src = pairs / f'{a.name}_{fmt}_validation'
        for part, keep in (('grid', grid), ('free', ~grid)):
            files, notes = cut(src, pairs / f'{a.name}_{fmt}{part}_validation', keep)
            print(f'{a.name}_{fmt}{part}_validation: {files:,} files, {notes:,} notes')


if __name__ == '__main__':
    main()
