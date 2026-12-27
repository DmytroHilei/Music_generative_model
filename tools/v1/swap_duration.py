# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Pilot B arm g_v1len: a v1 store whose duration column (tokens.u16 column 2) comes from the paired v0 store, i.e.
the note length rounded to the 20 ms grid instead of v1's rounded end - rounded onset (musicar-tok v1.rs, absolute
time). Onsets (delta_time), pitch, velocity and every other v1 column stay v1's. The two stores must hold the same
notes in the same order (tools/v1/pair_stores.py): offsets are checked, and a file whose pitch / velocity order differs
(the same pitch struck twice at one onset, listed the other way round: 11 of 129,134 Galaxy training files) keeps v1's
own durations (refused above 0.1% of the notes). Only tokens.u16 is written; the other files are symlinks to the v1
store's.

    <pairs>/<name>_v1{part}_{split} + <pairs>/<name>_v0{part}_{split} -> <pairs>/<name>_v1len{part}_{split}
for train, validation and the grid / free validation parts of tools/v1/grid_val_split.py (when they exist).
    PYTHONPATH=. .venv/bin/python tools/v1/swap_duration.py --pairs data/datasets/b_pairs --name galaxy
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

CHUNK = 8_000_000  # notes per pass


def swap(v1, v0, dst):
    o1, o0 = np.load(v1 / 'offsets.npy'), np.load(v0 / 'offsets.npy')
    assert np.array_equal(o1, o0), f'{v1} / {v0}: different file boundaries'
    n = int(o1[-1])
    t1 = np.memmap(v1 / 'tokens.u16', dtype=np.uint16, mode='r', shape=(n, 4))
    t0 = np.memmap(v0 / 'tokens.u16', dtype=np.uint16, mode='r', shape=(n, 4))
    keep = np.zeros(n, bool)  # notes of files whose order differs: v1's own duration stays
    for a in range(0, n, CHUNK):
        b = min(n, a + CHUNK)
        diff = np.nonzero((t1[a:b, :2] != t0[a:b, :2]).any(1))[0] + a
        for f in np.unique(np.searchsorted(o1, diff, side='right') - 1):
            keep[o1[f]:o1[f + 1]] = True
    assert keep.mean() < 0.001, f'{v1}: {keep.mean():.2%} of the notes in files ordered differently from {v0}'
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    changed = 0
    with open(dst / 'tokens.u16', 'wb') as out:
        for a in range(0, n, CHUNK):
            b = min(n, a + CHUNK)
            x1, x0 = np.array(t1[a:b]), t0[a:b]
            swap_here = ~keep[a:b]
            changed += int((x1[swap_here, 2] != x0[swap_here, 2]).sum())
            x1[swap_here, 2] = x0[swap_here, 2]
            out.write(x1.tobytes())
    for f in v1.iterdir():
        if f.name not in ('tokens.u16', 'meta.json'):
            (dst / f.name).symlink_to(f.resolve())
    meta = json.loads((v1 / 'meta.json').read_text())
    meta.update(duration='v0: note length rounded (tools/v1/swap_duration.py)', duration_from=str(v0))
    (dst / 'meta.json').write_text(json.dumps(meta, indent=1))
    return n, changed, int(keep.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', required=True)
    ap.add_argument('--name', required=True)
    a = ap.parse_args()
    pairs = Path(a.pairs)
    for part, split in (('', 'train'), ('', 'validation'), ('grid', 'validation'), ('free', 'validation')):
        v1, v0 = pairs / f'{a.name}_v1{part}_{split}', pairs / f'{a.name}_v0{part}_{split}'
        if not (v1.exists() and v0.exists()):
            print(f'skip {v1.name} (missing)')
            continue
        n, changed, kept = swap(v1, v0, pairs / f'{a.name}_v1len{part}_{split}')
        print(f'{a.name}_v1len{part}_{split}: {n:,} notes, duration changed on {changed / n:.1%}, '
              f'{kept:,} notes kept v1 durations (files ordered differently)')


if __name__ == '__main__':
    main()
