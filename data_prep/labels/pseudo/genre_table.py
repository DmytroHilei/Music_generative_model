"""
Genre table of a final list: one 18-class probability row per training or held-out file, for the store build.

    PYTHONPATH=. .venv/bin/python data_prep/labels/pseudo/genre_table.py --list-dir <usb>/v1/final_list_<date>

Reads <list-dir>/files.npz and the genre_apply.py parts (pos = row of the same combined order). A file is 'unknown'
(all-zero row, known False) when it has no label or fewer than --min-notes notes (short files: the classifier leans
to classical there). Writes <list-dir>/genre_table.npz: md5 (S32), source, split, prob (float16, n x 18), known,
classes, min_notes; rows = files in the training lists or the held-out lists, in combined order.
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]


def table(rows, notes, pos, prob, min_notes):
    """Probability rows for `rows` (combined-order indices); unknown = no label or too short."""
    P = np.zeros((len(rows), prob.shape[1]), np.float16)
    at = np.full(len(notes), -1, np.int64)
    at[rows] = np.arange(len(rows))
    hit = at[pos] >= 0
    P[at[pos[hit]]] = prob[hit]
    known = (P.astype(np.float32).sum(1) > 0) & (notes[rows] >= min_notes)
    P[~known] = 0
    return P, known


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--list-dir', required=True)
    ap.add_argument('--genre-dir', default=str(REPO / 'data/datasets/v1/genre'))
    ap.add_argument('--min-notes', type=int, default=64)
    args = ap.parse_args()
    d = Path(args.list_dir)
    f = np.load(d / 'files.npz')
    held = set()
    for p in d.glob('heldout_*.txt'):
        held.update(p.read_bytes().split())
    rows = np.flatnonzero(f['in_lists'] | np.isin(f['md5'], np.array(sorted(held), 'S32')))
    pos, prob = [], []
    for p in sorted(glob.glob(f'{args.genre_dir}/genre_*.npz')):
        z = np.load(p)
        pos.append(z['pos'])
        prob.append(z['prob'])
        classes = z['classes']
    P, known = table(rows, f['notes'], np.concatenate(pos), np.concatenate(prob), args.min_notes)
    np.savez(d / 'genre_table.npz', md5=f['md5'][rows], source=f['source'][rows], split=f['split'][rows], prob=P,
             known=known, classes=classes, min_notes=args.min_notes)
    names = [str(s) for s in f['source_names']]
    rep = {}
    for s in range(len(names)):
        for sp, tag in ((0, 'train'), (1, 'validation'), (2, 'test')):
            m = (f['source'][rows] == s) & (f['split'][rows] == sp)
            if m.any():
                rep[f'{names[s]}_{tag}'] = dict(files=int(m.sum()), known=int(known[m].sum()))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
