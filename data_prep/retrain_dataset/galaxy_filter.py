# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Rule filter for the Galaxy files of the final list, and a random pool of the solo-piano survivors for the genre
classifier (the Galaxy piano that goes into v1 is picked from this pool by genre later).

    PYTHONPATH=. .venv/bin/python data_prep/retrain_dataset/galaxy_filter.py --out-dir <dir> \
        [--galaxy-npz <usb>/v1/dedup/galaxy_minhash_files.npz] [--keep-list <usb>/v1/final_list/keep_galaxy.txt] \
        [--captions 'results/caption_census*/files.jsonl'] [--pool-notes 2.5e9] [--seed 1337]

Inputs: galaxy_minhash.py's per-file npz (md5, notes, seg, 16 note features of musicar.data.features.FIELDS; velocity
in the model's 32 bins) and final_list.py's keep_galaxy.txt (files that passed MinHash, the pitch rule and the
held-out rule). Rules, each a flag (a file can have several):
  const_vel   vel_std < 1 bin (one velocity: MIDI export, not a performance)
  long        > 20 min (concatenated / recording-session files: on a 300-file sample 83% had a gap over 5 s)
  short       < 20 s
  dense       > 25 notes/s
  sparse      < 1 note/s
  flat        pitch_std < 4 semitones
  chords      > 6 notes per onset
Captioned files (every Galaxy md5 of the caption sets' files.jsonl) stay whatever the rules say.
seg 0 = solo piano (the pool's population); seg 1 / 2 = the small mixed part, kept when it passes the rules.

Writes <out-dir>/galaxy_filter.npz (per Galaxy candidate: in_list, captioned, flags bitmask, keep, pool),
keep_galaxy_filtered.txt (md5: every survivor), pool_galaxy_piano.txt (md5: the random pool), captioned_galaxy.txt,
and summary.json (files / notes per rule, alone and in total, survivors, pool).
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from musicar.data.features import FIELDS  # noqa: E402

USB = '/media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1'
RULES = ('const_vel', 'long', 'short', 'dense', 'sparse', 'flat', 'chords')


def rule_flags(feat):
    """(n,) uint8 bitmask, bit i = RULES[i], from the (n, 16) feature matrix."""
    c = {k: feat[:, j].astype(np.float64) for j, k in enumerate(FIELDS)}
    hits = (c['vel_std'] < 1, c['seconds'] > 1200, c['seconds'] < 20, c['nps'] > 25, c['nps'] < 1,
            c['pitch_std'] < 4, c['notes_per_onset'] > 6)
    flags = np.zeros(len(feat), np.uint8)
    for i, h in enumerate(hits):
        flags |= h.astype(np.uint8) << i
    return flags


def draw_pool(cand, notes, target, seed):
    """Random files of cand (bool mask) in random order until their notes reach target; bool mask."""
    idx = np.flatnonzero(cand)
    idx = idx[np.random.default_rng(seed).permutation(len(idx))]
    k = int(np.searchsorted(np.cumsum(notes[idx]), target)) + 1
    pool = np.zeros(len(cand), bool)
    pool[idx[:k]] = True
    return pool


def captioned_md5(pattern):
    out = set()
    for f in sorted(glob.glob(pattern)):
        for line in open(f):
            r = json.loads(line)
            if str(r.get('store', '')).startswith('galaxy') and r.get('md5'):
                out.add(r['md5'].encode())
    return np.array(sorted(out), 'S32')


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--galaxy-npz', default=f'{USB}/dedup/galaxy_minhash_files.npz')
    ap.add_argument('--keep-list', default=f'{USB}/final_list/keep_galaxy.txt')
    ap.add_argument('--captions', default='results/caption_census*/files.jsonl')
    ap.add_argument('--pool-notes', type=float, default=2.5e9)
    ap.add_argument('--seed', type=int, default=1337)
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    g = np.load(args.galaxy_npz)
    md5, notes, seg = g['md5'], g['notes'], g['seg']
    in_list = np.isin(md5, np.array(Path(args.keep_list).read_bytes().split(), 'S32'))
    cap_md5 = captioned_md5(args.captions)
    captioned = np.isin(md5, cap_md5)
    flags = rule_flags(g['feat'])
    bad = flags > 0
    keep = in_list & (~bad | captioned)
    pool = draw_pool(keep & (seg == 0) & ~captioned, notes, args.pool_notes, args.seed)

    def count(m):
        return dict(files=int(m.sum()), notes=int(notes[m].sum()))

    summary = dict(
        inputs=dict(galaxy_npz=args.galaxy_npz, keep_list=args.keep_list, captions=args.captions,
                    pool_notes=args.pool_notes, seed=args.seed),
        in_list=count(in_list),
        captioned=dict(md5_listed=len(cap_md5), found=count(captioned), in_list=count(captioned & in_list),
                       saved_from_rules=count(captioned & in_list & bad)),
        rules={r: dict(any=count(in_list & ((flags >> i) & 1).astype(bool)),
                       only_this=count(in_list & (flags == (1 << i))))
               for i, r in enumerate(RULES)},
        dropped=count(in_list & bad & ~captioned),
        kept=count(keep),
        kept_by_seg={int(s): count(keep & (seg == s)) for s in np.unique(seg)},
        pool=count(pool),
    )
    np.savez(out / 'galaxy_filter.npz', md5=md5, in_list=in_list, captioned=captioned, flags=flags, keep=keep,
             pool=pool, rules=np.array(RULES))
    for name, m in (('keep_galaxy_filtered', keep), ('pool_galaxy_piano', pool), ('captioned_galaxy', captioned)):
        (out / f'{name}.txt').write_bytes(b''.join(x + b'\n' for x in md5[m]))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
