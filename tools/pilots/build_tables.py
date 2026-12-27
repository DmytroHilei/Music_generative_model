# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Per-file attribute tables of a store for pilots A4 / A6 (train.py --tables): <labels>/<store>.tables.npz.

  genre  (n_files, n_classes): one-hot of the Aria metadata genre; for other stores (multi-instrument GigaMIDI) the
         classes named by the file's GigaMIDI styles / MidiCaps genres / XMIDI genre (table_head.parse_genres),
         spread evenly over the classes named; a zero row = no label (the 'unknown' input).
  key    (n_files, 24): softmax(r / tau) over the 24 Krumhansl correlations r of the file's duration-weighted pitch
         classes (musicar.data.features.key_estimate's profile and index order: tonic pitch class, + 12 for minor);
         a zero row = no pitched notes.
  tempo  (n_files, 24), with --tempo: the tempo of the notes (the feature table's autocorrelation estimate, the one the MidiCaps
         eval uses) as table_head.tempo_table; a zero row = no clear beat (confidence under --tempo-conf) or no feature table.
         Not the tempo MidiCaps states: it agrees with the notes for 53% of 133k files and is the MIDI default 120 for 13%.

    .venv-cuda/bin/python tools/pilots/build_tables.py --store data/cache/aria_train
    .venv-cuda/bin/python tools/pilots/build_tables.py --store data/cache/ariafrac_validation \
        --classes-from data/labels/aria_train.tables.json
    .venv-cuda/bin/python tools/pilots/build_tables.py --store data/cache/gigamidi_replay_train \
        --classes-from data/labels/aria_train.tables.json

The class list comes from the first call (genres with at least --min-files files) and is reused for the held-out store.
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from musicar.data.features import PROFILES  # noqa: E402
from musicar.data.paths import label_file  # noqa: E402

TIME_RESOLUTION = 0.02


def key_probabilities(store, tau, chunk=20_000):
    """(n_files, 24) float32 key probabilities and (n_files,) argmax (-1 = no notes) from the store's tokens."""
    off = np.load(store / 'offsets.npy')
    n = len(off) - 1
    cols = int(round(os.path.getsize(store / 'tokens.u16') / 2 / off[-1]))
    tok = np.memmap(store / 'tokens.u16', dtype=np.uint16, mode='r').reshape(-1, cols)
    # multi-instrument stores: drum notes (program 128) carry drum sounds in the pitch column, not pitches
    prog = np.memmap(store / 'programs.u8', dtype=np.uint8, mode='r') if (store / 'programs.u8').exists() else None
    pc = (PROFILES - PROFILES.mean(1, keepdims=True)) / PROFILES.std(1, keepdims=True)
    probs, best = np.zeros((n, 24), np.float32), np.full(n, -1, np.int64)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        rows = np.asarray(tok[off[a]:off[b], :3])
        fid = np.repeat(np.arange(b - a), np.diff(off[a:b + 1]))
        w = rows[:, 2] * TIME_RESOLUTION + 1e-3
        if prog is not None:
            w = np.where(np.asarray(prog[off[a]:off[b]]) == 128, 0.0, w)
        h = np.bincount(fid * 12 + rows[:, 0] % 12, weights=w, minlength=(b - a) * 12).reshape(-1, 12)
        std = h.std(1, keepdims=True)
        ok = std[:, 0] > 0
        r = ((h - h.mean(1, keepdims=True)) / np.where(std > 0, std, 1)) @ pc.T / 12
        e = np.exp((r - r.max(1, keepdims=True)) / tau)
        probs[a:b] = np.where(ok[:, None], e / e.sum(1, keepdims=True), 0)
        best[a:b] = np.where(ok, r.argmax(1), -1)
    return probs, best


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--store', required=True)
    p.add_argument('--labels', default='data/labels')
    p.add_argument('--out', default=None, help='folder of the .tables.npz (default: --labels)')
    p.add_argument('--tempo', action='store_true', help='add the tempo table')
    p.add_argument('--tempo-conf', type=float, default=0.36, help='least confidence (0.36 = the lowest quarter of GigaMIDI unknown)')
    p.add_argument('--classes-from', default=None, help="a <store>.tables.json whose genre class list (and key tau) "
                   "to reuse, or 'aria' = table_head.ARIA_GENRES with tau 0.09 (the head's layout)")
    p.add_argument('--min-files', type=int, default=500)
    p.add_argument('--genre-npz', default=None, help="the final list's genre_table.npz: the genre table = the classifier's "
                   "18 probabilities of the file (by md5, store files.csv), zeros where it is not known; replaces the label genres")
    p.add_argument('--named', action='store_true', help="add 'named' (n, 129): the file's own instruments (features.npz "
                   "programs: GM 0-127 + drums 128 with >= 2%% of the notes), for pretraining without captions")
    p.add_argument('--tau', type=float, default=0.05)
    a = p.parse_args()
    store, lab = Path(a.store), Path(a.labels)
    out = Path(a.out) if a.out else lab
    out.mkdir(parents=True, exist_ok=True)
    name = store.name
    n = len(np.load(store / 'offsets.npy')) - 1

    genre_of, named = {}, {}  # Aria metadata genre; genre text of the other label sources
    rows = label_file(name, '.jsonl', lab)
    if not rows.exists():  # e.g. gigamidi_clean_validation: no label table -> genre unknown for every file
        print(f'no {rows}: genre unknown for all {n} files, key from the notes')
    for line in rows.read_text().splitlines() if rows.exists() else []:
        row = json.loads(line)
        g = (row.get('aria') or {}).get('genre')
        if g:
            genre_of[int(row['file'])] = g
        # gigamidi / midicaps rows are dicts; xmidi is a list of [emotion, genre] pairs (its emotion words name no
        # genre class)
        text = ' ; '.join(str(v.get(field) or '') if isinstance(v, dict) else str(v or '')
                          for v, field in ((row.get('gigamidi'), 'styles'), (row.get('midicaps'), 'genre'),
                                           (row.get('xmidi'), None)))
        if text.strip(' ;'):
            named[int(row['file'])] = text
    if a.genre_npz:  # the classifier's probabilities, by md5
        import csv
        g = np.load(a.genre_npz)
        classes = [str(c) for c in g['classes']]
        md5 = np.array([r['md5'] for r in csv.DictReader(open(store / 'files.csv'))], dtype='S32')
        assert len(md5) == n, f'{store}/files.csv: {len(md5)} rows for {n} files'
        order = np.argsort(g['md5'])
        pos = np.clip(np.searchsorted(g['md5'], md5, sorter=order), 0, len(order) - 1)
        at = order[pos]
        found = g['md5'][at] == md5
        known = found & g['known'][at]
        genre = np.where(known[:, None], g['prob'][at].astype(np.float32), 0).astype(np.float32)
        genre_of, named = {}, {}
        print(f'genre from {a.genre_npz}: {int(found.sum()):,} of {n:,} files found, {int(known.sum()):,} known')
        if a.classes_from:
            a.tau = json.loads(Path(a.classes_from).read_text()).get('key_tau', a.tau) if a.classes_from != 'aria' else 0.09
    elif a.classes_from == 'aria':  # the 10 Aria classes of the piano pilots and the caption -> table head, tau 0.09
        from musicar.text.table_head import ARIA_GENRES
        classes, a.tau = list(ARIA_GENRES), 0.09
    elif a.classes_from:
        prev = json.loads(Path(a.classes_from).read_text())
        classes = prev['genre']
        a.tau = prev.get('key_tau', a.tau)  # the same key-vector shape as the tables the classes come from
    else:
        counts = Counter(genre_of.values())
        classes = sorted(g for g, c in counts.items() if c >= a.min_files)
    if not a.genre_npz:
        genre = np.zeros((n, len(classes)), np.float32)
    for i, g in genre_of.items():
        if g in classes:
            genre[i, classes.index(g)] = 1.0
    if named:
        from musicar.text.table_head import parse_genres
        for i, text in named.items():
            gs = parse_genres(text, classes)
            if gs and not genre[i].any():
                genre[i, [classes.index(g) for g in gs]] = 1.0 / len(gs)

    key, best = key_probabilities(store, a.tau)
    feats, extra = label_file(name, '.features.npz', lab), {}
    if a.tempo:
        from musicar.text.table_head import TEMPO_BINS, tempo_table
        extra['tempo'] = np.zeros((n, TEMPO_BINS), np.float16)
        if feats.exists():
            f = np.load(feats)
            extra['tempo'] = tempo_table(np.where(f['tempo_conf'] >= a.tempo_conf, f['tempo'], 0)).astype(np.float16)
    if a.named:
        from musicar.text.table_head import NAMED
        assert feats.exists(), f'--named needs {feats} (song_features.py)'
        bits = np.unpackbits(np.load(feats)['programs'], axis=1, bitorder='little')[:, :NAMED]
        assert len(bits) == n, f'{feats}: {len(bits)} rows for {n} files'
        extra['named'] = bits.astype(np.float16)
    np.savez(out / f'{name}.tables.npz', genre=genre.astype(np.float16), key=key.astype(np.float16), **extra)
    info = {'genre': classes, 'key_tau': a.tau, 'n_files': n,
            'genre_known': float((genre.sum(1) > 0).mean()), 'key_known': float((best >= 0).mean()),
            'key_max_prob_mean': float(key.max(1)[best >= 0].mean())}
    if a.named:
        info['named_mean_instruments'] = float(extra['named'].astype(np.float32).sum(1).mean())
    if a.tempo:
        info['tempo_known'] = float((extra['tempo'].sum(1) > 0).mean())
    if feats.exists():  # the same estimate as the feature table's key, up to the duration unit
        k = np.load(feats)['key']
        info['key_argmax_equals_features'] = float((k == best)[k >= 0].mean())
    (out / f'{name}.tables.json').write_text(json.dumps(info, indent=1))
    print(name, json.dumps({k: v for k, v in info.items() if k != 'genre'}), 'genres:', ' '.join(classes))
    print('genre shares:', {c: round(float(genre[:, i].mean()), 3) for i, c in enumerate(classes)})


if __name__ == '__main__':
    main()
