# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""The genre block of a held-out store's tables from the genre classifier itself: the final list's genre_table.npz only labels
training files (held-out GigaMIDI files are listed as unknown), so a validation store would have no genre to test with. Every
file is read as genre_apply.py reads the training files (Rust v0 tokens of the MIDI, the first --notes notes, softmax over
logits / temperature), and its probabilities replace the zeros of <labels>/<store>.tables.npz 'genre' (same class order).

    PYTHONPATH=. .venv/bin/python tools/table_sweep/genre_heldout.py --store <dir>/sweepgiga_validation --labels <labels> \
        --midi <folder of <md5>.mid>
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'data_prep' / 'labels' / 'pseudo')]


def main(argv=None):
    import musicar_tok
    from genre_apply import HOME, Classifier
    p = argparse.ArgumentParser()
    p.add_argument('--store', required=True)
    p.add_argument('--labels', required=True)
    p.add_argument('--midi', required=True)
    p.add_argument('--checkpoint', default=f'{HOME}/results/genre/tune/tune8_14.pt')
    p.add_argument('--notes', type=int, default=1024)
    p.add_argument('--batch', type=int, default=32)
    a = p.parse_args(argv)
    store = Path(a.store)
    md5 = [r['md5'] for r in csv.DictReader(open(store / 'files.csv'))]
    tab_path = Path(a.labels) / f'{store.name}.tables.npz'
    tab = dict(np.load(tab_path))
    info_path = Path(a.labels) / f'{store.name}.tables.json'
    info = json.loads(info_path.read_text())
    clf = Classifier(a.checkpoint, a.batch)
    assert list(clf.classes) == info['genre'], (clf.classes, info['genre'])
    datas = [(Path(a.midi) / f'{m}.mid').read_bytes() for m in md5]
    res = musicar_tok.tokenize_v0_many(datas, multi=True, fallback=lambda d: None)
    ok = [i for i, r in enumerate(res) if r is not None and len(r[0])]
    prob = clf([res[i][0][:a.notes] for i in ok], [res[i][1][:a.notes] for i in ok])
    genre = np.zeros((len(md5), len(clf.classes)), np.float32)
    genre[ok] = prob
    tab['genre'] = genre.astype(np.float16)
    np.savez(tab_path, **tab)
    info['genre_known'] = float((genre.sum(1) > 0).mean())
    info['genre_from'] = f'{Path(a.checkpoint).name} on the files themselves (held-out: not in genre_table.npz)'
    info_path.write_text(json.dumps(info, indent=1))
    top = np.bincount(genre[ok].argmax(1), minlength=len(clf.classes)) / max(len(ok), 1)
    print(f'{store.name}: genre for {len(ok):,} of {len(md5):,} files; top-1 shares',
          {c: round(float(t), 3) for c, t in zip(clf.classes, top) if t > 0.005})


if __name__ == '__main__':
    main()
