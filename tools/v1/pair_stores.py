# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Paired stores for the token-format comparison (plan B2 / B4): the same MIDI files tokenized in format v0
(musicar-L's: gaps rounded to the 20 ms grid one by one, so the error sums up along a piece; tempo only from track 0)
and in format v1 (absolute onsets rounded, every column of the locked vocabulary, dry durations + duration_pedal),
same files in the same order, split train / validation by md5. Kept: the files that pass v1_stream's rules on the v0
tokens (>= 64 notes, not drum-only, no runaway) and tokenize in both formats.

    <out>/<name>_v0_{train,validation}/   tokens.u16 programs.u8 offsets.npy meta.json files.csv
    <out>/<name>_v1_{train,validation}/   + beat bar tempo meter pedal duration_pedal (.u16), files.csv with grid_share
Sources:
    --galaxy <v1 store with sources.zlib> --files N      a random sample of its stored files (MIDI kept in the store)
    --parquet <files>                                    GigaMIDI parquet shards (a bytes column with the MIDI)
    --dir <folder>                                       MIDI files (e.g. tools/v1/gigamidi_sample.py's), random order
until --notes v1 training notes. Train with train.py --csv_path=store:<out>/<name>_v1 --grid=... (v1) or
store:<out>/<name>_v0 (v0).
    PYTHONPATH=. .venv/bin/python tools/v1/pair_stores.py --galaxy <usb>/v1/galaxy_new --files 140000 \
        --notes 175e6 --out data/datasets/b_pairs --name galaxy
"""
import argparse
import csv
import hashlib
import io
import json
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import musicar_tok  # noqa: E402

from data_prep.retrain_dataset.v1_stream import COLUMNS, v0_rules, vocab_with_duration_pedal  # noqa: E402


class StoreWriter:
    """An appendable token store: v0 (tokens, programs) or v1 (+ COLUMNS, grid_share in files.csv)."""

    def __init__(self, path, fmt, meta):
        self.path, self.fmt, self.meta = Path(path), fmt, meta
        self.path.mkdir(parents=True, exist_ok=True)
        names = ['tokens.u16', 'programs.u8'] + ([f'{c}.u16' for c in COLUMNS] if fmt == 'v1' else [])
        self.files = {n: open(self.path / n, 'wb') for n in names}
        self.offsets, self.rows = [0], []

    def add(self, name, md5, tokens, programs, cols=None, grid=None, share=None):
        self.files['tokens.u16'].write(np.ascontiguousarray(tokens, np.uint16).tobytes())
        self.files['programs.u8'].write(np.ascontiguousarray(programs, np.uint8).tobytes())
        if self.fmt == 'v1':
            for c in COLUMNS:
                self.files[f'{c}.u16'].write(np.ascontiguousarray(cols[c], np.uint16).tobytes())
        self.offsets.append(self.offsets[-1] + len(tokens))
        self.rows.append((name, md5, len(tokens)) + ((int(grid), f'{share:.3f}') if self.fmt == 'v1' else ()))

    def close(self):
        for f in self.files.values():
            f.close()
        np.save(self.path / 'offsets.npy', np.array(self.offsets, np.int64))
        with open(self.path / 'files.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['source', 'md5', 'notes'] + (['grid', 'grid_share'] if self.fmt == 'v1' else []))
            w.writerows(self.rows)
        meta = dict(n_files=len(self.rows), n_notes=self.offsets[-1], programs=True, **self.meta)
        (self.path / 'meta.json').write_text(json.dumps(meta, indent=1))
        return meta['n_files'], meta['n_notes']


def galaxy_sources(store, n, seed):
    """(name, MIDI bytes) of n random stored files of a v1 store that kept its MIDI (sources.zlib)."""
    store = Path(store)
    with open(store / 'files.csv') as f:
        md5s = [r['md5'] for r in csv.DictReader(f)]
    want = set(random.Random(seed).sample(md5s, min(n, len(md5s))))
    where = []
    with open(store / 'manifest.csv') as f:
        for r in csv.DictReader(f):
            if r['md5'] in want and r['status'] == 'stored' and r['midi_size']:
                where.append((int(r['midi_offset']), int(r['midi_size']), r['name']))
    random.Random(seed + 1).shuffle(where)  # random order: stopping at --notes leaves a fair sample
    print(f'galaxy: {len(where):,} files sampled with their MIDI', flush=True)
    with open(store / 'sources.zlib', 'rb') as src:
        for off, size, name in where:
            src.seek(off)
            yield name, zlib.decompress(src.read(size))


def dir_sources(folder, seed):
    paths = sorted(p for p in Path(folder).rglob('*') if p.suffix.lower() in ('.mid', '.midi'))
    random.Random(seed).shuffle(paths)
    print(f'{folder}: {len(paths):,} MIDI files', flush=True)
    for p in paths:
        yield p.name, p.read_bytes()


def parquet_sources(paths):
    import pyarrow.parquet as pq
    for p in paths:
        f = pq.ParquetFile(p)
        cols = f.schema_arrow.names
        data_col = next(c for c in ('music', 'midi', 'bytes', 'content') if c in cols)
        name_col = next((c for c in ('md5', 'file_name', 'filename', 'path', 'name') if c in cols), None)
        print(f'{p}: {f.metadata.num_rows:,} rows, MIDI in column {data_col!r}', flush=True)
        for batch in f.iter_batches(batch_size=256, columns=[data_col] + ([name_col] if name_col else [])):
            d = batch.to_pydict()
            for i, data in enumerate(d[data_col]):
                yield (d[name_col][i] if name_col else f'{Path(p).name}:{i}'), data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--galaxy', help='v1 store dir with sources.zlib (galaxy_new)')
    ap.add_argument('--files', type=int, default=140000, help='--galaxy: files sampled')
    ap.add_argument('--parquet', nargs='*', default=[])
    ap.add_argument('--dir', help='a folder of MIDI files')
    ap.add_argument('--notes', type=float, default=175e6, help='stop at this many v1 training notes')
    ap.add_argument('--val-permille', type=int, default=30)
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    tok_dry = musicar_tok.Tokenizer(pedal='none', grid='midi')
    tok_ext = musicar_tok.Tokenizer(pedal='extend', attributes=[])
    src = galaxy_sources(a.galaxy, a.files, a.seed) if a.galaxy else dir_sources(a.dir, a.seed) if a.dir \
        else parquet_sources(a.parquet)
    base = dict(source=a.galaxy or a.dir or ','.join(a.parquet), seed=a.seed, val_permille=a.val_permille,
                built=time.strftime('%Y-%m-%d %H:%M'))
    v0_meta = dict(base, token_format='v0', tokenizer='musicar_tok.tokenize_v0 (pretty_midi-exact, gaps rounded)')
    v1_meta = dict(base, token_format='v1', tokenizer='musicar_tok', columns=COLUMNS,
                   vocab=vocab_with_duration_pedal(tok_dry.vocab.spec), tokenizer_config=tok_dry.config)
    out = Path(a.out)
    W = {(f, s): StoreWriter(out / f'{a.name}_{f}_{s}', f, v0_meta if f == 'v0' else v1_meta)
         for f in ('v0', 'v1') for s in ('train', 'validation')}
    n = dict(read=0, kept=0, train_notes=0)
    skipped = {}
    batch, t0 = [], time.time()

    def flush(batch):
        datas = [d for _, d in batch]
        v0 = musicar_tok.tokenize_v0_many(datas, multi=True, fallback=lambda d: None)
        dry, ext = tok_dry.many(datas), tok_ext.many(datas)
        for (name, data), z, d, e in zip(batch, v0, dry, ext):
            why = 'v0 failed' if z is None else v0_rules(*z) or ('v1 failed' if d is None or e is None or
                                                                 len(e['tokens']) != len(d['tokens']) else None)
            if why:
                skipped[why] = skipped.get(why, 0) + 1
                continue
            md5 = hashlib.md5(data).hexdigest()
            split = 'validation' if int(md5[:8], 16) % 1000 < a.val_permille else 'train'
            W['v0', split].add(name, md5, z[0], z[1])
            cols = {c: d[c] for c in COLUMNS[:-1]} | {'duration_pedal': e['tokens'][:, 2]}
            W['v1', split].add(name, md5, d['tokens'], d['programs'], cols, d['grid'], d['grid_share'])
            n['kept'] += 1
            if split == 'train':
                n['train_notes'] += len(d['tokens'])

    for item in src:
        batch.append(item)
        n['read'] += 1
        if len(batch) == a.batch:
            flush(batch)
            batch = []
            if n['read'] % (a.batch * 20) == 0:
                print(f"{time.strftime('%H:%M')} {n['read']:,} read, {n['kept']:,} kept, "
                      f"{n['train_notes'] / 1e6:.1f}M v1 training notes ({n['read'] / (time.time() - t0):.0f} files/s)",
                      flush=True)
            if n['train_notes'] >= a.notes:
                break
    if batch and n['train_notes'] < a.notes:
        flush(batch)
    for key, w in W.items():
        files, notes = w.close()
        print(f'{w.path}: {files:,} files, {notes:,} notes')
    print(f"read {n['read']:,}, kept {n['kept']:,}; skipped {skipped}")


if __name__ == '__main__':
    main()
