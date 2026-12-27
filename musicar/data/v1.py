# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Token format v1 (musicar_tok; vocabulary locked 2026-12-16 as rust/vocab_v1.json in ../musicar-train): the per-note
columns a v1 store keeps next to tokens.u16 (one <column>.u16 file each) and their ids as model inputs (plan B1,
versions.md 0.5.7). tokens.u16 keeps the v0 layout (pitch, velocity, duration, delta_time), with absolute onsets
rounded instead of gaps and dry durations (no pedal); duration_pedal.u16 holds the durations held to the sustain
pedal's release (pedal mode 'extend').

Grid columns (model inputs, MusicConfig.grid; not predicted):
    beat   onset position in its bar, 1/24 quarter note (0 = downbeat), 192 values
    bar    bar index from the file start, capped at 255
    tempo  32 log-spaced quarter-note BPM bins, 30-300
    meter  14 time signatures + other
    pedal  1 = sustain pedal down at the onset
Each column's ids: its values, then its specials. beat / bar / tempo / meter: special 0 = 'unknown' (id = n values),
then 16 reserved. pedal has only the 16 reserved: model-side 'unknown' = its reserved_0 (id 2), for v0 stores.
The timing columns (beat, bar, tempo, meter) come from the file's own tempo map and time signatures (grid = 'midi'):
the loader sets them to unknown where files.csv grid_share (share of the notes on that grid) < grid_threshold.
"""
import csv
import json
from pathlib import Path

import numpy as np

GRID_COLUMNS = ('beat', 'bar', 'tempo', 'meter', 'pedal')
TIMING = ('beat', 'bar', 'tempo', 'meter')
VALUES = dict(beat=192, bar=256, tempo=32, meter=15, pedal=2)
SPECIALS = dict(beat=17, bar=17, tempo=17, meter=17, pedal=16)
UNKNOWN = dict(VALUES)  # id of 'unknown' (pedal: reserved_0)
GRID_THRESHOLD = 0.8    # the old auto rule; set from the hand labels of tools/v1/grid_label_kit.py (plan B6)


def table_size(column):
    """Rows of a column's input embedding: values + specials (the locked vocabulary)."""
    return VALUES[column] + SPECIALS[column]


def parse_grid(spec):
    """'beat,bar,tempo' or a tuple -> the column tuple (order = the model input order)."""
    cols = tuple(c for c in (spec.split(',') if isinstance(spec, str) else spec) if c)
    bad = [c for c in cols if c not in GRID_COLUMNS]
    assert not bad, f'unknown grid columns {bad}: {GRID_COLUMNS}'
    assert len(set(cols)) == len(cols), f'repeated grid columns: {cols}'
    return cols


def store_format(store_dir):
    """'v1' for a musicar_tok v1 store (meta.json token_format), else 'v0'."""
    meta = Path(store_dir) / 'meta.json'
    return json.loads(meta.read_text()).get('token_format', 'v0') if meta.exists() else 'v0'


def check_store(store_dir, columns):
    """A v1 store has every requested column file and the locked vocabulary's sizes and 'unknown' specials."""
    meta = json.loads((Path(store_dir) / 'meta.json').read_text())
    attrs = {a['name']: a for a in meta['vocab']['attributes']}
    for c in columns:
        assert (Path(store_dir) / f'{c}.u16').exists(), f'{store_dir}: no {c}.u16'
        if c not in GRID_COLUMNS:  # duration_pedal: same ids as duration
            continue
        a = attrs[c]
        assert a['size'] == VALUES[c] and len(a['specials']) == SPECIALS[c], \
            f'{store_dir}: {c} has {a["size"]} values + {len(a["specials"])} specials, not the locked vocabulary'
        if c in TIMING:
            assert a['specials'][0] == 'unknown', f'{store_dir}: {c} special 0 is {a["specials"][0]}'


def grid_shares(store_dir, n_files):
    """files.csv grid_share per file of a v1 store (store order), or None without files.csv."""
    path = Path(store_dir) / 'files.csv'
    if not path.exists():
        return None
    with open(path) as f:
        shares = np.array([float(r['grid_share']) for r in csv.DictReader(f)], np.float32)
    assert len(shares) == n_files, f'{path}: {len(shares)} rows for {n_files} files'
    return shares
