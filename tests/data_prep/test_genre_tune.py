# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Class folding, splits, windows and the score report of data_prep/labels/pseudo/genre_tune.py."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'data_prep' / 'labels' / 'pseudo'))
import genre_tune as gt  # noqa: E402
from musicar.text import vocab as V  # noqa: E402


def test_fold():
    assert set(gt.CLASS_OF) - {'game', 'atonal'} <= set(V.GENRE)
    y = gt.fold(['baroque', 'classical'])
    assert y[gt.CLASSES.index('classical')] == 1
    y = gt.fold(['rock', 'grunge', 'pop'])
    assert y[gt.CLASSES.index('rock')] == y[gt.CLASSES.index('pop')] == 0.5
    assert gt.fold(['80s']) is None


def test_split_shares():
    s = np.array([gt.split_of(f'artist {i}') for i in range(20000)])
    assert abs((s == 2).mean() - 0.12) < 0.01 and abs((s == 1).mean() - 0.06) < 0.01
    assert gt.split_of('queen') == gt.split_of('queen')


def make(tmp_path, n=300):
    rng = np.random.default_rng(0)
    lens = rng.integers(64, 400, n)
    tok = rng.integers(20, 100, (lens.sum(), 4)).astype(np.uint16)
    prog = rng.choice([0, 30, 128], lens.sum()).astype(np.uint8)
    y = np.eye(len(gt.CLASSES), dtype=np.float32)[rng.integers(0, 4, n)]
    np.savez(tmp_path / 'd.npz', tokens=tok, programs=prog, offsets=np.concatenate([[0], np.cumsum(lens)]), y=y,
             split=(np.arange(n) % 3).astype(np.uint8), src=(np.arange(n) % 2).astype(np.uint8),
             classes=np.array(gt.CLASSES))
    return gt.Data(tmp_path / 'd.npz')


def test_batch_transposes_only_pitched(tmp_path):
    D = make(tmp_path)
    tok, prog, lens, _ = D.batch([3, 5], 1024)
    a, b = D.off[3], D.off[4]
    assert (tok[0, :lens[0]] == D.tok[a:b]).all() and lens[0] == b - a
    t2, p2, l2, _ = D.batch([3], 1024, np.random.default_rng(1))
    d = t2[0, :, 0] - D.tok[a:b, 0].astype(int)
    assert (d[p2[0] == 128] == 0).all() and len(set(d[p2[0] != 128])) == 1
    assert D.batch([3], 50, np.random.default_rng(1))[0].shape[1] == 50


def test_report(tmp_path):
    D = make(tmp_path)
    good = lambda s: np.log(D.y[D.split == s] * 0.9 + 0.01)  # noqa: E731
    gt.report(D, good(1), good(2), tmp_path / 'r', dict(kind='x'))
    r = json.loads((tmp_path / 'r.json').read_text())
    assert r['all']['acc'] == 1 and r['gigamidi']['n'] + r['aria']['n'] == r['all']['n']
    assert np.load(tmp_path / 'r.test.npz')['files'].tolist() == np.flatnonzero(D.split == 2).tolist()
