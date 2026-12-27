# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""V3 decoding search: python tests/tools/test_gen_search_v3.py (or pytest tests/)."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval' / 'compare'), str(ROOT / 'tools' / 'sweeps')]

import gen_search_v3 as G  # noqa: E402
import realness as R  # noqa: E402
from musicar.generation import piece  # noqa: E402


def test_control_is_the_shipped_preset():
    """The first level of every factor = what the preset file says, and every level is a valid generate option."""
    preset = piece.settings([G.PRESET])
    for k, v in G.options(G.CONTROL).items():
        assert getattr(preset, k) == v, (k, getattr(preset, k), v)
    for f, levels in G.FACTORS.items():
        for lv in levels:
            piece.settings([G.PRESET], **G.options(dict(G.CONTROL, **{f: lv})))


def test_design_is_balanced():
    rows, worst = G.screen_design(48, tries=200)
    for f, levels in G.FACTORS.items():
        counts = [sum(r[f] == lv for r in rows) for lv in levels]
        assert max(counts) - min(counts) <= 1, (f, counts)
    assert worst < 0.5


def test_model_finds_a_planted_optimum():
    """An additive truth + noise: the refitted model proposes settings with the planted best levels."""
    rng, target = np.random.default_rng(0), dict(G.CONTROL, dry='3 from 16', top_p='0.96', temperature='1.0')
    rows, _ = G.screen_design(48, tries=200)

    def measured(lv):
        r = 0.6 - 0.08 * sum(lv[f] == target[f] for f in ('dry', 'top_p', 'temperature')) + rng.normal(0, 0.02)
        return dict({t: 0.8 for t in G.GATES}, R=r)
    runs = [(lv, measured(lv)) for lv in [G.CONTROL] * 3 + rows]
    coef, r2 = G.fit_runs(runs)
    assert r2['R'] > 0.5
    best = G.propose(coef, {G.key_of(lv) for lv, _ in runs}, 4, pool=20000)
    assert all(best[0][f] == target[f] for f in ('dry', 'top_p', 'temperature')) and len(best) == 4


def test_gates():
    c = dict(key=0.8, named=0.95, exact=0.7, tempo=0.6, match=0.8, length=0.6, runaway=0.01, loops=0.0, R=0.3)
    assert G.shortfall(c, c) == 0 and G.shortfall(dict(c, key=0.76, loops=0.02), c) == 0
    assert abs(G.shortfall(dict(c, key=0.70), c) - 0.05) < 1e-9 and G.shortfall(dict(c, loops=0.20), c) > 0.09
    assert G.objective(dict(c, R=0.25, key=0.70), c) > G.objective(c, c)


def test_realness_distance():
    rng = np.random.default_rng(0)
    real = rng.normal(0, 1, (400, len(R.FEATURES)))
    sd = real.std(0)
    near, shifted = R.distances(rng.normal(0, 1, real.shape), real, sd), R.distances(real + 1.0, real, sd)
    assert near[2] < 0.15 and abs(shifted[2] - 1.0) < 0.05
    assert abs(R.w1(np.array([0.0, 1.0]), np.array([1.0, 2.0])) - 1.0) < 1e-9


def test_realness_sees_loops():
    """A looped passage scores as copies, notes that never repeat do not; `last` reads the end of the
    piece (5 passes of the loop: the first is no copy, so 0.8)."""
    rng = np.random.default_rng(1)
    tok = np.stack([rng.integers(40, 80, 400), np.full(400, 20), np.full(400, 10), np.full(400, 10)], 1)
    loop, prog = np.concatenate([tok[:200], np.tile(tok[200:220], (10, 1))]), np.zeros(400, np.int64)
    at = R.FEATURES.index('copies16')
    assert R.piece_features(tok, prog)[at] < 0.05 < 0.3 < R.piece_features(loop, prog, 80)[at]
    assert R.piece_features(loop, prog, 20, last=True)[at] >= 0.79 > 0.5 > R.piece_features(loop, prog, 20)[at]


if __name__ == '__main__':
    for name, f in list(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
