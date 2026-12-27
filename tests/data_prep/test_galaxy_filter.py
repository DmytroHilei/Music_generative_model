# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
import numpy as np

from data_prep.retrain_dataset.galaxy_filter import RULES, draw_pool, rule_flags
from musicar.data.features import FIELDS


def _feat(**kw):
    base = dict(seconds=120, nps=6, pitch_std=11, vel_std=3, notes_per_onset=1.4)
    base.update(kw)
    row = np.zeros(len(FIELDS), np.float32)
    for k, v in base.items():
        row[FIELDS.index(k)] = v
    return row


def test_rule_flags_one_bit_per_rule():
    rows = [_feat(), _feat(vel_std=0), _feat(seconds=1500), _feat(seconds=10), _feat(nps=30), _feat(nps=0.5),
            _feat(pitch_std=2), _feat(notes_per_onset=8), _feat(vel_std=0, seconds=1500)]
    f = rule_flags(np.stack(rows))
    assert f[0] == 0
    for i in range(len(RULES)):
        assert f[i + 1] == 1 << i
    assert f[-1] == 0b11


def test_draw_pool_reaches_target_and_respects_mask():
    notes = np.full(1000, 10)
    cand = np.arange(1000) % 2 == 0
    pool = draw_pool(cand, notes, 2000, seed=1)
    assert not (pool & ~cand).any()
    assert notes[pool].sum() >= 2000 and notes[pool].sum() <= 2010
    assert (pool == draw_pool(cand, notes, 2000, seed=1)).all()
