# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""caption_split.py: which captioned files become evaluation files."""
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'data_prep' / 'retrain_dataset')]
import caption_split as S  # noqa: E402


def test_alone_counts_links_both_ways():
    est, ref = np.array([0, .6, .3, 0, 0], 'f4'), np.array([-1, 0, 1, -1, -1])     # 1 is a copy of 0; 2 only resembles 1
    pest, pref = np.array([0, 0, 0, 0, .9], 'f4'), np.array([-1, -1, -1, -1, 3])   # 4 = 3 at another tempo
    rows = np.arange(5)
    assert S.alone(rows, [(est, ref), (pest, pref)], .5).tolist() == [False, False, True, False, False]
    assert S.alone(np.array([4, 2]), [(est, ref)], .5).tolist() == [True, True]


def test_draw_balances_and_keeps_the_share():
    songs = {f's{i:03d}': {'sitar'} for i in range(20)} | {f'f{i:03d}': {'flute'} for i in range(300)}
    songs |= {f'b{i:03d}': {'sitar', 'flute'} for i in range(20)}
    captioned = Counter(sitar=100, flute=3000)
    got = S.draw(songs, captioned, 40, .1, random.Random(0))
    c = Counter(x for k in got for x in songs[k])
    assert len(got) == len(set(got)) == 40 and c['sitar'] == 10                     # 10% of 100, the rest are flutes
    assert got == S.draw(songs, captioned, 40, .1, random.Random(0))


def test_prompt_takes_turns():
    row = {g: {v: f'{g}-{v}' for v in S.LEVELS} for g in ('en', 'uk')}
    facts = dict(key='D minor', seconds=60, instruments=[dict(name='sitar', share='60%'), dict(name='flute', share='2%')])
    P = [S.prompt(i, 'r', 'm', row, facts, ('caption_census8', '1')) for i in range(6)]
    assert [p['caption'] for p in P] == ['en-short', 'uk-short', 'en-medium', 'uk-medium', 'en-long', 'uk-long']
    assert P[0]['key'] == 14 and P[0]['instruments'] == ['sitar'] and P[0]['id'] == 'r0000'
