# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""caption_eval.py: the scores of one file against its caption."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval' / 'compare')]
import caption_eval as E  # noqa: E402


def midi(path, programs, pitches=(62, 65, 69, 62, 70, 67, 64, 61, 62)):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI()
    for g in programs:
        ins = pretty_midi.Instrument(g)
        for i in range(60):
            t = i * .5
            ins.notes.append(pretty_midi.Note(80, pitches[i % len(pitches)], t, t + .4))
        pm.instruments.append(ins)
    pm.write(str(path))


def test_score(tmp_path):
    midi(tmp_path / 'a.mid', (104, 73))                                  # sitar, flute
    row, named = E.score((str(tmp_path / 'a.mid'), 'A piece in D minor for sitar, flute and trumpet'))
    assert named == {'sitar': 1.0, 'flute': 1.0, 'trumpet': 0.0}
    assert np.isclose(row[0], 2 / 3) and row[1] == 1.0 and row[3] == 0
    row, named = E.score((str(tmp_path / 'a.mid'), 'Твір для ситара та флейти'))
    assert named == {'sitar': 1.0, 'flute': 1.0} and np.isnan(row[1])     # no key asked, no key score
    row, named = E.score((str(tmp_path / 'missing.mid'), 'A piece in D minor for sitar'))
    assert row[:3] == [0.0, 0.0, 0.0] and named == {'sitar': 0.0}


def test_interval_is_paired():
    d = np.array([.1] * 50 + [np.nan] * 5)
    assert np.allclose(E.interval(d), .1)
