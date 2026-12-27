# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""eval/compare/note_follow.py: python tests/eval/test_note_follow.py (or pytest tests/)."""

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval' / 'compare'), str(ROOT / 'tests')]

import note_follow as N  # noqa: E402
from musicar.generation import piece  # noqa: E402
from musicar.text.note_tables import LEVEL_VALUES, NOTE_TABLES, caption_levels  # noqa: E402


def test_prompts_ask_what_the_rules_read():
    """The word rules read every caption as it is meant (a model with the tables gets the asked level); a change stays unknown."""
    rows = N.prompts()
    assert len(rows) == 174 == len({p['caption'] for p in rows})
    for p in rows:
        got = {k: v for k, v in caption_levels(p['caption']).items() if v is not None}
        assert got == (p['ask'] if p['kind'] != 'change' else {}), (p, got)
    piece.settings(['caption_v2'], **N.SETTING)


def test_scores():
    """Pieces that do as asked score 1, the opposite 0, one value for all 0.5."""
    rows = N.prompts()

    def played(sign):
        out = {}
        for p in rows:
            v = {t: float(np.interp(sign * p['ask'].get(t, 0), (-2, -1, 0, 1, 2), LEVEL_VALUES[t])) for t in NOTE_TABLES}
            shift = {t: sign * p['ask'].get(t, 0) * (p['kind'] == 'change') for t in NOTE_TABLES}
            out[p['id']] = (v, v, {t: v[t] + shift[t] for t in v})
        return out
    for sign, want in ((1, 1.0), (-1, 0.0), (0, 0.5)):
        s = N.scores(rows, played(sign))
        assert all(s[f'{t} {lang}'] == want for t in NOTE_TABLES for lang in ('en', 'uk')), (sign, s)
        assert s['combos en'] == s['changes uk'] == float(sign == 1)


def test_report_reads_midi():
    """A folder with two real MIDI files: the soft one and the loud one in order, the rest missing."""
    import pretty_midi
    rows = N.prompts()
    soft, loud = (next(p for p in rows if p['ask'] == {'loudness': lv} and p['kind'] == 'level' and p['group'] == 'en0') for lv in (-1, 1))
    with tempfile.TemporaryDirectory() as d:
        for p, vel in ((soft, 30), (loud, 110)):
            m = pretty_midi.PrettyMIDI()
            m.instruments.append(pretty_midi.Instrument(0))
            m.instruments[0].notes = [pretty_midi.Note(vel, 60 + i % 12, i * 0.25, i * 0.25 + 0.2) for i in range(60)]
            m.write(f"{d}/{p['id']}_0.mid")
        text, res = N.report([d])
        s = res[Path(d).name]
        assert s['pieces'] == 2 and s['loudness en'] == 1.0 and np.isnan(s['loudness uk']) and '| pieces | 2 |' in text


if __name__ == '__main__':
    from helpers import run
    run(globals())
