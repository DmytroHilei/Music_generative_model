# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Shared by prepare_rare.py and prepare_rare_giga.py: which instruments count as common, and the facts' last touch."""
import re

COMMON = {'piano', 'drums', 'acoustic guitar', 'electric bass', 'strings', 'electric guitar', 'double bass',
          'distorted guitar', 'electric piano', 'percussion', 'sound effects'}


def sh(x):
    """An instrument's share of the notes, in percent."""
    return float(str(x.get('share', '0')).strip('%<>~ ') or 0)


def polish(F, have):
    """Facts F in place: tempi that are the MIDI default (120) or can't be right (< 50, >= 200) go, `ensemble` names the
    characteristic instruments first (have: captioned files per instrument, the rarer first). Returns 1 if a tempo went."""
    drop = 0
    if F.get('tempo_bpm'):
        bpm = float(re.search(r'[\d.]+', str(F['tempo_bpm'])).group())
        if bpm == 120 or not 50 <= bpm < 200:
            F.pop('tempo_bpm')
            F.pop('tempo_word', None)
            drop = 1
    if len(F['instruments']) < 2:                            # solo files keep their own summary
        return drop
    big = [x for x in F['instruments'] if sh(x) >= 5] or F['instruments'][:1]
    rare = sorted((x for x in big if x['name'] not in COMMON), key=lambda x: (-min(sh(x), 20), have[x['name']]))
    common = [x for x in big if x['name'] in COMMON]
    med = sorted((common[:1] + rare[:4] + common[1:])[:5], key=lambda x: -sh(x))
    a = [x['name'] for x in med if x['name'] not in COMMON]
    b = [x['name'] for x in med if x['name'] in COMMON]
    if a:
        F['ensemble'] = (', '.join(a[:-1]) + ' and ' + a[-1] if len(a) > 1 else a[0]) + (' with ' + ', '.join(b) if b else '')
    return drop
