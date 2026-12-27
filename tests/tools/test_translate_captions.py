# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""tools/caption_pilot/translate.py without a model: round times, what a translation lost, retry and template."""
import collections
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools/caption_pilot')]

import clean_rules as R  # noqa: E402
import translate as T  # noqa: E402

FACTS = dict(length='1:20', seconds=80, key='D minor', key_uk='ре мінор', tempo_bpm=120, tempo_word='Allegro', time_signature='4/4',
             instruments=[dict(name='piano', uk='фортепіано', share='50%'), dict(name='synth strings', uk='синтезаторні струнні', share='30%'),
                          dict(name='piccolo', uk='флейта-піколо', share='20%')],
             ensemble='piano, synth strings, piccolo', pace='busy (9.0 onsets/s)', dynamics='soft', register='middle (mostly F3-C5)',
             texture='medium', genre=['pop', 'rock'], mood=[])


def test_round_times():
    for a, b in {'After about thirty-four seconds the drums enter.': 'After about thirty-five seconds the drums enter.',
                 'Around the 19-second mark': 'Around the 20-second mark', 'lasting 43 seconds': 'lasting about 45 seconds',
                 'After about a minute and fifty-eight seconds': 'After about two minutes',
                 'over its forty-eight-second duration': 'over its fifty-second duration', 'around fifty-nine seconds': 'around one minute',
                 'After about seven seconds': 'After about seven seconds', 'lasts for forty seconds': 'lasts for forty seconds'}.items():
        assert R.round_times(a) == b
        assert R.round_times(b) == b


def test_seconds_in_ukrainian():
    for t, n in {'на одинадцятій секунді': 11, 'сорокасекундної тривалості': 40, "п'ятдесятип'ятисекундної": 55, 'на 35-й секунді': 35,
                 "хвилини з тридцятьма п'ятьма секундами": 35, 'дві хвилини десять секунд': 10, 'на шостій секунді': 6,
                 'через пів хвилини': 30}.items():
        assert R.seconds(t, 'uk') == {n}, t


def test_key_after_a_preposition():
    assert R.keys('додають фактури до ре мажорного звучання', 'uk') == [(2, 'major')]
    assert R.keys('у сі-бемоль мінорі', 'uk') == [(10, 'minor')] and R.keys('в до-дієзі мажорі', 'uk') == [(1, 'major')]


def test_lost():
    f = R.Facts(FACTS)
    en = 'A soft Allegro pop rock piece in D minor at 120 BPM for piano, synth strings and piccolo. After forty seconds it ends.'
    uk = 'Тихий поп-рок-твір алегро в ре мінорі, 120 уд/хв, для фортепіано, синтезаторних струнних і флейти-піколо. Через сорок секунд кінець.'
    assert T.lost(en, uk, f) == []
    for a, b, why in (('ре мінорі', 'ре мажорі', 'key'), ('120', '12', 'tempo'), ('сорок секунд', 'хвилину', 'time'),
                      ('флейти-піколо', 'гобоя', 'instrument'), ('алегро ', '', 'tempo word'), ('поп-рок', 'поп', 'genre'), ('Тихий', 'Гучний', 'level')):
        assert T.lost(en, uk.replace(a, b), f) == [why], why


def test_busy_is_not_tense():
    assert T.polish('A busy piece', 'Напружений твір') == 'Насичений твір'
    assert T.polish('A busy, tense piece', 'Напружений твір') == 'Напружений твір'


def test_retemplate(tmp_path):
    import json
    import random
    import fact_templates
    f = dict(FACTS, composer_or_artist='Bach', composer_or_artist_uk='Бах')
    (tmp_path / 'facts.jsonl').write_text(''.join(json.dumps(dict(id=i, facts=f)) + '\n' for i in ('1', '2')))
    rows = [dict(id='1', en=dict(short='a', medium='b', long='c'), uk=dict(short='old', medium='x', long='y'), captioner='gemma',
                 clean={'uk.short': 'template: lost key'}),
            dict(id='2', en=dict(short='a', medium='b', long='c'), uk=dict(short='z', medium='x', long='y'), captioner='gemma', clean={})]
    (tmp_path / 'gemma_uk.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    assert T.retemplate(tmp_path, 'gemma') == (2, 1)
    got = [json.loads(line) for line in (tmp_path / 'gemma_uk.jsonl').open()]
    assert got[0]['uk']['short'] == fact_templates.captions(f, random.Random('1uk'), 'uk')['short'] and 'Бах' in got[0]['uk']['short']
    assert got[0]['uk']['medium'] == 'x' and got[1] == rows[1] and got[0]['clean'] == rows[0]['clean']


def test_retry_and_template():
    en = dict(short='Soft pop piece in D minor', medium='A soft pop piece in D minor for piano.', long='A soft piece in D major. ' + 'It is calm. ' * 12)
    good = {en['short']: 'Тихий поп-твір у ре мінорі'}

    def translator(texts, beams=3, n=1):
        return [['Тихий поп-твір'] * n if n == 1 or t not in good else ['Тихий поп-твір'] * (n - 1) + [good[t]] for t in texts]
    count = collections.Counter()
    row = T.translate([dict(id='1', en=en)], {'1': FACTS}, translator, 6, count)[0]
    assert row['uk']['short'] == good[en['short']] and count['retry helped'] == 1
    assert row['clean']['uk.medium'].startswith('template: lost key') and row['uk']['medium'] and row['en']['medium'] == en['medium']
    assert row['clean']['en.long'].startswith('template') and 'D major' not in row['en']['long']      # the wrong key: both languages
    assert row['uk']['long'] and set(row['uk']) == set(row['en']) == {'short', 'medium', 'long'}
