# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Rule pass over the free captions (tools/caption_pilot/clean.py, clean_rules.py, fact_templates.py). No LanguageTool
server needed: its matches are given."""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools' / 'caption_pilot')]

import clean as K  # noqa: E402
import clean_rules as R  # noqa: E402
import fact_templates as F  # noqa: E402
from musicar.text import vocab as V  # noqa: E402

SECTION = dict(rhythm='moderate', dynamics='soft', register='middle', texture='medium')
FACTS = dict(length='3:05', seconds=185, ensemble='2 pitched instruments + drums', key='D minor', key_uk='ре мінор',
             instruments=[dict(name='piano', uk='фортепіано', share='60%'), dict(name='strings', uk='струнні', share='25%'),
                          dict(name='drums', uk='ударні', share='15%')],
             pace='moderate (5.1 onsets/s)', dynamics='soft', register='middle (mostly D2-A5)', texture='medium', genre=['pop'], mood=[],
             sections=[{'from': '0:00', 'to': '0:40', 'instruments': ['piano'], 'drums': 'without drums', **SECTION},
                       {'from': '0:40', 'to': '3:05', 'instruments': ['piano', 'strings', 'drums'], 'drums': 'with drums', **SECTION}])


def test_phrases():
    for a, b in [('Соло в до мінор', 'Соло в до мінорі'), ('у сі-бемолі мажорі', 'у сі-бемоль мажорі'),
                 ('Приблизно на півхвилині ритм рідшає', 'Приблизно через пів хвилини ритм рідшає'),
                 ('рідкісними одиночними нотами', 'розрідженими окремими нотами'), ('темп Allegro', 'темп Алегро'), ('Барочний твір', 'Бароковий твір'), ('у барочному стилі', 'у бароковому стилі'), ('чуть більше', 'трохи більше'),
                 ('заключна частина', 'завершальна частина'), ('простора зала', 'простора зала'),
                 ('приблизно два з половиною хвилини', 'приблизно дві з половиною хвилини'), ('п’єса', "п'єса")]:
        assert R.phrases(a) == b, R.phrases(a)
    assert R.phrases('Для шести pitched instruments') == 'Для шести pitched instruments'
    assert R.phrases('for six pitched instruments', 'en') == 'for six instruments'
    same = "Тиха п'єса для фортепіано в ля мінорі: від соль до сі-бемоль, близько двох з половиною хвилин, рідкі ноти."
    assert R.phrases(same) == same


def test_words():
    bad = {'дисторшном', 'поп-пісня', 'барочний', 'коротka', 'мюзікал'}
    assert R.known('дисторшном', bad) and R.known('Поп-пісня', bad) and not R.known('барочний', bad)
    assert list(R.candidates('барочний')) == ['бароковий'] and 'коротка' in list(R.candidates('коротka'))
    fixes = {'барочний': 'бароковий', 'мюзікал': None, 'голста': None}
    facts = R.Facts(dict(FACTS, composer_or_artist='Gustav Holst', composer_or_artist_uk='Густав Голст'))
    assert K.words('Барочний твір Голста', fixes, facts) == ('Бароковий твір Голста', False)
    assert K.words('Тихий мюзікал', fixes, facts)[1]


def test_grammar_edits_and_rejects():
    t = "Тиха на протязі всього твору, ударні та бас-гітара задають рівний ритм, рідкій аранжуванні біля двох хвилин"
    def m(rule, s, *rep):
        return rule, t.index(s), len(s), list(rep)
    out, rejects = R.grammar(t, [m('na_protyazi', 'на протязі', 'упродовж'), m('UK_NOUN_VERB_INFLECTION_AGREEMENT', 'бас-гітара задають'),
                                 m('UK_ADJ_NOUN_INFLECTION_AGREEMENT', 'рідкій аранжуванні', 'рідкому аранжуванні'),
                                 m('bilya_num', 'біля двох', 'близько двох')])
    assert 'Тиха протягом всього твору' in out and 'близько двох хвилин' in out
    assert [r for _, r in rejects] == ['UK_ADJ_NOUN_INFLECTION_AGREEMENT'] and out[rejects[0][0]:].startswith('рідкій')


def test_problems():
    facts = R.Facts(FACTS)
    assert R.problems('A quiet pop piece for piano, strings and drums in D minor, lasting about three minutes.', 'en', facts) == []
    assert R.problems('Тиха поп-пісня в ре мінорі, без гітари, тривалістю близько трьох хвилин.', 'uk', facts) == []
    for t, lang, why in [('Quiet piano and trumpet', 'en', 'instrument'), ('Соло в мі мінорі', 'uk', 'key'), ('Pop at 120 BPM', 'en', 'tempo'),
                         ('Твір у розмірі 4/4', 'uk', 'time signature'), ('Твір тривалістю близько чотирнадцяти хвилин', 'uk', 'length'),
                         ('Твір близько двох half', 'uk', 'Latin word'), ('A Renaissance label suggests an old style', 'en', 'meta')]:
        assert why in R.problems(t, lang, facts), (t, R.problems(t, lang, facts))
    none = R.Facts(dict(FACTS, genre=[]))
    assert 'genre invented' in R.problems('A jazz piece', 'en', none) and R.problems('A jazz piece', 'en', facts) == []
    rock = R.Facts(dict(FACTS, genre=[], instruments=[dict(name=n, uk='', share='50%') for n in ('distorted guitar', 'drums')], sections=[]))
    assert R.problems('A rock track', 'en', rock) == []


def test_repair_drops_or_replaces():
    good = 'A quiet pop piece in D minor for piano, strings and drums. It opens with solo piano playing softly in the middle register. ' \
           'After about forty seconds the strings and the drums enter and stay until the very end of the piece.'
    caps = dict(short='Quiet trumpet piece', medium='A quiet pop piece for piano.', long=good + ' A trumpet closes it.')
    got = K.repair(caps, 'en', R.Facts(FACTS), {}, None)
    assert got['short'][:2] == (None, 'template') and got['medium'] == (caps['medium'], None, [])
    assert got['long'][0] == good and got['long'][1] == 'sentence dropped'
    got = K.repair(dict(caps, long='A trumpet leads. ' + good), 'en', R.Facts(FACTS), {}, None)
    assert got['long'][1] == 'template'                                 # the first sentence names the piece


def test_filler_becomes_a_template():
    good = dict(short='Quiet pop piece in D minor', medium='A quiet pop piece in D minor for piano, strings and drums.',
                long='A quiet pop piece in D minor. ' + 'Piano, strings and drums play softly in the middle register. ' * 2 + 'It stays quiet to the very end.')
    assert all(v[1] is None for v in K.repair(good, 'en', R.Facts(FACTS), {}, None).values())
    got = K.repair(dict(good, medium='placeholder'), 'en', R.Facts(FACTS), {}, None)
    assert got['medium'] == (None, 'template', ['filler']) and got['short'][1] is None
    got = K.repair(dict(good, medium='x', long='A quiet pop piece ...'), 'en', R.Facts(FACTS), {}, None)
    assert all(v[1] == 'template' for v in got.values())                # a false start: the short one goes too
    assert R.problems('Тихий твір', 'en', R.Facts(FACTS)) == ['foreign script']


def test_a_repeated_word_becomes_a_template():
    good = dict(short='Quiet pop piece in D minor', medium='A quiet pop piece in D minor for piano, strings and drums.',
                long='A quiet pop piece in D minor. ' + 'Piano, strings and drums play softly in the middle register. ' * 2 + 'It stays quiet to the very end.')
    got = K.repair(dict(good, medium='A quiet pop piece with a light, light, light feel for piano.'), 'en', R.Facts(FACTS), {}, None)
    assert got['medium'] == (None, 'template', ['repeated word']) and got['short'][1] is None and got['long'][1] is None
    assert K.REPEAT.search('завершується ударними ударними ударними') and K.REPEAT.search('рухливим, рухливим рухливим')
    assert not K.REPEAT.search('дуже, дуже тихо') and not K.REPEAT.search('ча-ча-ча, ля ля ля')


def test_templates_name_the_composer():
    for who, who_uk, want_uk in (('Bach', 'Бах', 'Бах'), ('Nirvana', 'Nirvana', 'Nirvana'), ('Guillaume Lasceux', None, 'Guillaume Lasceux')):
        f = dict(FACTS, composer_or_artist=who, composer_or_artist_uk=who_uk)
        en, uk = F.captions(f, random.Random(1), 'en'), F.captions(f, random.Random(1), 'uk')
        assert all(f'by {who}' in t for t in en.values()), en
        assert all(want_uk in t for t in uk.values()) and uk['short'].endswith(f'автор — {want_uk}'), uk
        for lang, c in (('en', en), ('uk', uk)):
            assert all(R.problems(t, lang, R.Facts(f)) == [] for t in c.values()), c
    plain = F.captions(FACTS, random.Random(1), 'uk')
    assert not any('автор' in t.lower() for t in plain.values())
    assert F.captions(dict(FACTS, instruments=[], sections=[], ensemble='0 pitched instruments, no drums'), random.Random(1), 'uk') == \
        dict(short='', medium='', long='')                              # a file without notes: nothing to describe


def test_templates_follow_the_facts():
    rng = random.Random(0)
    names = list(V.INSTRUMENT)
    for i in range(400):
        ns = rng.sample(names, rng.randint(1, 5))
        inst = [dict(name=n, uk='', share='20%') for n in ns]
        secs = [dict(SECTION, instruments=rng.sample(ns, rng.randint(1, len(ns))), drums='with drums' if 'drums' in ns else 'without drums',
                     dynamics=rng.choice(['soft', 'medium', 'loud']), **{'from': f'{m}:20', 'to': f'{m + 1}:20'}) for m in range(4)]
        f = dict(FACTS, instruments=inst, sections=secs if i % 2 else [], seconds=rng.choice([20, 70, 95, 260, 620, 1300]),
                 key=rng.choice([None, 'F# minor', 'Eb major']), genre=rng.sample(sorted(F.EN_GENRE), rng.randint(0, 2)),
                 ensemble=f'solo {ns[0]}' if len(ns) == 1 else f'{len(ns)} pitched instruments, no drums')
        for lang in ('en', 'uk'):
            c = F.captions(f, random.Random(i), lang)
            for lv, t in c.items():
                assert not set(R.problems(t, lang, R.Facts(f))) - {'no drums'}, (R.problems(t, lang, R.Facts(f)), t, ns)
                assert '  ' not in t and t[0].isupper() and len(t.split()) <= dict(short=22, medium=50, long=105)[lv], t
    assert F.span_uk(150, 0) == 'дві з половиною хвилини' and F.span_uk(300, 1) == "п'яти хвилин" and F.span_uk(21 * 60, 0) == '21 хвилину'
    assert F.verb_uk(['drums'], 'вступає', 'вступають') == 'вступають' and F.verb_uk(['piano'], 'вступає', 'вступають') == 'вступає'


def test_phrases_of_the_translator():
    from clean_rules import phrases
    assert phrases('Рок-трек у ля мажорі, веде гітара з дисторшном, ударні тихі.') == \
        'Рок-трек у ля мажорі: веде гітара з дисторшном, ударні тихі.'
    assert phrases('Тихий твір: веде орган, веде й флейта.') == 'Тихий твір: веде орган, веде й флейта.'
    assert phrases('Тихий твір. Гучний поп-трек, веде рояль.') == 'Тихий твір. Гучний поп-трек: веде рояль.'
    assert phrases('Мелодія, яку веде гітара, веде до фіналу.') == 'Мелодія, яку веде гітара, веде до фіналу.'
    assert phrases('Звук тримається протягом усієї двох хвилин.') == 'Звук тримається протягом усіх двох хвилин.'
    assert phrases('Лунає протягом усієї тридцяти двох секунд.') == 'Лунає протягом усіх тридцяти двох секунд.'
    assert phrases('Лунає протягом усієї п\'єси.') == 'Лунає протягом усієї п\'єси.'
    assert phrases('Музика має розріджений ритмічний ритм.') == 'Музика має розріджений ритм.'
