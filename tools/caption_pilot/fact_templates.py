# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Captions written from the facts alone (no LLM): short / medium / long, English and Ukrainian. clean.py puts one in
the place of a caption its rules cannot repair. Ukrainian forms come from musicar/text/vocab.py (declined instrument
names, adjective pairs), so every sentence agrees; wording is drawn with the given rng.

    captions(facts, rng, 'uk') -> {'short': ..., 'medium': ..., 'long': ...}
"""
import re

from musicar.text import vocab as V

EN_GENRE = {}
for _id, _g in V.GENRE.items():
    if _g.get('en'):
        EN_GENRE.setdefault(_g['en'][0], _id)
LEVELS = {'dynamics': ('soft', 'medium', 'loud'), 'rhythm': ('sparse', 'moderate', 'busy'),
          'register': ('low', 'middle', 'high'), 'texture': ('thin', 'medium', 'thick')}
ADJ_UK = {'soft': [('тихий', 'тиха'), ("м'який", "м'яка")], 'loud': [('гучний', 'гучна')],
          'sparse': [('розріджений', 'розріджена')], 'busy': [('жвавий', 'жвава'), ('рухливий', 'рухлива')]}
ADJ_EN = {'soft': ['quiet', 'soft', 'gentle'], 'loud': ['loud', 'powerful'], 'sparse': ['sparse', 'spacious'],
          'busy': ['busy', 'lively']}
CHANGE_UK = {('dynamics', 1): ['музика стає гучнішою', 'звучання посилюється'],
             ('dynamics', -1): ['музика стає тихішою', 'звучання стихає'],
             ('rhythm', 1): ['ритм стає жвавішим', 'ритм пожвавлюється'],
             ('rhythm', -1): ['ритм стає рідшим', 'музика стає спокійнішою'],
             ('register', 1): ['звучання переходить у вищий регістр'],
             ('register', -1): ['звучання переходить у нижчий регістр'],
             ('texture', 1): ['фактура стає щільнішою'], ('texture', -1): ['фактура стає прозорішою']}
CHANGE_EN = {('dynamics', 1): ['the music gets louder', 'the dynamics rise'],
             ('dynamics', -1): ['the music gets quieter', 'the dynamics soften'],
             ('rhythm', 1): ['the rhythm gets busier', 'the pace picks up'],
             ('rhythm', -1): ['the rhythm thins out', 'the pace calms down'],
             ('register', 1): ['the music moves to a higher register'],
             ('register', -1): ['the music moves to a lower register'],
             ('texture', 1): ['the texture grows thicker'], ('texture', -1): ['the texture gets thinner']}
NUM_EN = 'zero one two three four five six seven eight nine ten eleven twelve'.split()
NUM_UK = [None, None, ('дві', 'двох'), ('три', 'трьох'), ('чотири', 'чотирьох'), ("п'ять", "п'яти"), ('шість', 'шести'),
          ('сім', 'семи'), ('вісім', 'восьми'), ("дев'ять", "дев'яти"), ('десять', 'десяти'),
          ('одинадцять', 'одинадцяти'), ('дванадцять', 'дванадцяти')]  # accusative (feminine), genitive


def word(value):
    return str(value or '').split(' ')[0]


def cap(s):
    return s[:1].upper() + s[1:]


def join(items, last):
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + f' {last} ' + items[-1]


def half_minutes(seconds):
    """(whole minutes, is there a half) of seconds rounded to half a minute."""
    h = max(1, round(seconds / 30))
    return h // 2, h % 2


def span_uk(seconds, case):
    """'хвилину', 'дві з половиною хвилини' (case 0, after 'через'); 'хвилини', 'двох хвилин' (case 1, after 'близько')."""
    m, half = half_minutes(seconds)
    if m == 0:
        return 'пів хвилини'
    if m == 1:
        return 'півтори хвилини' if half else ('хвилину', 'хвилини')[case]
    n = NUM_UK[m][case] if m < len(NUM_UK) else str(m)
    last2, last = m % 100, m % 10
    noun = 'хвилини' if case == 0 and last in (2, 3, 4) and last2 not in (12, 13, 14) else 'хвилин'
    if m > 12 and last == 1 and last2 != 11:
        noun = ('хвилину', 'хвилини')[case]
    return f'{n} з половиною {noun}' if half and m <= 12 else f'{n} {noun}'


def span_en(seconds):
    m, half = half_minutes(seconds)
    if m == 0:
        return 'half a minute'
    if m == 1:
        return 'a minute and a half' if half else 'a minute'
    n = NUM_EN[m] if m < len(NUM_EN) else str(m)
    return f'{n} and a half minutes' if half and m <= 12 else f'{n} minutes'


def names(facts, k):
    """The k largest instruments (>= 5% of the notes, at least one)."""
    big = [i['name'] for i in facts['instruments'] if int(i['share'].rstrip('%')) >= 5] or \
          [i['name'] for i in facts['instruments'][:1]]
    return [n for n in big if n in V.INSTRUMENT][:k]


def who_en(facts):
    """The composer or artist of the file, '' if unknown."""
    return (facts.get('composer_or_artist') or '').strip()


def who_uk(facts):
    """The same in Ukrainian; bands and names without a Ukrainian spelling stay as in English (Nirvana, Queen)."""
    return (facts.get('composer_or_artist_uk') or facts.get('composer_or_artist') or '').strip()


def uk_form(name, case):
    """0 nominative, 1 genitive, 2 instrumental."""
    return V.INSTRUMENT[name][1][0][case]


def changes(facts, limit=3):
    """[(second, instruments in, instruments out, [(field, +1 / -1)])]: the largest changes between neighbouring
    sections, in time order; none in the first 20 seconds."""
    out = []
    secs = facts.get('sections') or []
    for a, b in zip(secs, secs[1:]):
        mm, ss = b['from'].split(':')
        t = int(mm) * 60 + int(ss)
        ins = [n for n in b['instruments'] if n not in a['instruments']]
        outs = [n for n in a['instruments'] if n not in b['instruments']]
        moves = []
        for k, order in LEVELS.items():
            x, y = word(a.get(k)), word(b.get(k))
            if x in order and y in order and x != y:
                moves.append((k, 1 if order.index(y) > order.index(x) else -1))
        if t >= 20 and (ins or outs or moves):
            out.append((len(ins) + len(outs) + len(moves), t, ins, outs, moves))
    best, taken = [], set()
    for e in sorted(out, key=lambda e: -e[0]):
        when = 'end' if e[1] > 0.85 * facts['seconds'] else half_minutes(e[1])
        if when not in taken and len(best) < limit:             # one change per named point in time
            taken.add(when)
            best.append(e[1:])
    return sorted(best, key=lambda e: e[0])


# ---------------------------------------------------------------------------------------------------------- Ukrainian

def np_uk(f, rng, adjectives=2):
    """(noun phrase in the nominative, what follows the noun)."""
    noun, _, gender = rng.choice([n for n in V.NOUNS_UK if n[0] in ('твір', 'композиція', "п'єса")])
    fem = gender == 'f'
    adj, post, prefix = [], '', ''
    for k in (word(f.get('dynamics')), word(f.get('pace'))):
        if k in ADJ_UK:
            adj.append(rng.choice(ADJ_UK[k])[fem])
    if f['seconds'] < 45:
        adj.insert(0, ('короткий', 'коротка')[fem])
    adj = adj[:adjectives]
    genre = [EN_GENRE[g] for g in f['genre'] if g in EN_GENRE]
    if genre:
        g = V.GENRE[rng.choice(genre)]
        if g.get('uk'):
            adj.append(rng.choice(g['uk'])[fem])
        if g.get('prefix'):
            prefix = g['prefix'] + '-'
        elif g.get('uk_post') and not g.get('uk'):
            post = ' ' + rng.choice(g['uk_post'])
    return ' '.join(adj + [prefix + noun]), post


def key_uk(f, locative):
    if not f.get('key'):
        return ''
    tonic, mode = f['key'].split()
    return f'{"у" if tonic[0] == "F" else "в"} {V.KEY_UK[tonic]} {V.MODE_UK[mode][1]}' if locative else \
        f'{V.KEY_UK[tonic]} {V.MODE_UK[mode][0]}'


def tempo_uk(f, rng):
    parts = []
    italian = (V.TEMPO_WORD.get(f.get('tempo_word')) or (None, None))[1]
    if italian:
        parts.append(f'темп {V.ITALIAN_UK[italian]}')
    if f.get('tempo_bpm'):
        parts.append(f'{f["tempo_bpm"]} уд/хв')
    if f.get('time_signature'):
        parts.append(f'розмір {f["time_signature"]}')
    return ', '.join(parts)


def sound_uk(f, rng):
    """'середній регістр і прозора фактура'"""
    reg = {'low': 'низький регістр', 'middle': 'середній регістр', 'high': 'високий регістр'}.get(word(f.get('register')))
    tex = {'thin': rng.choice(['прозора фактура', 'окремі ноти']), 'medium': 'фактура середньої щільності',
           'thick': rng.choice(['щільна фактура', 'щільні акорди'])}.get(word(f.get('texture')))
    return join([x for x in (reg, tex) if x], 'і') if reg or tex else ''


def verb_uk(items, singular, plural):
    return plural if len(items) > 1 or V.INSTRUMENT[items[0]][1][0][3] else singular


def list_uk(items, case, k=3):
    items = items[:k]
    return join([uk_form(n, case) for n in items], 'та')


def uk(f, rng, limit=3):
    drums_only = f['ensemble'] == 'drums only'
    who = who_uk(f)
    out = {}
    # short
    ns = names(f, 3)
    np, post = np_uk(f, rng, 1)
    key = key_uk(f, True)
    if rng.random() < 0.6:
        s = f'{np}{post} для {list_uk(ns, 1)}' + (f' {key}' if key else '')
    else:
        s = f'{np}{post}: {list_uk(ns, 0)}' + (f', {key_uk(f, False)}' if key else '')
    out['short'] = cap(s) + (f', автор — {who}' if who else '')
    # medium
    ns = names(f, 4)
    np, post = np_uk(f, rng)
    s = f'{np}{post} для {list_uk(ns, 1, 4)}' + (f' {key}' if key else '') + \
        f', тривалість — близько {span_uk(f["seconds"], 1)}.'
    tail = '' if drums_only else sound_uk(f, rng)
    tempo = tempo_uk(f, rng)
    out['medium'] = cap(s) + (f' Автор — {who}.' if who else '') + (f' {cap(tail)}.' if tail else '') + \
        (f' {cap(tempo)}.' if tempo else '')
    # long
    np, post = np_uk(f, rng)
    s = [cap(f'{np}{post}' + (f' {key}' if key else '') + f' тривалістю близько {span_uk(f["seconds"], 1)}.')]
    if who:
        s.append(f'Автор — {who}.')
    if tempo:
        s.append(cap(tempo) + '.')
    secs = f.get('sections') or []
    if secs and secs[0]['instruments']:
        first = [n for n in secs[0]['instruments'] if n in V.INSTRUMENT][:4]
        mood = {'soft': 'тихо', 'loud': 'гучно'}.get(word(secs[0].get('dynamics')))
        s.append(f'Спочатку {mood + " " if mood else ""}{verb_uk(first, "звучить", "звучать")} {list_uk(first, 0, 4)}.')
        for t, ins, outs, moves in changes(f, limit):
            when = rng.choice(['Ближче до кінця', 'Під кінець']) if t > 0.85 * f['seconds'] else \
                f'Приблизно через {span_uk(t, 0)}'
            ins, outs = [n for n in ins if n in V.INSTRUMENT][:3], [n for n in outs if n in V.INSTRUMENT][:3]
            parts = []
            if ins:
                parts.append(f'{verb_uk(ins, "вступає", "вступають")} {list_uk(ins, 0)}')
            if outs:
                parts.append(f'{verb_uk(outs, "замовкає", "замовкають")} {list_uk(outs, 0)}')
            for k, d in moves[:max(1, 2 - len(parts))]:
                parts.append(rng.choice(CHANGE_UK[(k, d)]))
            s.append(f'{when} {join(parts[:2], "і")}.' if len(parts[:2]) == 1 else f'{when} {parts[0]}, а {parts[1]}.')
    else:
        s.append(f'{cap(verb_uk(ns, "звучить", "звучать"))} {list_uk(ns, 0, 4)}.')
    if tail:
        s.append(rng.choice(['Загалом переважають {}.', 'Для твору характерні {}.']).format(tail) if ' і ' in tail else
                 f'Характерна риса — {tail}.')
    out['long'] = ' '.join(s)
    return out


# ------------------------------------------------------------------------------------------------------------ English

def np_en(f, rng, adjectives=2):
    adj = [rng.choice(ADJ_EN[k]) for k in (word(f.get('dynamics')), word(f.get('pace'))) if k in ADJ_EN]
    if f['seconds'] < 45:
        adj.insert(0, 'short')
    adj = adj[:adjectives]
    if f['genre']:
        adj.append(rng.choice(f['genre']))
    solo = f['ensemble'].startswith('solo ')
    return ' '.join(adj + ([f['ensemble']] if solo else [])), rng.choice(['piece', 'track', 'composition']), solo


def plural_en(items):
    return len(items) > 1 or items[0].endswith('s') and not items[0].endswith('ss')


def article(s):
    return ('an ' if re.match(r'(?:[aeio]|u(?!ni))', s, re.I) else 'a ') + s


def en(f, rng, limit=3):
    drums_only = f['ensemble'] == 'drums only'
    key = f' in {f["key"]}' if f.get('key') else ''
    by = f' by {who_en(f)}' if who_en(f) else ''
    out = {}
    ns = names(f, 4)

    def head(adjectives, k):
        adj, noun, solo = np_en(f, rng, adjectives)
        s = f'{adj} {noun}'.strip() + by
        return s if solo else f'{s} for {join(ns[:k], "and")}'
    out['short'] = cap(head(1, 3) + key)
    reg = {'low': 'a low register', 'middle': 'a middle register', 'high': 'a high register'}.get(word(f.get('register')))
    tex = {'thin': 'mostly single notes', 'medium': 'a medium texture', 'thick': 'thick stacked chords'
           }.get(word(f.get('texture')))
    tail = '' if drums_only else join([x for x in (reg, tex) if x], 'and') if reg or tex else ''
    tempo = ', '.join(x for x in (f'{f["tempo_bpm"]} BPM' if f.get('tempo_bpm') else '',
                                  f'{f["time_signature"]} time' if f.get('time_signature') else '') if x)
    out['medium'] = cap(article(head(2, 4) + key)) + f', about {span_en(f["seconds"])} long' + \
        (f', with {tail}.' if tail else '.') + (f' It runs at {tempo}.' if f.get('tempo_bpm') else '')
    adj, noun, _ = np_en(f, rng)
    s = [cap(article(f'{adj} {noun}'.strip() + by + key)) + f', about {span_en(f["seconds"])} long.']
    if f.get('tempo_bpm'):
        s.append(f'It runs at {tempo}.')
    secs = f.get('sections') or []
    if secs and secs[0]['instruments']:
        how = {'soft': ' quietly', 'loud': ' loudly'}.get(word(secs[0].get('dynamics')), '')
        s.append(f'It opens{how} with {join(secs[0]["instruments"][:4], "and")}.')
        for t, ins, outs, moves in changes(f, limit):
            when = 'Near the end' if t > 0.85 * f['seconds'] else f'After about {span_en(t)}'
            parts = []
            if ins:
                parts.append(f'{join(ins[:3], "and")} {"enter" if plural_en(ins) else "enters"}')
            if outs:
                parts.append(f'{join(outs[:3], "and")} {"drop" if plural_en(outs) else "drops"} out')
            for k, d in moves[:max(1, 2 - len(parts))]:
                parts.append(rng.choice(CHANGE_EN[(k, d)]))
            s.append(f'{when} {join(parts[:2], "and")}.')
    else:
        s.append(f'It is played by {join(ns, "and")}.')
    if tail:
        s.append(f'Overall it has {tail}.')
    out['long'] = ' '.join(s)
    return out


def captions(facts, rng, lang):
    if not names(facts, 4):                      # no instrument at all (a file without notes): nothing to describe, clean.py drops the file
        return dict.fromkeys(('short', 'medium', 'long'), '')
    out = (uk if lang == 'uk' else en)(facts, rng, 3)
    if len(out['long'].split()) > 90:            # the prompt's upper bound for a long caption
        out = (uk if lang == 'uk' else en)(facts, rng, 1)
    return out
