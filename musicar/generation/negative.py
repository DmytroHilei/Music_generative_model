# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Opposite captions for guidance: the caption with the attributes it states flipped (minor <-> major, fast <-> slow,
loud <-> quiet, high <-> low, happy <-> sad, 'without drums' -> 'with drums', and the Ukrainian forms), used as the
negative branch of classifier-free guidance (sampling.generate text_neg) instead of no caption. Guidance then pushes
along caption minus opposite, the attributes that were flipped, not along caption minus nothing. Words the caption
shares with its opposite (instruments, genre) get no push from the negative.

    opposite_caption('a sad slow piano ballad')     -> 'a happy fast piano ballad'
    opposite_caption('твір у мінорі')                -> 'твір у мажорі'
    opposite_caption('solo piano')                   -> None (nothing to flip: plain guidance)
"""

import re

# English, whole words (case kept: 'Fast' -> 'Slow'); one-way entries where the reverse is another word
_EN = {
    'major': 'minor', 'minor': 'major',
    'fast': 'slow', 'slow': 'fast', 'faster': 'slower', 'slower': 'faster', 'quick': 'slow', 'quickly': 'slowly',
    'slowly': 'quickly', 'busy': 'sparse', 'sparse': 'busy', 'dense': 'sparse',
    'loud': 'quiet', 'quiet': 'loud', 'soft': 'loud', 'louder': 'quieter', 'quieter': 'louder', 'softer': 'louder',
    'loudly': 'softly', 'softly': 'loudly', 'powerful': 'gentle', 'gentle': 'powerful', 'aggressive': 'gentle',
    'high': 'low', 'low': 'high', 'higher': 'lower', 'lower': 'higher', 'deep': 'high',
    'happy': 'sad', 'sad': 'happy', 'cheerful': 'gloomy', 'gloomy': 'cheerful', 'joyful': 'sad',
    'melancholic': 'cheerful', 'melancholy': 'cheerful', 'upbeat': 'melancholic',
    'bright': 'dark', 'dark': 'bright', 'energetic': 'calm', 'calm': 'energetic', 'relaxing': 'energetic',
    'relaxed': 'energetic', 'peaceful': 'intense', 'intense': 'peaceful',
    'allegro': 'adagio', 'presto': 'largo', 'vivace': 'lento', 'prestissimo': 'largo', 'adagio': 'allegro',
    'largo': 'presto', 'lento': 'vivace',
    'without': 'with',
}
_EN_RE = re.compile(r'\b(' + '|'.join(sorted(_EN, key=len, reverse=True)) + r')\b', re.IGNORECASE)

# Ukrainian stems: the ending stays (мінорі -> мажорі, високому -> низькому, швидко -> повільно)
_UK = {
    'мажор': 'мінор', 'мінор': 'мажор', 'швидк': 'повільн', 'повільн': 'швидк', 'гучн': 'тих', 'голосн': 'тих',
    'тих': 'гучн', 'висок': 'низьк', 'низьк': 'висок', 'енергійн': 'спокійн', 'спокійн': 'енергійн',
    'потужн': "м'як", "м'як": 'потужн', 'весел': 'сумн', 'сумн': 'весел',
}
_UK_RE = re.compile(r"\b(" + '|'.join(re.escape(k).replace("'", "['ʼ’]") for k in sorted(_UK, key=len, reverse=True))
                    + r")(\w*)", re.IGNORECASE)
_UK_PHRASES = {'без ударних': 'з ударними', 'без барабанів': 'з барабанами'}


def _cased(word, new):
    if word.isupper() and len(word) > 1:
        return new.upper()
    return new[0].upper() + new[1:] if word[0].isupper() else new


def _uk_stem(sub):
    key = re.sub("[ʼ’]", "'", sub.lower())
    return _UK.get(key)


def opposite_caption(caption):
    """The caption with its stated attributes flipped, or None when it states none of them (then the negative branch
    should stay 'no caption')."""
    if not caption:
        return None
    flips = [0]

    def en(m):
        flips[0] += 1
        return _cased(m.group(1), _EN[m.group(1).lower()])

    def uk(m):
        new = _uk_stem(m.group(1))
        if new is None:
            return m.group(0)
        flips[0] += 1
        return _cased(m.group(1), new) + m.group(2)
    out = caption
    for a, b in _UK_PHRASES.items():
        if a in out.lower():
            out = re.sub(re.escape(a), b, out, flags=re.IGNORECASE)
            flips[0] += 1
    out = _EN_RE.sub(en, out)
    out = _UK_RE.sub(uk, out)
    return out if flips[0] else None
