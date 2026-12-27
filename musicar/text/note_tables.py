# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Attribute tables read from a window's own notes (train.py --table_names, after the file tables and 'named'): no label
file, so every store has them. Five numbers of a window (measure), each a block of soft weights on a few centres:

  loudness    mean velocity bin (0-31) of all notes
  pace        note onsets per second
  register    mean pitch of the pitched notes
  texture     pitched notes per pitched onset (1 = single notes)
  expression  spread of the velocity bins inside each instrument (0 = every note equally loud: step-entered files)

At generation the values come from the caption's words, English and Ukrainian (caption_values): 'soft', 'very loud', 'busy',
'низький регістр' -> a typical value of real files the captions call that. A table the caption doesn't mention is zeros =
'unknown'; one it names only for a part ('starts soft, ends loud') too. Tempo words (slow, Allegro) stay with the 'tempo' table: in
captioned files 'fast' says little about the onsets per second (busy in 42% of them, 19% of all).

Training shows 0 to 5 of them per window, every count equally likely (shown): captions name few, so 'all unknown' and 'one
known' have to be common in training as well.
"""
import re

import numpy as np

DT = 0.02          # seconds per time bin
DRUMS = 128
MIN_NOTES = 8      # fewer (pitched) notes: unknown
# block centres; a value gets linear weights on its two nearest ones, clipped at the ends
CENTRES = {
    'loudness': (12.0, 15.0, 18.0, 20.0, 22.0, 24.0, 27.0, 31.0),
    'pace': (0.8, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0, 16.0),
    'register': (36.0, 43.0, 50.0, 56.0, 61.0, 66.0, 72.0, 79.0),
    'texture': (1.0, 1.5, 2.2, 3.2, 5.0, 8.0),
    'expression': (0.0, 1.5, 3.2, 6.0),
}
NOTE_TABLES = tuple(CENTRES)
WIDTHS = {k: len(c) for k, c in CENTRES.items()}
# value of the levels -2 (very low) .. 2 (very high) of the caption words, rounded. loudness, pace, register: 992k GigaMIDI files (>= 15 s, >= 64
# notes) split at the caption facts' thresholds (musicar/text/captions.py VEL_Q, OPS_Q, PITCH_Q): lowest tenth of the low files, median of the
# low / medium / high ones, top tenth of the high ones. texture: 766 MidiCaps files, percentiles 2.5 / 10 / 50, then median and top tenth of the
# 'thick' ones (> 5.2). expression: the same files, about percentiles 10 / 20 / 50 / 85 / 97.5
LEVEL_VALUES = {
    'loudness': (13.0, 17.0, 20.6, 25.8, 30.0),
    'pace': (1.4, 2.4, 4.4, 9.3, 12.5),
    'register': (39.0, 44.0, 61.0, 72.5, 76.0),
    'texture': (1.0, 1.4, 2.4, 6.0, 8.0),
    'expression': (0.0, 0.5, 2.9, 4.6, 6.0),
}


def measure(pitch, velocity, delta_time, program=None):
    """{table: value or None} of a stretch of notes (1-D arrays of bins, no BOS / EOS rows; program None = piano)."""
    pitch, velocity, delta_time = (np.asarray(x, np.int64) for x in (pitch, velocity, delta_time))
    n = len(pitch)
    out = dict.fromkeys(NOTE_TABLES)
    if n < MIN_NOTES:
        return out
    program = np.zeros(n, np.int64) if program is None else np.asarray(program, np.int64)
    out['loudness'] = float(velocity.mean())
    out['pace'] = float((delta_time[1:] > 0).sum() / max(delta_time[1:].sum() * DT, 0.5))
    count = np.bincount(program)
    mean = np.bincount(program, velocity) / np.maximum(count, 1)
    out['expression'] = float(np.sqrt(((velocity - mean[program]) ** 2).mean()))
    pitched = program != DRUMS
    if pitched.sum() >= MIN_NOTES:
        out['register'] = float(pitch[pitched].mean())
        out['texture'] = float(pitched.sum() / len(np.unique(np.cumsum(delta_time)[pitched])))
    return out


def block(name, value):
    """(WIDTHS[name],) float32: soft weights (sum 1) on the two centres next to the value; None = zeros (unknown)."""
    c = np.asarray(CENTRES[name])
    out = np.zeros(len(c), np.float32)
    if value is not None:
        pos = float(np.interp(value, c, np.arange(len(c))))
        i = min(int(pos), len(c) - 2)
        out[i], out[i + 1] = 1 - (pos - i), pos - i
    return out


def value_of(name, row):
    """The value a block stands for, None for a zero row."""
    row = np.asarray(row, np.float64)
    return float(row @ np.asarray(CENTRES[name]) / row.sum()) if row.sum() > 0 else None


def shown(names, rng):
    """The note tables a training window shows: 0 to all of them, every count equally likely, then a random subset."""
    return set(rng.sample(list(names), rng.randint(0, len(names))))


# ---------------------------------------------------------------- the caption's words -> a level per table
# (regex, level) per table, tried in this order on the normalized text (caption_match._norm: lower case, 'в' read as 'у'), a match is
# cut out, so 'moderate dynamics' and 'помірна гучність' are read before 'гучн-'. Checked on captions against their facts
# (tests/text/test_note_tables.py has the cases).
_MID, _MID_UK = r'(?:medium|moderate|middle|mid|average|balanced)(?:ly)?', r'(?:помірн|середн|збалансован)\w*'
_END = r'(?![\w-])'
_WORDS = {
    'loudness': [
        (rf'{_MID}[- ](?:loud(?:ness)?|soft|dynamics?|volume){_END}', 0),
        (rf'(?:dynamics?|volume|loudness)(?: level)?(?: (?:is|are|at|a|stays?|remains?|kept|overall))* {_MID}{_END}', 0),
        (r'mezzo[- ]?(?:forte|piano)', 0),
        (rf'{_MID_UK} (?:гучн|голосн|динамік|динаміц)\w*', 0),
        (rf'(?:динамік|гучніст)\w*(?: (?:є|залишається|тримається|загалом|на|рівні))* {_MID_UK}', 0),
        (r'меццо[- ]?(?:форте|піано)', 0),
        (r'(?:pianissimo|whisper\w*|barely audible|піанісимо|ледь чутн\w*)', -2),
        (r'(?:fortissimo|deafening\w*|фортисимо|оглушлив\w*)', 2),
        (r'(?:soft(?:ly)?(?![- ](?:rock|pop|jazz|synth))|quiet(?:ly)?|gentl[ey]|hushed|subdued|delicate(?:ly)?)' + _END, -1),
        (r'(?:loud(?:ly)?|(?:powerful(?:ly)?|forceful(?:ly)?|thunder(?:ous|ing))(?! (?:drum|bass|beat|percussi)))' + _END, 1),
        (r"(?:тих(?:ий|а|е|і|о|ого|ому|им|ою|у|их|ими|ої|ій)(?!\w)|м'як\w*|приглушен\w*|делікатн\w*|ніжн\w*)", -1),
        (r'(?:гучн(?!ост|іст)\w*|голосн(?!ост|іст)\w*|потужн(?!ост|іст)\w*(?![\w]| (?:ударн|бас|барабан|біт|ритм)))', 1)],
    'pace': [
        (rf'{_MID}[- ](?:pace[ds]?|rhythm\w*|busy|active|activity){_END}', 0),
        (rf'(?:pace|rhythm)(?: (?:is|stays?|remains?|overall))* {_MID}{_END}', 0),
        (rf'{_MID_UK} (?:ритм|рухлив)\w*', 0),
        (r'(?:frantic|frenetic|шален\w* ритм)\w*', 2),
        (r'(?:sparse(?:ly)?|minimal(?:ist|istic)?|few notes|spacious)' + _END, -1),
        (r'(?:busy|busily|many notes|hectic|rhythmically (?:active|dense))' + _END, 1),
        (r'(?:скуп(?:ий|а|е|і|о|ого|ому|им|ою|у|их|ої|ій)(?!\w)|розрідж\w*|рідк(?!\w* (?:фактур|текстур))\w*|мінімалістичн\w*|небагато нот)', -1),
        (r'(?:щільн\w* ритм\w*|ритм\w* (?:\w+ )?(?:щільн|насичен)\w*|насичен\w*(?![\w]| (?:фактур|текстур|акорд|гармон|звуч))|рухлив\w*|багато нот)', 1)],
    'register': [
        (r'mid(?:dle)?[- ]to[- ](?:high|upper)' + _END, 0.5), (r'mid(?:dle)?[- ]to[- ](?:low|lower)' + _END, -0.5),
        (rf'(?:{_MID}|central)[- ](?:register|range|pitch\w*){_END}', 0),
        (r'(?:середн|центральн)\w* (?:регістр|діапазон)\w*', 0),
        (r'(?:low|lower|deep|bass)[- ](?:register|range|pitch\w*|notes?)' + _END, -1),
        (r'(?:high|higher|upper|treble)[- ](?:register|range|pitch\w*|notes?|octaves?)' + _END, 1),
        (r'(?:низьк|нижн|басов)\w* (?:регістр|діапазон|нот)\w*', -1),
        (r'(?:висок|верхн)\w* (?:регістр|діапазон|нот)\w*', 1)],
    'texture': [
        (rf'{_MID}[- ]textur\w*', 0), (rf'textur\w*(?: (?:is|are|stays?|remains?|of|a|overall))* {_MID}{_END}', 0),
        (rf'{_MID_UK} (?:фактур|текстур|щільн)\w*', 0), (rf'(?:фактур|текстур)\w*(?: (?:є|залишається|загалом))* {_MID_UK}', 0),
        (r'(?:thin(?:ly)?|light(?:ly)?[- ]textured|(?:light|transparent) texture|single[- ](?:notes?|lines?|melodic)|monophonic)' + _END, -1),
        (r'(?:thick(?:ly)?|dense(?:ly)?|chordal|(?:stacked|full) chords)' + _END, 1),
        (r"(?:прозор\w*|(?:тонк|легк|рідк)\w* (?:фактур|текстур)\w*|(?:фактур|текстур)\w* (?:тонк|легк)\w*|одноголосн\w*|одномелодійн\w*|"
         r"(?:окрем|одиночн|одинарн)\w* (?:\w+ )?(?:нот|ліні)\w*)", -1),
        (r'(?:щільн\w*(?![\w]| (?:ритм|ударн))|густ(?:ий|а|е|і|о|ого|ому|им|ою|у|их|ими|ої|ій)(?!\w)|акордов\w* (?:фактур|текстур)\w*|насичен\w* (?:фактур|текстур|акорд)\w*)', 1)],
    'expression': [
        (r'(?:mechanical(?:ly)?|robotic(?:ally)?|machine[- ]like|quantized|механічн\w*|роботичн\w*|роботизован\w*)', -1),
        (r'(?:expressive(?:ly)?|expression|rubato|human(?:ized| feel)|nuanced|live (?:feel|performance))' + _END, 1),
        (r'(?:експресивн\w*|виразн\w*|рубато|жив\w* виконанн\w*)', 1)],
}
# words that say a value moves: no single level for the table
_MOVES = {
    'loudness': r'(?:louder|softer|quieter|crescendo\w*|diminuendo|fad(?:es|ing)|гучніш\w*|тихіш\w*|голосніш\w*|крещендо|стиха\w*|затиха\w*)',
    'pace': r'(?:busier|sparser|жвавіш\w*|рухливіш\w*)', 'texture': r'(?:thinner|thicker|denser|fuller texture|щільніш\w*|прозоріш\w*)',
    'register': r'(?:вищ|нижч)\w* регістр\w*', 'expression': r'(?!)'}
# a sentence about one part of the piece ('begins softly', 'after a minute the drums enter', 'a loud ending') says nothing about
# the whole: its words are left out
_PART = re.compile(
    r"(?<![\w-])(?:begin\w*|start\w*|open(?:s|ing)|after|then|later|around the|towards?|near the end|ends?|ending|conclud\w*|clos(?:e|es|ing)|"
    r"finish\w*|final\w*|midway|halfway|brief\w*|passages?|transition\w*|shift\w*|sections?|builds?|building|before|until|intro\w*|outro|"
    r"gives way|joins?|enters?|settl\w*|mov(?:es|ing) (?:to|into|from)|half|seconds?|"
    r"почина\w*|початк\w*|спочатку|спершу|відкрива\w*|потім|згодом|далі|після|пізніше|наприкінці|кінець|кінц\w*|заверш\w*|фінал\w*|"
    r"секунд\w*|хвилині|за хвилину|через|перш ніж|середин\w*|урив\w*|секці\w*|частин\w*|пасаж\w*|переход\w*|нароста\w*|вступ\w*|"
    r"приєдну\w*|зміню\w*|перехід)(?![\w-])")
_START = r'(?<![\w-])'
_RULES = {k: [(re.compile(_START + p), lv) for p, lv in v] for k, v in _WORDS.items()}
_MOVE_RE = {k: re.compile(_START + p) for k, p in _MOVES.items()}
_BEFORE = re.compile(_START + r"(?:not|never|isn't|without|не|ні|без|жодн\w*)(?: (?:too|very|so|overly|any|a|an|the|надто|дуже|занадто|такий|така))* $")
_VERY = re.compile(_START + r'(?:very|extremely|really|super|incredibly|intensely|дуже|надзвичайно|вкрай|неймовірно|надто) $')
_BIT = re.compile(_START + r'(?:fairly|slightly|somewhat|relatively|rather|quite|a bit|a little|досить|доволі|трохи|дещо|відносно|порівняно) $')


def caption_levels(text):
    """{table: level -2 .. 2 (0 = medium) or None} of a caption's words. 'not loud' is no request; two different levels of one
    table ('soft ... loud') or a word of change ('louder') = None; 'soft' and 'very soft' = very soft. Only sentences about the
    whole piece count (_PART)."""
    from musicar.generation.caption_match import _norm  # imports musicar.text
    out = dict.fromkeys(NOTE_TABLES)
    whole = ' | '.join(s for s in map(_norm, re.split(r'[.!?;]+(?=\s|$)', text or '')) if not _PART.search(s))
    if not whole.strip():
        return out
    for name, rules in _RULES.items():
        t, found = whole, []
        moves = bool(_MOVE_RE[name].search(t))
        for rx, level in rules:
            while (m := rx.search(t)):
                before = t[:m.start()]
                t = before + ' | ' + t[m.end():]
                if _BEFORE.search(before):
                    continue
                if abs(level) == 1:
                    level_here = level * (2 if _VERY.search(before) else 0.5 if _BIT.search(before) else 1)
                else:
                    level_here = level
                found.append(level_here)
        if found and not moves and len({np.sign(x) for x in found}) == 1:
            out[name] = float(max(found, key=abs))
    return out


def caption_values(text):
    """{table: value or None}: caption_levels in the tables' units (LEVEL_VALUES, linear between the levels)."""
    return {k: None if lv is None else float(np.interp(lv, (-2, -1, 0, 1, 2), LEVEL_VALUES[k]))
            for k, lv in caption_levels(text).items()}


def caption_block(name, captions, default=None):
    """(n, WIDTHS[name]) float32: the table block of each caption. default: the level of a caption that doesn't name the table
    (e.g. 1 for 'expression' = play it expressively); '' stays unknown."""
    out = np.zeros((len(captions), WIDTHS[name]), np.float32)
    for row, text in zip(out, captions):
        v = caption_values(text)[name]
        if v is None and default is not None and text:
            v = float(np.interp(default, (-2, -1, 0, 1, 2), LEVEL_VALUES[name]))
        row[:] = block(name, v)
    return out
