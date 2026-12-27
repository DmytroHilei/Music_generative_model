# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Captions per file of a token store, for text control (context/archive/text_control.md, build step 5).

Per file it reads the label tables of the store (musicar/data/paths.py: data/labels/{source,computed,pseudo}/,
or flat in data/labels/ on rented instances):
  .jsonl         MidiCaps fields + full caption, XMIDI (emotion, genre) labels, GigaMIDI v2 metadata (styles, artist,
                 title; styles -> genre / mood ids through vocab.GIGAMIDI_STYLE)  (tier 1, data_prep/labels/source/build_labels.py);
                 for Aria stores the genre / composer metadata (data_prep/labels/source/aria_labels.py). Artists and composers
                 known to musicar/text/artists.py are named ('a piece by Chopin', "п'єса Шопена", 'у стилі гурту Queen')
  .features.npz  key, onsets/s, register, velocity, length, instruments, drum share    (every file, song_features.py)
  .pseudo.npz    confident predicted mood group / genre (pseudo_labels.py), used only for files >= 20 s that are
                 not drum-only (out-of-distribution files get confident nonsense) and only without true labels
and data/captions/<split>/<store>.uk.fixed.jsonl: Ukrainian translations of the MidiCaps captions (data_prep/captions/fix_uk_captions.py).
With free_share > 0 also data/captions/<split>/<store>.free.jsonl: free-text captions that Haiku / Qwen wrote from the file's
facts (tools/caption_pilot, merged by data_prep/labels/census_captions.py), English + Ukrainian, short / medium /
long. A file that has one draws it with probability free_share (language as below, length uniform), untransposed like
a full MidiCaps caption (they name the key in free text); the other draws are unchanged.

A caption is drawn per window, in Ukrainian with probability uk_share, else in English. A MidiCaps file gives its full
caption (the English original or its Ukrainian translation) 40% of the time; otherwise the file's attributes are
collected as language-neutral ids, a random subset is kept (mood / genre p = 0.8, instruments 0.7, the rest 0.5, at
least one; clashing words such as 'calm' + 'loud' lose one side), and rendered with the hand-written vocabulary of
musicar/text/vocab.py: a noun phrase (adjectives in a fixed order, at most 3, Ukrainian ones agreed with the noun's
gender), the same after a request ('Play ...', 'Зіграй ...' with the accusative), led by the instruments, or tags.
In training the loader transposes windows (aug_transpose): caption_shifted moves the key name with the notes, and a
window that draws a full MidiCaps caption (key and chords in free text) is not transposed.
Every source above describes the whole file, while a training window can be a small part of it. With the loader's
caption_window, caption_shifted gets the window's notes and the caption claims nothing they contradict (_fit_window,
_text_fits): instruments, pace, dynamics and register come from the window; the key stays the file's, unless the window is
clearly in another one; full and free-text captions are used only when the window has the instruments they name.

    python -m musicar.text.captions gigamidi_replay_train --n 40 --lang uk     # samples for review
"""

import json
import random

import numpy as np

from musicar.data.paths import caption_file, label_file
from musicar.text import artists as A
from musicar.text import vocab as V

NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
# a transposed window's key name (shift_key), spelled as the MidiCaps labels spell keys: C# major, G# minor, flats else
KEY_SPELLING = dict(major=NOTE_NAMES, minor=NOTE_NAMES[:8] + ['G#'] + NOTE_NAMES[9:])
PITCH_CLASS = {**{n: i for i, n in enumerate(NOTE_NAMES)}, 'Db': 1, 'D#': 3, 'Gb': 6, 'G#': 8, 'A#': 10}
MIDICAPS_FULL = 0.4
FREE_LENGTHS = ('short', 'medium', 'long')  # the free-text captions' lengths (data/captions/<split>/<store>.free.jsonl)
UK_SHARE = 0.3
# caption_window: from this share of the file's notes on, a window counts as the whole file (its captions stay as they are)
WHOLE_FILE = 0.9
# ... and a full MidiCaps caption that fits the window is taken this often (MIDICAPS_FULL for whole files): about half of them
# fit, so the share of windows with one stays as without caption_window (~15% on held-out GigaMIDI windows of 512 notes)
MIDICAPS_FULL_WINDOW = 0.85
P_ATTR = dict(mood=0.8, genre=0.8, drums=1.0, ballad=1.0, instruments=0.7, use=0.6, solo=1.0,
              no_drums=0.4)  # other attributes: 0.5
NOT_ALONE = {'ballad', 'solo'}  # don't count as the one kept attribute: 'ballad' only sets the noun, 'solo' needs
                                # the instrument
FULL_LIST = 0.8   # files with <= 3 instruments: all of them named
RARE_NAMES = 5     # caption_rare: at most this many instruments in a template
KEEP_DRUMS = 0.7  # more than 3: drums kept in the named subset
MAX_ADJ = 3
PSEUDO_MIN_SECONDS = 20.0
DRUM_ONLY = 0.9
# feature quantiles of the local GigaMIDI stores (2026-10-17): onsets/s 20 / 80%, mean pitch of pitched files 20 / 80%,
# velocity bin 20 / 80%, length; key names only above the median key margin
OPS_Q = (3.24, 7.75)
PITCH_Q = (49.0, 68.1)
VEL_Q = (19.3, 23.8)
SECONDS_Q = (20.0, 180.0)
# length words 'v2': every file gets one of five buckets (short < 30 s, about a minute < 90 s, a few minutes < 4 min,
# long < 8 min, very long) instead of 'short' / 'long' only at the extremes (SECONDS_Q)
LENGTH_V2_Q = (30.0, 90.0, 240.0, 480.0)
LENGTH_WORDS = ('v1', 'v2')
KEY_CONF_MEDIAN = 0.072
UK_VOWELS = set('аеєиіїоуюя')
# section captions: what can change inside a piece, read from the section's own notes (the file caption keeps mood,
# genre, key, length); per attribute the chance of naming it
SECTION_P = dict(instruments=0.7, pace=0.6, dynamics=0.6, register=0.5, drums=1.0, solo=1.0, no_drums=0.5, rhythm=0.6,
                 texture=0.6)
# section attributes 'v2' (loader section_attrs, train.py --section_attrs; text_control.md B3 / B5): section-level
# thresholds (20 / 80% of 256-note sections of the replay store, report 2026-10-20: onsets/s 4.17 / 8.88, velocity bin
# 18.25 / 25.0, mean pitch 54.2 / 64.2) so 'loud' is the loudest fifth of sections, not of files; pace split into
# 'rhythm' (onsets/s, words without 'dense') and 'texture' (pitched notes per pitched onset, 2.0 / 5.2 on 17.7k
# sections, Spearman -0.06 with onsets/s): 'busy' no longer has to stand for stacked chords
SECTION_Q_V2 = dict(rhythm=(4.17, 8.88), dynamics=(18.25, 25.0), register=(54.2, 64.2), texture=(2.0, 5.2))
SECTION_ATTRS = ('v1', 'v2')
HOLD_CALM_NPS = 25.0  # hold_caption: no 'busy' / 'dense' above this many notes/s (real band songs ~5-15)
LEVEL_KEYS = ('pace', 'dynamics', 'register', 'rhythm', 'texture')
# change-aware section captions (section_caption prev=, loader section_style 'change'): what changed vs the previous
# section is always named (entering instruments first, at most CHANGE_INSTRUMENTS), the rest subsampled with these
# chances (register is rare: ~7% of sections each way); the tags form also names the drum noun and the register
SECTION_P_CHANGE = dict(SECTION_P, register=0.8)
CHANGE_INSTRUMENTS = 2
REGISTER_TAG = {'low': ('low register', 'низький регістр'), 'high': ('high register', 'високий регістр')}
DT = 0.02  # seconds per time bin
DRUM_PROGRAM = 128


def instrument_name(program):
    """GM program (128 = drums) -> its common English name ('Lead 1 (square)' -> 'synth lead')."""
    return V.INSTRUMENT[V.GM_TO_ID[int(program)]][0][0]


def _level(x, q):
    return 'low' if x < q[0] else 'high' if x > q[1] else None


def length_v2(seconds):
    """(bucket of vocab.LENGTH_V2, whole minutes) of a file length in seconds (length words 'v2')."""
    names = ('short', 'minute', 'few', 'long', 'very_long')
    return names[sum(seconds >= q for q in LENGTH_V2_Q)], max(1, round(seconds / 60))


def _join(items, last=' and '):
    items = list(items)
    return items[0] if len(items) == 1 else ', '.join(items[:-1]) + last + items[-1]


def _article(word):
    w = word.lstrip("'").lower()
    vowel = w[:1] in 'aeiou' and not w.startswith(('eu', 'uni', 'use', 'one')) or w.startswith(('8', '11', '18'))
    return 'an' if vowel else 'a'


def _uk_acc(phrase):
    """Feminine nominative -> accusative on the last word: сумна -> сумну, літня -> літню."""
    head, _, last = phrase.rpartition(' ')
    last = last[:-1] + 'у' if last.endswith('а') else last[:-1] + 'ю' if last.endswith('я') else last
    return f'{head} {last}' if head else last


def _uk_z(word):
    """з / зі before an instrumental: зі скрипкою, з фортепіано."""
    w = word.lower()
    return 'зі' if w[:1] in 'зсцчшщж' and len(w) > 1 and w[1] not in UK_VOWELS else 'з'


def _dedupe(words):
    seen, out = set(), []
    for w in words:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def gigamidi_ids(gm):
    """GigaMIDI metadata of a file ({'styles': [...], 'artist': ...}) -> {'genre' / 'mood' / 'use': ids}. An era
    (Baroque, ...) replaces 'classical'; eras and decades come first ("a Baroque piece", "a '70s rock song")."""
    ids = [i for s in gm.get('styles', ()) for i in V.GIGAMIDI_STYLE.get(s, ())]
    ids = _dedupe(ids + V.GIGAMIDI_ARTIST.get(str(gm.get('artist') or '').lower(), []))
    if set(ids) & V.ERAS:
        ids = [i for i in ids if i != 'classical']
    out = {}
    for i in sorted(ids, key=lambda i: i not in V.ERAS | V.DECADES):
        kind = 'genre' if i in V.GENRE else V.MOOD[i].get('kind', 'mood')
        out.setdefault(kind, []).append(i)
    return out


def shift_key(key, shift):
    """(tonic, mode) of a key moved by shift semitones, spelled as in KEY_SPELLING; unchanged when shift is a
    multiple of 12."""
    tonic, mode = key
    if shift % 12 == 0:
        return key
    return KEY_SPELLING[mode][(PITCH_CLASS[tonic] + shift) % 12], mode


class StoreCaptions:
    """Captions of the files of one token store (file index = position in the store). Missing label files -> every
    caption is ''. labeled(i): the file has MidiCaps or XMIDI labels or a mapped GigaMIDI style (tier 1)."""

    def __init__(self, store_name, labels_dir='data/labels', uk_share=UK_SHARE, captions_dir='data/captions',
                 length_words='v1', free_share=0.0, rare=False):
        def lab(suffix):
            return label_file(store_name, suffix, labels_dir)
        self.name = store_name
        self.uk_share = uk_share
        self.free_share = free_share
        self.free = {}  # file -> {'en': {short, medium, long}, 'uk': {...}}
        free = caption_file(store_name, 'free', captions_dir)
        if free_share > 0 and free.exists():
            for line in free.read_text().splitlines():
                row = json.loads(line)
                self.free[row['file']] = {lang: row[lang] for lang in ('en', 'uk')}
        assert length_words in LENGTH_WORDS, length_words
        self.length_words = length_words
        self.labels = {}
        if lab('.jsonl').exists():
            for line in lab('.jsonl').read_text().splitlines():
                row = json.loads(line)
                self.labels[row['file']] = row
        self.gm_ids = {i: ids for i, row in self.labels.items()
                       if 'gigamidi' in row and (ids := gigamidi_ids(row['gigamidi']))}
        self.artist = {}  # file -> artists.ARTISTS id
        for i, row in self.labels.items():
            if 'aria' in row:
                artist = A.resolve(row['aria'].get('composer'), 'aria')
            else:
                artist = A.resolve((row.get('gigamidi') or {}).get('artist'))
            if artist:
                self.artist[i] = artist
        self.uk_full = {}
        uk = caption_file(store_name, 'uk.fixed', captions_dir)
        if uk.exists():
            for line in uk.read_text().splitlines():
                row = json.loads(line)
                self.uk_full[row['file']] = row['uk']
        self.features = dict(np.load(lab('.features.npz'))) if lab('.features.npz').exists() else None
        self.pseudo, self.pseudo_classes = None, {}
        if lab('.pseudo.npz').exists():
            self.pseudo = dict(np.load(lab('.pseudo.npz')))
            meta = json.loads(lab('.pseudo.json').read_text())
            self.pseudo_classes = {t: v['classes'] for t, v in meta['tasks'].items()}
        self.instruments = None
        if self.features is not None:
            bits = np.unpackbits(self.features['programs'], axis=1, bitorder='little')[:, :129].astype(bool)
            self.instruments = bits
        # rare (training, loader caption_rare): templates name the less common instruments first, up to RARE_NAMES of them
        self.rare = None
        if rare and self.instruments is not None:
            share = {}
            for p in range(129):
                share[V.GM_TO_ID[p]] = share.get(V.GM_TO_ID[p], 0.0) + float(self.instruments[:, p].mean())
            self.rare = {k: max(v, 1e-4) ** -0.5 for k, v in share.items()}

    def genre_mood(self, i):
        """(genre ids, mood / use ids) of file i from all its labels (MidiCaps, GigaMIDI styles, Aria genre, XMIDI, the
        pseudo-labels when it has none of those), without the caption draws: what retrieval matches a query against."""
        i = int(i)
        row = self.labels.get(i, {})
        genres, moods = set(), set()
        mc = row.get('midicaps') or {}
        genres |= {g for g in mc.get('genre') or [] if g in V.GENRE}
        moods |= {m for m in mc.get('mood') or [] if m in V.MOOD}
        gm = self.gm_ids.get(i) or {}
        genres |= set(gm.get('genre', []))
        moods |= set(gm.get('mood', [])) | set(gm.get('use', []))
        if (row.get('aria') or {}).get('genre') in V.GENRE:
            genres.add(row['aria']['genre'])
        for emotion, genre in row.get('xmidi') or []:
            moods |= {f'x_{emotion}'} & set(V.MOOD)
            genres |= {genre} & set(V.GENRE)
        if not (genres or moods) and self.pseudo is not None and i < len(self.pseudo['xmidi_mood_keep']):
            if self.pseudo['xmidi_mood_keep'][i]:
                moods |= {'p_' + self.pseudo_classes['xmidi_mood'][int(self.pseudo['xmidi_mood_pred'][i])]} & set(V.MOOD)
            if self.pseudo['midicaps_genre_keep'][i]:
                genres |= {self.pseudo_classes['midicaps_genre'][int(self.pseudo['midicaps_genre_pred'][i])]} & \
                    set(V.GENRE)
        return genres, moods

    def labeled(self, i):
        i = int(i)
        row = self.labels.get(i)
        return bool(row and ('midicaps' in row or 'xmidi' in row or i in self.gm_ids or i in self.artist
                             or (row.get('aria') or {}).get('genre') in V.GENRE))

    def caption(self, i, rng=random, lang=None):
        """A caption for file i, drawn with rng (random.Random or the random module); lang 'en' / 'uk' / None (drawn:
        'uk' with probability uk_share)."""
        return self.caption_shifted(i, 0, rng, lang)[0]

    def caption_shifted(self, i, shift, rng=random, lang=None, window=None):
        """caption() of a window whose notes the loader transposes by shift semitones: the key name moves with them
        (shift_key). The full MidiCaps captions and their Ukrainian translations name the key and the chords in free
        text, so a window that draws one is not transposed. Returns (caption, the shift to apply). Draws the same
        random numbers as caption() for any shift.
        window: (tokens (n, 4), programs (n,), share of the file's notes) of the window before the transposition: the
        caption then fits those notes (loader caption_window): a full caption or a short / medium free text only when
        _text_fits, a long free text never (it tells the whole piece), attributes through _fit_window. None, or a
        window of >= WHOLE_FILE of the file: the file's caption."""
        i = int(i)
        if window is not None and (window[2] >= WHOLE_FILE or not len(window[0])):
            window = None
        lang = lang or ('uk' if rng.random() < self.uk_share else 'en')
        free = self.free.get(i)
        if free and rng.random() < self.free_share:
            if window is None:
                return free[lang][rng.choice(FREE_LENGTHS)], 0
            fits = [t for t in (free[lang][n] for n in FREE_LENGTHS[:2]) if _text_fits(t, window)]
            if fits:
                return rng.choice(fits), 0
        row = self.labels.get(i, {})
        mc = row.get('midicaps')
        full = (mc or {}).get('caption') if lang == 'en' else self.uk_full.get(i)
        if full and rng.random() < (MIDICAPS_FULL if window is None else MIDICAPS_FULL_WINDOW) \
                and (window is None or _text_fits(full, window)):
            return full, 0
        attrs = self._attributes(i, row, rng)
        if window is not None:
            attrs = _fit_window(attrs, window, rng, self.rare)
        if lang == 'uk' and 'artist' in attrs and not A.named_in_uk(attrs['artist']):
            del attrs['artist']  # English-only name
        if not attrs:
            return '', shift
        if 'key' in attrs:
            attrs['key'] = shift_key(attrs['key'], shift)
        keep = {k: v for k, v in attrs.items() if rng.random() < P_ATTR.get(k, 0.5)}
        if not set(keep) - NOT_ALONE:
            k = rng.choice([k for k in attrs if k not in NOT_ALONE] or list(attrs))
            keep[k] = attrs[k]
        _resolve_clashes(keep)
        return (render_en(keep, rng) if lang == 'en' else render_uk(keep, rng)), shift

    # ---------------------------------------------------------------- attributes (language-neutral ids)

    def _attributes(self, i, row, rng):
        a = {}
        f = self.features
        drum_only = f is not None and f['drums'][i] >= DRUM_ONLY
        mc, xm = row.get('midicaps'), row.get('xmidi')
        if mc:
            tags = [m for m in (mc.get('mood') or []) if m in V.MOOD or m in ('slow', 'ballad')]
            if 'ballad' in tags:
                a['ballad'] = True
            if 'slow' in tags and not mc.get('tempo_word'):
                a['tempo'] = ('slow', None, None)
            feel = [m for m in tags if m in V.MOOD and V.MOOD[m].get('kind') != 'use']
            use = [m for m in tags if m in V.MOOD and V.MOOD[m].get('kind') == 'use']
            if feel:
                a['mood'] = rng.sample(feel, min(len(feel), rng.choice([1, 1, 2])))
            if use:
                a['use'] = [rng.choice(use)]
            genres = [g for g in (mc.get('genre') or []) if g in V.GENRE]
            if genres:
                a['genre'] = genres[:rng.choice([1, 1, 2])]
            if mc.get('tempo_word') in V.TEMPO_WORD:
                cls, italian = V.TEMPO_WORD[mc['tempo_word']]
                a['tempo'] = (cls, italian, mc.get('tempo'))
            key = str(mc.get('key') or '').split()
            if len(key) == 2 and key[0] in V.KEY_UK and key[1] in V.MODE_UK:
                a['key'] = tuple(key)
            if mc.get('time_signature') in V.TIME_SIGNATURES:
                a['time_sig'] = mc['time_signature']
            names = _dedupe(V.MIDICAPS_INSTRUMENT.get(n.lower(), n.lower()) for n in mc.get('instrument_summary') or [])
            names = [n for n in names if n in V.INSTRUMENT]
            if names:
                a['instruments'] = rng.sample(names, min(len(names), rng.randint(1, 3)))
        gm = self.gm_ids.get(i)
        if gm:  # site / Musicmap genres replace MidiCaps' tagger genres; moods only where MidiCaps has none
            if gm.get('genre'):
                g = gm['genre']
                a['genre'] = [g[j] for j in sorted(rng.sample(range(len(g)), min(len(g), rng.choice([1, 1, 2]))))]
            for kind in ('mood', 'use'):
                if gm.get(kind) and kind not in a:
                    a[kind] = [rng.choice(gm[kind])]
        aria_genre = (row.get('aria') or {}).get('genre')
        if aria_genre in V.GENRE:
            a['genre'] = [aria_genre]
        if i in self.artist:
            a['artist'] = self.artist[i]
        if xm:
            emotion, genre = rng.choice(xm)
            a['mood'] = [f'x_{emotion}']
            if genre in V.GENRE:
                a['genre'] = [genre]
        if f is None:
            return a
        if drum_only:
            a['drums'] = True
            a.pop('instruments', None)
        else:  # the feature set lists every instrument with >= 2% of the notes, so leaving one out means something
            ids = _dedupe(V.GM_TO_ID[p] for p in np.flatnonzero(self.instruments[i]))
            if ids:
                if self.rare:
                    a['instruments'] = _name_rare(ids, self.rare, rng)
                elif len(ids) <= 3 and rng.random() < FULL_LIST:
                    a['instruments'] = rng.sample(ids, len(ids))
                else:
                    pick = rng.sample(ids, min(len(ids), rng.randint(1, 3)))
                    if 'drums' in ids and 'drums' not in pick and rng.random() < KEEP_DRUMS:
                        pick[-1] = 'drums'
                    a['instruments'] = pick
                if len(ids) == 1 and ids[0] != 'drums':
                    a['solo'] = True
                elif 'drums' not in ids:
                    a['no_drums'] = True
        pseudo_ok = (not mc and not xm and not gm and aria_genre not in V.GENRE and self.pseudo is not None
                     and not drum_only
                     and f['seconds'][i] >= PSEUDO_MIN_SECONDS)
        if pseudo_ok:
            if self.pseudo['xmidi_mood_keep'][i]:
                a['mood'] = ['p_' + self.pseudo_classes['xmidi_mood'][int(self.pseudo['xmidi_mood_pred'][i])]]
            if self.pseudo['midicaps_genre_keep'][i]:
                g = self.pseudo_classes['midicaps_genre'][int(self.pseudo['midicaps_genre_pred'][i])]
                if g in V.GENRE:
                    a['genre'] = [g]
        levels = [('pace', f['ops'][i], OPS_Q), ('dynamics', f['vel_mean'][i], VEL_Q)]
        if self.length_words == 'v1':
            levels.append(('length', f['seconds'][i], SECONDS_Q))
        for name, value, q in levels:
            level = _level(value, q)
            if level and not (name == 'pace' and 'tempo' in a):  # MidiCaps' own tempo word already says it
                a[name] = level
        if self.length_words == 'v2':
            a['length'] = length_v2(float(f['seconds'][i]))
        if not drum_only:
            level = _level(f['pitch_mean'][i], PITCH_Q)
            if level:
                a['register'] = level
            key = int(f['key'][i])
            if 'key' not in a and key >= 0 and f['key_conf'][i] >= KEY_CONF_MEDIAN:
                a['key'] = (NOTE_NAMES[key % 12], 'minor' if key >= 12 else 'major')
        return a


def _window_key(window):
    """The key (tonic pitch class, 'major' / 'minor') the window's pitched notes point to, None when unsure."""
    from musicar.data.features import key_estimate  # features imports the loader, which imports this module
    tok, prog = window[:2]
    pitched = prog != DRUM_PROGRAM
    if not pitched.any():
        return None
    key, conf = key_estimate(tok[pitched, 0], tok[pitched, 2].astype(np.float64))
    return (key % 12, 'minor' if key >= 12 else 'major') if key >= 0 and conf >= KEY_CONF_MEDIAN else None


def _keys_clash(a, b):
    """Two keys (tonic pitch class, mode) that are neither the same nor neighbours. Neighbours = a fifth up or down, the
    relative or the parallel key: the estimate mixes those up, so they don't count as a contradiction."""
    if a is None or b is None or a == b or a[0] == b[0]:
        return False
    step = (b[0] - a[0]) % 12
    return step not in ((5, 7) if a[1] == b[1] else (9,) if a[1] == 'major' else (3,))


def _text_fits(text, window):
    """Whether a free-text caption of the file also holds for the window: every instrument it names plays there (>= 4
    notes), it doesn't deny drums that do, and its key is not clearly another one than the window's."""
    from musicar.generation.caption_match import parse_caption  # imports this module
    counts = np.bincount(window[1], minlength=129)
    present = set(np.flatnonzero(counts >= 4).tolist())
    wants = parse_caption(text)
    if any(not programs & present for _, programs in wants['instruments']) or \
            wants['drums'] and DRUM_PROGRAM not in present or wants['no_drums'] and DRUM_PROGRAM in present:
        return False
    key = wants['key']
    return key is None or key[0] is None or not _keys_clash(key, _window_key(window))


def _name_rare(ids, weight, rng):
    """The instruments a template names out of a file's or window's (loader caption_rare): all of them with FULL_LIST when there are
    at most RARE_NAMES, else 1 .. RARE_NAMES, drawn without replacement by weight (rarer = likelier), in random order."""
    k = len(ids) if len(ids) <= RARE_NAMES and rng.random() < FULL_LIST else min(len(ids), rng.randint(1, RARE_NAMES))
    pick = sorted(ids, key=lambda i: -(rng.random() ** (1 / weight.get(i, 1.0))))[:k]
    return rng.sample(pick, k)


def _fit_window(a, window, rng, rare=None):
    """The attributes `a` of a file (StoreCaptions._attributes) made to fit a window of it: instruments, pace, dynamics
    and register are read from the window's notes (section_attributes, the file captions' thresholds); 'solo' and 'without
    drums' stay only when both the file and the window are so (the piece goes on after the window); the key is dropped
    when the window is clearly in another one. Mood, genre, use, artist, tempo, time signature and length stay."""
    own = section_attributes(window[0], window[1])
    out = {k: v for k, v in a.items()
           if k not in ('instruments', 'solo', 'no_drums', 'drums', 'pace', 'dynamics', 'register', 'key')}
    if own.get('dynamics'):
        out['dynamics'] = own['dynamics']
    if own.get('pace') and 'tempo' not in out:  # as for files: the tempo word already says it
        out['pace'] = own['pace']
    if own.get('drums'):
        return {**out, 'drums': True}
    ids = own.get('instruments')
    if ids:
        if rare:
            out['instruments'] = _name_rare(ids, rare, rng)
        elif len(ids) <= 3 and rng.random() < FULL_LIST:
            out['instruments'] = rng.sample(ids, len(ids))
        else:
            pick = rng.sample(ids, min(len(ids), rng.randint(1, 3)))
            if 'drums' in ids and 'drums' not in pick and rng.random() < KEEP_DRUMS:
                pick[-1] = 'drums'
            out['instruments'] = pick
        if own.get('solo') and a.get('solo'):
            out['solo'] = True
        elif 'drums' not in ids and (a.get('no_drums') or a.get('solo')):
            out['no_drums'] = True
    if own.get('register'):
        out['register'] = own['register']
    if 'key' in a and not _keys_clash((PITCH_CLASS[a['key'][0]], a['key'][1]), _window_key(window)):
        out['key'] = a['key']
    return out


def section_attributes(tok, prog, version='v1'):
    """Language-neutral attribute ids of a stretch of notes from the notes themselves (tok (n, 4) pitch, velocity,
    duration, delta_time bins; prog (n,) GM programs, 128 = drums), with the file caption's thresholds: pace from
    onsets/s, dynamics from the mean velocity bin, register from the mean pitch of pitched notes, the instruments with
    >= 2% of the notes (at least 4), drums-only / solo / without drums. {} for no notes.
    version 'v2': section-level thresholds (SECTION_Q_V2), 'rhythm' instead of 'pace', and 'texture' (pitched notes
    per pitched onset, with >= 8 pitched notes)."""
    assert version in SECTION_ATTRS, version
    q = SECTION_Q_V2 if version == 'v2' else dict(pace=OPS_Q, dynamics=VEL_Q, register=PITCH_Q)
    n = len(tok)
    if n == 0:
        return {}
    pitch, vel, dt = tok[:, 0], tok[:, 1], tok[:, 3]
    a = {}
    drums = prog == DRUM_PROGRAM
    if drums.mean() >= DRUM_ONLY:
        a['drums'] = True
    else:
        counts = np.bincount(prog, minlength=129)
        present = np.flatnonzero((counts >= 4) & (counts >= 0.02 * n))
        ids = _dedupe(V.GM_TO_ID[int(p)] for p in present)
        if ids:
            a['instruments'] = ids
            if len(ids) == 1 and ids[0] != 'drums':
                a['solo'] = True
            elif 'drums' not in ids:
                a['no_drums'] = True
        level = _level(float(pitch[~drums].mean()), q['register'])
        if level:
            a['register'] = level
    seconds = max(float(dt[1:].sum()) * DT, 0.5)
    pace = 'rhythm' if version == 'v2' else 'pace'
    for name, value in ((pace, float((dt[1:] > 0).sum()) / seconds), ('dynamics', float(vel.mean()))):
        level = _level(value, q[name])
        if level:
            a[name] = level
    if version == 'v2' and (~drums).sum() >= 8:
        onsets = np.cumsum(dt)[~drums]
        level = _level(len(onsets) / len(np.unique(onsets)), q['texture'])
        if level:
            a['texture'] = level
    return a


def _drums_state(a):
    """'only' / 'without' / 'with' drums of section_attributes a."""
    return 'only' if a.get('drums') else 'without' if a.get('no_drums') or a.get('solo') else 'with'


def section_change(a, b):
    """How much a section differs from the one before it (section_attributes dicts a, b): one point each for another
    dynamics / pace / register level, another drums state (drums only / with drums / without), and instrument sets
    that differ by >= 2 instruments (one instrument near the 2% threshold flips often). 0 when b has no notes."""
    if not b:
        return 0
    score = sum(a.get(k) != b.get(k) for k in LEVEL_KEYS) + (_drums_state(a) != _drums_state(b))
    return score + (len(set(a.get('instruments', ())) ^ set(b.get('instruments', ()))) >= 2)


def section_changed(prev, new):
    """What section `new` has that the one before it (`prev`; section_attributes dicts) didn't, as far as there are
    words for it: pace / dynamics / register at a named level (low / high) other than before, 'drums' (now drums only),
    'no_drums' or 'solo' (the drums stopped), 'instruments': those that entered (drums first, at most
    CHANGE_INSTRUMENTS). A change to the middle level or an instrument that left can't be named."""
    out = {}
    if not new:
        return out
    for k in LEVEL_KEYS:
        if new.get(k) and new.get(k) != prev.get(k):
            out[k] = new[k]
    if new.get('drums') and not prev.get('drums'):
        out['drums'] = True
    elif _drums_state(new) == 'without' and _drums_state(prev) != 'without':
        out['no_drums' if new.get('no_drums') else 'solo'] = True
    entered = sorted((i for i in new.get('instruments', ()) if i not in prev.get('instruments', ())),
                     key=lambda i: i != 'drums')
    if entered:
        out['instruments'] = entered[:CHANGE_INSTRUMENTS]
    return out


def section_caption(tok, prog, rng=random, uk_share=UK_SHARE, lang=None, prev=None, version='v1'):
    """A caption of a section from its own notes (section_attributes): a random subset (SECTION_P, at least one;
    instrument lists of <= 3 named whole with FULL_LIST, else 1-3 of them) rendered like the file captions. '' when
    nothing describes it. prev: the section_attributes of the section before (loader section_style 'change'): what
    changed (section_changed) is always named, see _change_caption; None = the plain caption. version: of
    section_attributes (prev must be of the same version)."""
    attrs = section_attributes(tok, prog, version)
    if not attrs:
        return ''
    if prev is not None:
        return _change_caption(attrs, section_changed(prev, attrs), rng, uk_share, lang)
    lang = lang or ('uk' if rng.random() < uk_share else 'en')
    ids = attrs.get('instruments')
    if ids and not (len(ids) <= 3 and rng.random() < FULL_LIST):
        attrs['instruments'] = rng.sample(ids, min(len(ids), rng.randint(1, 3)))
    elif ids:
        attrs['instruments'] = rng.sample(ids, len(ids))
    keep = {k: v for k, v in attrs.items() if rng.random() < SECTION_P.get(k, 0.5)}
    if not keep:
        k = rng.choice(list(attrs))
        keep[k] = attrs[k]
    if keep.get('solo') and 'instruments' not in keep:
        keep['instruments'] = attrs['instruments']
    return render_en(keep, rng) if lang == 'en' else render_uk(keep, rng)


def hold_caption(tok, prog, version='v2', calm_above=HOLD_CALM_NPS):
    """An English section caption of a stretch of notes with every attribute section_attributes finds, worded the
    same way every time: generation's style hold (sampling.generate hold), where the opening's description is the
    section caption of the rest of the piece. More than 3 instruments: the 3 with the most notes. Above calm_above
    notes/s the high rhythm / texture words ('busy', 'dense') are left out: held, they pushed an already dense opening
    into a runaway (2026-10-28, 1 of 6 pieces at 40-50 notes/s to the end). '' for no notes."""
    attrs = section_attributes(tok, prog, version)
    if len(tok) and len(tok) / max(float(tok[1:, 3].sum()) * DT, 0.5) > calm_above:
        for k in ('rhythm', 'pace', 'texture'):
            if attrs.get(k) == 'high':
                attrs.pop(k)
    ids = attrs.get('instruments')
    if ids and len(ids) > 3:
        counts = {}
        for p in prog.tolist():
            i = V.GM_TO_ID[int(p)]
            if i in ids:
                counts[i] = counts.get(i, 0) + 1
        attrs['instruments'] = sorted(ids, key=lambda i: -counts.get(i, 0))[:3]
    return render_en(attrs, random.Random(0), tags_all=True) if attrs else ''


def _change_caption(attrs, changed, rng, uk_share, lang):
    """section_caption with what changed (section_changed) always kept: entering instruments lead the named ones (a
    list of at most 3 unless more entered), the other attributes subsampled with SECTION_P_CHANGE; the tags form names
    the drum noun and the register too."""
    lang = lang or ('uk' if rng.random() < uk_share else 'en')
    ids = attrs.get('instruments')
    if ids:
        named = rng.sample(ids, len(ids)) if len(ids) <= 3 and rng.random() < FULL_LIST else \
            rng.sample(ids, min(len(ids), rng.randint(1, 3)))
        new = changed.get('instruments', [])
        attrs['instruments'] = (new + [i for i in named if i not in new])[:max(3, len(new))]
    keep = {k: v for k, v in attrs.items() if k in changed or rng.random() < SECTION_P_CHANGE.get(k, 0.5)}
    if not keep:
        k = rng.choice(list(attrs))
        keep[k] = attrs[k]
    if keep.get('solo') and 'instruments' not in keep:
        keep['instruments'] = attrs['instruments']
    return render_en(keep, rng, tags_all=True) if lang == 'en' else render_uk(keep, rng, tags_all=True)


def _resolve_clashes(a):
    """Drop the loudness / density / pace word that contradicts the mood or the tempo ('calm' + 'loud', 'lazy' +
    'busy', 'slow' + 'busy')."""
    moods = set(a.get('mood', [])) | set(a.get('use', []))
    tempo = a.get('tempo', (None,))[0]
    calm = bool(moods & V.CALM_MOODS) or tempo == 'slow'
    energetic = bool(moods & V.ENERGETIC_MOODS) or tempo in ('fast', 'very fast')
    if calm and a.get('dynamics') == 'high' or energetic and a.get('dynamics') == 'low':
        a.pop('dynamics')
    if calm and a.get('pace') == 'high' or energetic and a.get('pace') == 'low':
        a.pop('pace')


# ---------------------------------------------------------------- English

def render_en(a, rng, tags_all=False):
    """tags_all (change-aware section captions): the tags form also names the drum noun and the register."""
    if a.get('drums'):
        noun = rng.choice(V.DRUM_NOUNS_EN)
    elif a.get('ballad'):
        noun = 'ballad'
    else:  # no 'music' next to a length word: 'short music' reads oddly
        noun = 'music' if rng.random() < 0.15 and 'length' not in a else rng.choice(V.NOUNS_EN)
    adjs, post = [], []
    feel = []  # mood words that may move into 'that feels ...'
    if 'length' in a:
        if isinstance(a['length'], tuple):  # length words v2: (bucket, minutes)
            e = V.LENGTH_V2[a['length'][0]]
            if e['en'] and rng.random() < 0.5:
                adjs.append(rng.choice(e['en']))
            else:
                post.append(rng.choice(e['en_post']).format(m=a['length'][1]))
        else:
            adjs.append(rng.choice(V.LENGTH[a['length']]['en']))
    for m in a.get('mood', []) + a.get('use', []):
        e = V.MOOD[m]
        if e.get('en') and not (e.get('en_post') and rng.random() < 0.4):
            word = rng.choice(e['en'])
            adjs.append(word)
            if e.get('kind') != 'use':
                feel.append(word)
        elif e.get('en_post'):
            post.append(rng.choice(e['en_post']))
    for name, table in (('dynamics', V.DYNAMICS), ('pace', V.PACE), ('rhythm', V.RHYTHM)):
        if name in a:
            adjs.append(rng.choice(table[a[name]]['en']))
    if 'texture' in a:  # section attributes v2: an adjective or 'with a chordal texture'
        e = V.TEXTURE[a['texture']]
        adjs.append(rng.choice(e['en'])) if rng.random() < 0.5 else post.append(rng.choice(e['en_post']))
    if 'tempo' in a:
        cls, italian, bpm = a['tempo']
        if bpm and rng.random() < 0.3:
            post.append(f'at {int(bpm)} BPM')
        elif italian and rng.random() < 0.4:
            post.append(f'at {_article(italian)} {italian} tempo')
        elif rng.random() < 0.6:
            adjs.append(rng.choice(V.TEMPO[cls]['en']))
        else:
            post.append(V.TEMPO[cls]['en_post'][0])
    if 'register' in a:
        if rng.random() < 0.4:
            adjs.append(rng.choice(V.REGISTER[a['register']]['en']))
        else:
            post.append(V.REGISTER[a['register']]['en_post'][0])
    adjs = _dedupe(adjs)[:MAX_ADJ]
    feel = [w for w in feel if w in adjs]
    genres = _dedupe(rng.choice(V.GENRE[g]['en']) for g in a.get('genre', []))
    era = set(a.get('genre', [])) & (V.ERAS | V.DECADES)  # "a '70s rock song", not "a '70s and rock song"
    genre = ' '.join(genres) if len(genres) < 2 or rng.random() < 0.5 or era else ' and '.join(genres)
    instruments = [rng.choice(V.INSTRUMENT[i][0]) for i in a.get('instruments', [])]
    solo = a.get('solo') and len(instruments) == 1
    artist = []
    if 'artist' in a:  # "a piece by Chopin", "in the style of the Beatles"
        artist = [rng.choice(A.ARTISTS[a['artist']]['en'])]
        post.append(rng.choice([f'by {artist[0]}', f'in the style of {artist[0]}']))
    if a.get('no_drums'):
        post.append(rng.choice(['without drums', 'with no drums']))
    if 'time_sig' in a:
        post.append(f"in {a['time_sig']} time")
    rng.shuffle(post)
    if 'key' in a:  # last: ', D minor' reads as an afterthought
        tonic, mode = a['key']
        key = f'{tonic} {mode}'
        post.append(rng.choice([f'in a {mode} key'] if rng.random() < 0.25 else
                               [f'in {key}', f'in the key of {key}', f', {key}']))

    tags = adjs + genres + artist + ([f'solo {instruments[0]}'] if solo else instruments) \
        + (['no drums'] if a.get('no_drums') else []) + ([f'{a["key"][0]} {a["key"][1]}'] if 'key' in a else [])
    if 'tempo' in a and a['tempo'][1] and not any(t in V.TEMPO[a['tempo'][0]]['en'] for t in tags):
        tags.append(a['tempo'][1])
    if 'texture' in a and not any(w in tags for w in V.TEXTURE[a['texture']]['en']):
        tags.append(V.TEXTURE[a['texture']]['tag'][0])
    if isinstance(a.get('length'), tuple) and not any(w in tags for w in V.LENGTH_V2[a['length'][0]]['en']):
        tags.append(V.LENGTH_V2[a['length'][0]]['tag'][0])
    if tags_all:  # no draws here: the plain captions keep their random sequence
        tags = ([noun] if a.get('drums') else []) + tags
        if 'register' in a and not any(w in tags for w in V.REGISTER[a['register']]['en']):
            tags.append(REGISTER_TAG[a['register']][0])
    form = rng.random()
    if form < 0.2 and len(_dedupe(tags)) > 1:  # tags: "sad, jazz, piano, D minor"
        return _finish_en(', '.join(_dedupe(tags)), rng)
    relative = ''
    if feel and rng.random() < 0.15:  # "a jazz piece that feels sad"
        word = feel[-1]
        adjs.remove(word)
        relative = rng.choice([f' that feels {word}', f' with a {word} mood', f' with a {word} feel'])
    head = ' '.join(w for w in adjs + [genre, noun] if w)
    np_ = head if noun == 'music' else f'{_article(head)} {head}'
    if solo and rng.random() < 0.5:  # "a sad solo piano piece"
        head = ' '.join(w for w in adjs + [genre, 'solo', instruments[0], noun] if w)
        np_ = f'{_article(head)} {head}'
        instruments = []
    elif solo:
        instruments = [f'solo {instruments[0]}']
    if instruments and form < 0.35:  # "piano and bass playing a sad jazz piece"
        text = f'{_join(instruments)} playing {np_}{relative}' + ''.join(' ' + p if p[0] != ',' else p for p in post)
        return _finish_en(text, rng)
    if instruments:
        prep = rng.choice(['with', 'featuring', 'for'])
        np_ += f' {prep} {_join(instruments)}'
    text = np_ + relative + ''.join(' ' + p if p[0] != ',' else p for p in post)
    if rng.random() < 0.35:
        return _finish_en(f'{rng.choice(V.REQUEST_EN)} {text}', rng, capital=False)
    return _finish_en(text, rng)


def _finish_en(text, rng, capital=None):
    if capital is None:
        capital = rng.random() < 0.5
    if capital:
        text = text[0].upper() + text[1:]
    return text + ('.' if rng.random() < 0.2 else '')


# ---------------------------------------------------------------- Ukrainian

def render_uk(a, rng, tags_all=False):
    """tags_all (change-aware section captions): the tags form also names the drum noun and the register."""
    if a.get('drums'):
        nom, acc, gender = rng.choice(V.DRUM_NOUNS_UK)
    elif a.get('ballad'):
        nom, acc, gender = 'балада', 'баладу', 'f'
    else:  # no 'музика' next to a length word
        nom, acc, gender = V.MUSIC_UK if rng.random() < 0.15 and 'length' not in a else rng.choice(V.NOUNS_UK)
    fem = gender == 'f'
    adjs, post, tags = [], [], []  # adjs: (m, f) pairs

    if 'length' in a:
        if isinstance(a['length'], tuple):  # length words v2: (bucket, minutes)
            e = V.LENGTH_V2[a['length'][0]]
            if e['uk'] and rng.random() < 0.5:
                adjs.append(rng.choice(e['uk']))
            else:
                post.append(rng.choice(e['uk_post']).format(m=a['length'][1]))
        else:
            adjs.append(rng.choice(V.LENGTH[a['length']]['uk']))
    for m in a.get('mood', []) + a.get('use', []):
        e = V.MOOD[m]
        if e.get('uk') and not (e.get('uk_post') and rng.random() < 0.4):
            adjs.append(rng.choice(e['uk']))
        elif e.get('uk_post'):
            post.append(rng.choice(e['uk_post']))
    for name, table in (('dynamics', V.DYNAMICS), ('pace', V.PACE), ('rhythm', V.RHYTHM)):
        if name in a:
            adjs.append(rng.choice(table[a[name]]['uk']))
    if 'texture' in a:
        e = V.TEXTURE[a['texture']]
        adjs.append(rng.choice(e['uk'])) if rng.random() < 0.5 else post.append(rng.choice(e['uk_post']))
        tags.append(e['tag'][1])
    if 'tempo' in a:
        cls, italian, bpm = a['tempo']
        t = V.TEMPO[cls]
        if bpm and rng.random() < 0.3:
            post.append(f'у темпі {int(bpm)} ударів на хвилину')
        elif italian and rng.random() < 0.4:
            post.append(f'у темпі {V.ITALIAN_UK[italian]}')
            tags.append(V.ITALIAN_UK[italian])
        elif t['uk'] and rng.random() < 0.6:
            adjs.append(rng.choice(t['uk']))
        else:
            post.append(rng.choice(t['uk_post']))
    if 'register' in a:
        post.append(V.REGISTER[a['register']]['uk_post'][0])
    seen = set()
    adjs = [p for p in adjs if not (p[0] in seen or seen.add(p[0]))][:MAX_ADJ]
    tags = [p[0] for p in adjs] + tags
    if isinstance(a.get('length'), tuple) and not any(p in adjs for p in V.LENGTH_V2[a['length'][0]]['uk']):
        tags.append(V.LENGTH_V2[a['length'][0]]['tag'][1])

    prefix = ''
    if a.get('genre'):
        g = V.GENRE[rng.choice(a['genre'])]
        tags.append(g['uk_tag'])
        if g.get('uk'):
            adjs.append(rng.choice(g['uk']))  # the genre adjective stands next to the noun
        if g.get('prefix'):
            if a.get('drums'):
                post.append(f"у стилі {g['uk_tag']}")
            else:
                prefix = g['prefix'] + '-'
        if g.get('uk_post'):
            post.append(rng.choice(g['uk_post']))
    after_noun = ''  # genitive right after the noun: "п'єса Шопена", "пісня гурту Queen"
    if 'artist' in a:
        e = A.ARTISTS[a['artist']]
        if e['uk']:
            name, gen = rng.choice(e['uk'])
        else:  # a band: the Latin name, not declined
            name = rng.choice(e['en'])
            name = name[0].upper() + name[1:]
            gen = f'гурту {name}' if rng.random() < 0.5 else name
        tags.append(name)
        if rng.random() < 0.5:
            after_noun = gen
        else:
            post.append(f'у стилі {gen}')
    instruments = [rng.choice(V.INSTRUMENT[i][1]) for i in a.get('instruments', [])]
    solo = a.get('solo') and len(instruments) == 1
    tags += [f'{instruments[0][0]} соло'] if solo else [ins[0] for ins in instruments]
    if a.get('no_drums'):
        tags.append('без ударних')
        post.append(rng.choice(['без ударних', 'без барабанів']))
    if 'time_sig' in a:
        post.append(f"у розмірі {a['time_sig']}")
    rng.shuffle(post)
    if 'key' in a:  # last, before ', де грає ...'
        tonic, mode = a['key']
        tonic_uk, (mode_nom, mode_loc) = V.KEY_UK[tonic], V.MODE_UK[mode]
        tags.append(f'{tonic_uk} {mode_nom}')
        post.append(rng.choice([f'у {mode_loc}'] if rng.random() < 0.25 else
                               [f'у тональності {tonic_uk} {mode_nom}', f'у {tonic_uk} {mode_loc}',
                                f', {tonic_uk} {mode_nom}']))

    if tags_all:  # no draws here: the plain captions keep their random sequence
        tags = ([nom] if a.get('drums') else []) + tags + ([REGISTER_TAG[a['register']][1]] if 'register' in a else [])
    form = rng.random()
    if form < 0.2 and len(_dedupe(tags)) > 1:  # tags: "сумний, джаз, фортепіано, ре мінор"
        return _finish_uk(', '.join(_dedupe(tags)), rng)
    request = rng.random() < 0.35
    words = [(_uk_acc(f) if request else f) if fem else m for m, f in adjs]
    head = ' '.join(words + [prefix + (acc if request else nom)] + ([after_noun] if after_noun else []))
    if solo:
        head += f' для {instruments[0][1]} соло'
    elif instruments:
        style = rng.random()
        if style < 0.4:
            head += ' для ' + _join([ins[1] for ins in instruments], rng.choice([' і ', ' та ']))
        elif style < 0.75:
            ins = _join([x[2] for x in instruments], rng.choice([' і ', ' та ']))
            head += f' {_uk_z(ins)} {ins}'
        else:
            plural = len(instruments) > 1 or instruments[0][3]
            names = _join([x[0] for x in instruments], rng.choice([' і ', ' та ']))
            post.append(f", де {'грають' if plural else 'грає'} {names}")
    text = head + ''.join(' ' + p if p[0] != ',' else p for p in post)
    if request:
        return _finish_uk(f'{rng.choice(V.REQUEST_UK)} {text}', rng, capital=False)
    return _finish_uk(text, rng)


def _finish_uk(text, rng, capital=None):
    if capital is None:
        capital = rng.random() < 0.6
    if capital:
        text = text[0].upper() + text[1:]
    return text + ('.' if rng.random() < 0.2 else '')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='print sampled captions of a store for review')
    p.add_argument('store')
    p.add_argument('--n', type=int, default=40)
    p.add_argument('--lang', default=None, help="'en' / 'uk' (default: drawn)")
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no-full', action='store_true', help='templates only (no MidiCaps full captions)')
    p.add_argument('--labels-dir', default='data/labels')
    p.add_argument('--files', default='all', help="'all' / 'gigamidi': only files with a mapped GigaMIDI style")
    args = p.parse_args()
    if args.no_full:
        MIDICAPS_FULL = 0.0
    c = StoreCaptions(args.store, args.labels_dir)
    rng = random.Random(args.seed)
    n_files = len(c.features['seconds']) if c.features is not None else max(c.labels) + 1
    pool = sorted(c.gm_ids) if args.files == 'gigamidi' else range(n_files)
    for _ in range(args.n):
        i = rng.choice(pool)
        text = c.caption(i, rng, args.lang) or "''"
        print(f"{text}    [{', '.join(c.labels[i]['gigamidi'].get('styles', []))}]" if args.files == 'gigamidi' else text)
