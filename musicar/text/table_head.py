# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Caption -> attribute tables (MusicConfig.n_tab): the table values of a model with per-file tables come from the
caption at generation, so nobody types numbers (user rule 2026-12-20).

A small head on the frozen text encoder's caption vector (TextEncoder.encode, unit vectors) predicts, per block:
  key    present? + which of the 24 keys (features.key_estimate's order: tonic pitch class, + 12 for minor)
  genre  present? + which of the head's genre classes
A block the caption does not mention comes out as zeros = 'unknown', as in training (table dropout). A present key
becomes the average key vector of real files in that key (KEY_TEMPLATES, from the training tables), so the model sees
the kind of vector it was trained on, not a one-hot.

Training targets come from the captions themselves: parse_keys / parse_genres read what a machine-written caption
names (EN and UK), checked against the facts the captioner got (tools/caption_head/build_data.py). The head learns to
get the same from user prompts: other wording, lower case, abbreviations, typos (noisy()).
"""
import random
import json
import random
import re

import numpy as np
import torch
from torch import nn

from musicar.text.note_tables import NOTE_TABLES, WIDTHS as NOTE_WIDTHS, caption_block, value_of

PITCH = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
KEY_NAMES = tuple(f'{p} major' for p in PITCH) + tuple(f'{p} minor' for p in PITCH)
_LETTER = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
_UK_NOTE = {'до': 0, 'ре': 2, 'мі': 4, 'фа': 5, 'соль': 7, 'ля': 9, 'сі': 11}

# English: an upper-case letter, an optional sharp / flat in any common spelling, then major / minor.
_KEY_EN = re.compile(r'(?<![\w#♯♭])([A-G])(?:\s*(#|♯|♭|b(?=[\s-])|-?sharp|-?flat|\s+sharp|\s+flat))?[\s-]+(major|minor)\b')
# 'A minor key gives ...' at a sentence start is an article, not a key: only after in / of / the / to / from / ...
_ARTICLE_A = re.compile(r'(?:^|[.!?;:]\s+)A (?:major|minor) (?:key|mode|tonality|feel|scale)', re.M)
_KEY_UK = re.compile(r'(?<![\w-])(до|ре|мі|фа|соль|ля|сі)(?:[\s-]+(дієз|бемоль))?[\s-]+(мажор|мінор)', re.I)

# a mode without a tonic: 'in a minor key', 'minor-key waltz', 'in minor', 'у мінорі', 'мажорна пісня'; not 'a major key change',
# 'in major cities'
_MODE_EN = re.compile(r'\b(major|minor)[\s-]+(?:key|mode|scale|tonality)\b(?!\s+(?:change|shift|signature))'
                      r'|\bin\s+(major|minor)\b(?=\s*(?:$|[.,;:!?)]|(?:with|and|at|for|by|on)\b))', re.I)
_MODE_UK = re.compile(r'(?<![\w-])[ув]\s+(мажор|мінор)і(?![\w-])|(?<![\w-])(мажор|мінор)н\w*', re.I)

# genre classes of the Aria metadata (the piano pilot's table) and the words that name them
ARIA_GENRES = ('ambient', 'atonal', 'blues', 'classical', 'folk', 'jazz', 'pop', 'ragtime', 'rock', 'soundtrack')
GENRE_WORDS = {
    'ambient': (r'ambient', r'new[ -]age', r'ембієнт\w*', r'амбієнт\w*', r'нью[ -]ейдж'),
    'atonal': (r'atonal\w*', r'атональн\w*'),
    'blues': (r'(?<!rhythm and )blues\w*', r'блюз\w*'),
    'classical': (r'classical', r'baroque', r'renaissance', r'romantic[- ]era', r'neo-?classical',
                  r'класичн\w*', r'бароко', r'ренесанс\w*', r'неокласичн\w*'),
    'folk': (r'folk\w*', r'фолк\w*'),
    'jazz': (r'jazz\w*', r'swing', r'bebop', r'джаз\w*', r'свінг\w*'),
    'pop': (r'pop', r'поп(?:-\w+|\b)'),
    'ragtime': (r'ragtime\w*', r'регтайм\w*'),
    'rock': (r'rock', r'metal', r'punk', r'рок\b', r'рок-\w+', r'метал\w*', r'панк\w*'),
    'soundtrack': (r'soundtracks?', r'film scores?', r'film music', r'саундтрек\w*', r'кіномузик\w*'),
}
_GENRE_RE = {g: re.compile(r'(?<!\w)(?:' + '|'.join(w) + r')(?!\w)', re.I) for g, w in GENRE_WORDS.items()}

# the 18 classes of the genre classifier (data_prep/labels/pseudo/genre_tune.py; the final list's genre_table.npz, Polyhymnia's
# genre table) and their words: rock without metal / punk, which are classes of their own here
CLASSIFIER_GENRES = ('classical', 'soundtrack', 'game', 'pop', 'rock', 'metal', 'punk', 'jazz', 'blues', 'folk', 'country',
                     'latin', 'electronic', 'rnb', 'hiphop', 'ambient', 'ragtime', 'reggae')
GENRE_WORDS_CLASSIFIER = {
    **{g: GENRE_WORDS[g] for g in ('classical', 'soundtrack', 'pop', 'jazz', 'blues', 'folk', 'ambient', 'ragtime')},
    'game': (r'(?:video[ -]?)?game music', r'video[ -]?games?', r'chiptunes?', r'8-bit', r'ігров\w* музик\w*',
             r'музик\w* (?:для|з) (?:відео)?ігор', r'відеоігор\w*', r'відеогр\w*', r'чіптюн\w*'),
    'rock': (r'rock', r'рок\b', r'рок-\w+'),
    'metal': (r'(?:heavy |death |black |thrash |power )?metal', r'метал\b', r'хеві[- ]метал\w*', r'металіст\w*'),
    'punk': (r'punk\w*', r'панк\w*'),
    'country': (r'country', r'bluegrass', r'кантрі', r'блюграс\w*'),
    'latin': (r'latin', r'salsa', r'bossa[ -]?nova', r'samba', r'tango', r'reggaeton', r'латин\w*', r'сальс\w*',
              r'боса[ -]?нов\w*', r'босса[ -]?нов\w*', r'самб\w*', r'танго', r'регетон\w*'),
    'electronic': (r'electronic\w*', r'edm', r'techno', r'house music', r'trance', r'dubstep', r'drum and bass', r'synthwave',
                   r'електронн\w*', r'техно', r'транс\b', r'дабстеп\w*', r'синтвейв\w*'),
    'rnb': (r'r&b', r'r ?n ?b', r'rhythm and blues', r'soul', r'funk\w*', r'ритм[- ]?(?:енд|н)[- ]?блюз\w*', r'соул', r'фанк\w*'),
    'hiphop': (r'hip[- ]?hop', r'rap', r'хіп[- ]?хоп\w*', r'реп\b'),
    'reggae': (r'reggae', r'ska', r'реггі', r'реге\b', r'регі\b', r'ска\b'),
}
_GENRE_RE_CLASSIFIER = {g: re.compile(r'(?<!\w)(?:' + '|'.join(w) + r')(?!\w)', re.I)
                        for g, w in GENRE_WORDS_CLASSIFIER.items()}


def key_index(tonic, accidental, mode):
    """Key index 0..23 from a parsed tonic (pitch class), an accidental (+1 / -1 / 0) and 'major' / 'minor'."""
    return (tonic + accidental) % 12 + (12 if mode.startswith(('minor', 'мінор')) else 0)


def parse_keys(text):
    """Key indices a caption names, in order of appearance (EN and UK spellings); [] when it names none."""
    out = []
    masked = _ARTICLE_A.sub(lambda m: ' ' * len(m.group(0)), text)
    for m in _KEY_EN.finditer(masked):
        acc = (m.group(2) or '').strip(' -').lower()
        shift = 1 if acc in ('#', '♯', 'sharp') else -1 if acc in ('b', '♭', 'flat') else 0
        out.append((m.start(), key_index(_LETTER[m.group(1)], shift, m.group(3).lower())))
    for m in _KEY_UK.finditer(text):
        acc = (m.group(2) or '').lower()
        shift = 1 if acc == 'дієз' else -1 if acc == 'бемоль' else 0
        out.append((m.start(), key_index(_UK_NOTE[m.group(1).lower()], shift, m.group(3).lower())))
    return [k for _, k in sorted(out)]


def parse_mode(text):
    """'major' / 'minor' for a caption that asks for a mode and names no tonic (EN and UK), else None; None too when it
    names both modes."""
    if not text or parse_keys(text):
        return None
    found = {next(g for g in m.groups() if g).lower() for r in (_MODE_EN, _MODE_UK) for m in r.finditer(text)}
    modes = {'minor' if m in ('minor', 'мінор') else 'major' for m in found}
    return modes.pop() if len(modes) == 1 else None


def parse_genres(text, classes=ARIA_GENRES):
    """Genre classes a caption names (word match, EN and UK), in the order of `classes`: the classifier's 18 classes
    (CLASSIFIER_GENRES) with their own words, any other class list with the Aria words."""
    table = _GENRE_RE_CLASSIFIER if tuple(classes) == CLASSIFIER_GENRES else _GENRE_RE
    return [g for g in classes if g in table and table[g].search(text)]


def key_name_to_index(name):
    """'Bb major' / 'C# minor' (the caption facts' spelling) -> 0..23, or -1."""
    ks = parse_keys(name or '')
    return ks[0] if ks else -1


def key_templates(key_table):
    """(24, 24) average key vector of real files per key, from a (n_files, 24) table of key probabilities: the mean
    shape of major and of minor files around their tonic (all 12 tonics pooled), rotated to every tonic."""
    key = np.asarray(key_table, np.float32)
    best = key.argmax(1)
    ok = key.sum(1) > 0
    out = np.zeros((24, 24), np.float32)
    for mode in (0, 12):
        acc, n = np.zeros(24, np.float64), 0
        for t in range(12):
            rows = key[ok & (best == mode + t)]
            if len(rows):
                back = np.concatenate([np.roll(rows[:, :12], -t, 1), np.roll(rows[:, 12:], -t, 1)], 1)
                acc += back.sum(0)
                n += len(rows)
        shape = acc / max(n, 1)
        for t in range(12):
            out[mode + t] = np.concatenate([np.roll(shape[:12], t), np.roll(shape[12:], t)])
    return out


_NEIGHBOURS = 'qwertyuiopasdfghjklzxcvbnm'
_NEIGHBOURS_UK = 'йцукенгшщзхїфівапролджєячсмитьбю'


def noisy(text, rate=0.04, rng=None):
    """Typos: each letter dropped, doubled, swapped with the next or replaced (same script) with probability rate."""
    rng = rng or random
    out, i = [], 0
    chars = list(text)
    while i < len(chars):
        c = chars[i]
        if c.isalpha() and rng.random() < rate:
            op = rng.randrange(4)
            if op == 0:
                i += 1
                continue
            if op == 1:
                out += [c, c]
            elif op == 2 and i + 1 < len(chars):
                out += [chars[i + 1], c]
                i += 2
                continue
            else:
                pool = _NEIGHBOURS_UK if 'а' <= c.lower() <= 'я' or c.lower() in 'іїєґ' else _NEIGHBOURS
                r = rng.choice(pool)
                out.append(r.upper() if c.isupper() else r)
        else:
            out.append(c)
        i += 1
    return ''.join(out)


TEMPO_BINS, TEMPO_RANGE = 24, (40.0, 240.0)  # the 'tempo' table: log-spaced centres, 8% apart


def tempo_table(bpm):
    """(n, TEMPO_BINS) float32 rows of tempos in bpm: weight on the two nearest centres, linear in log tempo, clipped to
    TEMPO_RANGE; 0 or nan = a zero row (unknown)."""
    bpm = np.atleast_1d(np.asarray(bpm, dtype=np.float64))
    known = np.nan_to_num(bpm) > 0
    lo, hi = np.log(TEMPO_RANGE)
    pos = (np.log(np.clip(np.where(known, bpm, lo), *TEMPO_RANGE)) - lo) / (hi - lo) * (TEMPO_BINS - 1)
    left = np.clip(np.floor(pos).astype(int), 0, TEMPO_BINS - 2)
    out, i = np.zeros((len(bpm), TEMPO_BINS), np.float32), np.arange(len(bpm))
    out[i, left], out[i, left + 1] = 1 - (pos - left), pos - left
    out[~known] = 0
    return out


def table_tempo(row):
    """The tempo (bpm) a tempo_table row stands for, None for a zero row."""
    row = np.asarray(row, dtype=np.float64)
    lo, hi = np.log(TEMPO_RANGE)
    return float(np.exp(lo + (row @ np.arange(len(row))) / row.sum() / (len(row) - 1) * (hi - lo))) if row.sum() > 0 else None


NAMED = 129  # the 'named' table: GM programs, 128 = drums


def named_table(captions, typos=True):
    """(n, NAMED) float32: the instruments each caption names (caption_match.parse_caption, EN / UK), weight 1 per instrument, shared
    equally by the programs its name can mean ('guitar' = 8 programs); excluded ones ('without drums') and no names = zeros.
    typos: misspelt names count too (generation); training captions are clean."""
    from musicar.generation.caption_match import DRUMS, fix_instrument_typos, parse_caption  # imports musicar.text
    out = np.zeros((len(captions), NAMED), np.float32)
    for row, text in zip(out, captions):
        if not text:
            continue
        w = parse_caption(fix_instrument_typos(text) if typos else text)
        for _, programs in w['instruments']:
            row[list(programs)] += 1 / len(programs)
        if w['drums']:
            row[DRUMS] = 1
    return out


class CaptionTableHead(nn.Module):
    """caption vector (dim) -> per block a presence logit and class logits."""

    def __init__(self, dim=768, hidden=512, genres=ARIA_GENRES, encoder='clamp3', templates=None):
        super().__init__()
        self.encoder_name, self.genres, self.defaults = encoder, tuple(genres), {}
        self.trunk = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                   nn.GELU())
        self.key_present, self.key = nn.Linear(hidden, 1), nn.Linear(hidden, 24)
        self.genre_present, self.genre = nn.Linear(hidden, 1), nn.Linear(hidden, len(self.genres))
        self.register_buffer('templates', torch.as_tensor(templates if templates is not None else np.eye(24),
                                                          dtype=torch.float32))

    def forward(self, vec):
        h = self.trunk(vec.float())
        return dict(key_present=self.key_present(h)[:, 0], key=self.key(h),
                    genre_present=self.genre_present(h)[:, 0], genre=self.genre(h))

    @torch.no_grad()
    def blocks(self, vec, threshold=0.5):
        """{'key': (B, 24), 'genre': (B, n_genres)} table blocks; zeros where the caption names no such attribute."""
        o = self(vec)
        key_on = (torch.sigmoid(o['key_present']) > threshold).float()[:, None]
        genre_on = (torch.sigmoid(o['genre_present']) > threshold).float()[:, None]
        key = torch.softmax(o['key'], -1) @ self.templates.to(vec.device)
        return dict(key=key * key_on, genre=torch.softmax(o['genre'], -1) * genre_on)

    def table(self, vec, names, widths, threshold=0.5):
        """(B, sum(widths)) table vectors in a model's layout (its --table_names); a block the head doesn't know
        (e.g. 'quality') stays zero = unknown."""
        b = self.blocks(vec, threshold)
        parts = []
        for name, w in zip(names, widths):
            if name in b:
                assert b[name].shape[1] == w, f'{name}: head gives {b[name].shape[1]} numbers, the model takes {w}'
                parts.append(b[name])
            else:
                parts.append(torch.zeros(vec.shape[0], w, device=vec.device))
        return torch.cat(parts, 1)

    def config(self):
        return dict(dim=self.trunk[1].in_features, hidden=self.trunk[1].out_features, genres=list(self.genres),
                    encoder=self.encoder_name)

    def save(self, path, **meta):
        torch.save(dict(config=self.config(), state=self.state_dict(), **meta), path)

    @classmethod
    def load(cls, path, map_location='cpu'):
        ck = torch.load(path, map_location=map_location, weights_only=False)
        head = cls(**ck['config'])
        head.load_state_dict(ck['state'])
        return head.eval()


def table_from_captions(head, encoder, captions, names, widths, threshold=0.5):
    """Table vectors (B, sum(widths)) for a list of captions: the model's table input, no numbers by hand. Genre and key come
    from the head, 'named' (instruments) and 'tempo' from the caption's own words (caption_match.caption_bpm: "96 bpm", Allegro, slow, EN / UK)."""
    vec = encoder.encode(list(captions))
    out = head.table(vec.to(next(head.parameters()).device), names, widths, threshold)
    if 'named' in names:
        i = list(names).index('named')
        assert widths[i] == NAMED, f'named: {NAMED} numbers, the model takes {widths[i]}'
        out[:, sum(widths[:i]):sum(widths[:i + 1])] = torch.from_numpy(named_table(captions)).to(out)
    if 'tempo' in names:
        from musicar.generation.caption_match import caption_bpm  # imports musicar.text
        i = list(names).index('tempo')
        assert widths[i] == TEMPO_BINS, f'tempo: {TEMPO_BINS} numbers, the model takes {widths[i]}'
        start = sum(widths[:i])
        out[:, start:start + TEMPO_BINS] = torch.from_numpy(tempo_table([caption_bpm(c) or 0 for c in captions])).to(out)
    for i, name in enumerate(names):
        if name in NOTE_TABLES:  # loudness, pace, register, texture, expression: also the caption's own words
            assert widths[i] == NOTE_WIDTHS[name], f'{name}: {NOTE_WIDTHS[name]} numbers, the model takes {widths[i]}'
            start = sum(widths[:i])
            out[:, start:start + widths[i]] = torch.from_numpy(caption_block(name, captions, head.defaults.get(name))).to(out)
    return out


def mode_keys(table_head, text, tab, rows, seed):
    """Table vectors (rows, n_tab) for `rows` pieces of one caption, and their key indices (None = unchanged). The key table has a
    slot per key and none for a mode alone, so 'in a minor key' leaves it at unknown and the model picks any key: here every
    row then gets a random tonic in that mode (from seed and row, the average key vector of real files in that key). A caption
    that names a key, or neither, keeps its table. table_head = (head, names, widths); tab = (n_tab,) or (1, n_tab)."""
    head, names, widths = table_head
    tab = tab.reshape(1, -1)
    mode = parse_mode(text) if 'key' in names else None
    if mode is None:
        return tab, None
    i = list(names).index('key')
    start = sum(widths[:i])
    if float(tab[0, start:start + widths[i]].sum()):  # the head read a key after all
        return tab, None
    keys = [random.Random(f'{seed}:{r}').randrange(12) + (12 if mode == 'minor' else 0) for r in range(rows)]
    tab = tab.repeat(rows, 1)
    tab[:, start:start + widths[i]] = head.templates[keys].to(tab)
    return tab, keys


# the head of a checkpoint with tables lives next to it, with the model's table layout: generation finds it there,
# so a caption is all a user gives (tools/caption_head/attach.py writes it)
HEAD_FILE = 'caption_table_head.pt'            # training runs (attach)
HUB_FILE = 'caption_table_head.safetensors'    # the Hub repos (export): no pickle
# the head reads the original (frozen) text encoder, a release bundles its own trained one: the original weights of the
# layers that were trained, so the original tower is rebuilt from the bundled one, without the 2.5 GB C2 download
ENCODER_FILE = 'caption_table_encoder.safetensors'


def attach(head, checkpoint_dir, names, widths, defaults=None):
    """Save `head` next to a checkpoint as HEAD_FILE, with the model's table layout (its --table_names and their
    widths, in order). defaults: {note table: level -2 .. 2} for captions that don't name it (note_tables.caption_block)."""
    from pathlib import Path
    path = Path(checkpoint_dir) / HEAD_FILE
    head.save(path, layout=[[n, int(w)] for n, w in zip(names, widths)], **({'defaults': dict(defaults)} if defaults else {}))
    return path


def export(src, dst):
    """The HEAD_FILE `src` as a safetensors file `dst`: the weights, and config, layout and defaults as JSON in its metadata."""
    from safetensors.torch import save_file
    ck = read(src)
    meta = {k: json.dumps(ck[k]) for k in ('config', 'layout', 'defaults') if k in ck}
    save_file({k: v.contiguous() for k, v in ck['state'].items()}, str(dst), metadata=meta)


def read(path):
    """{config, state, layout[, defaults]} of a HEAD_FILE or HUB_FILE."""
    if not str(path).endswith('.safetensors'):
        return torch.load(path, map_location='cpu', weights_only=True)
    from safetensors import safe_open
    with safe_open(str(path), framework='pt') as f:
        return dict({k: json.loads(v) for k, v in f.metadata().items() if k in ('config', 'layout', 'defaults')},
                    state={k: f.get_tensor(k) for k in f.keys()})


def original_tower(checkpoint_file, state):
    """The text tower the head was trained on: the release's bundled one (`state`, the model's text_encoder_state) with the
    original weights of its trained layers (ENCODER_FILE next to the checkpoint); None when either is missing."""
    from pathlib import Path
    from musicar.text.encoder import CLAMP3, bundled_state
    path = Path(checkpoint_file).parent / ENCODER_FILE
    if bundled_state(CLAMP3, state) is None or not path.exists():
        return None
    from safetensors.torch import load_file
    original = load_file(str(path))
    unknown = sorted(set(original) - set(state))
    assert not unknown, f'{path}: tensors not in the bundled tower: {unknown[:4]}'
    return {**state, **original}


def head_encoder(head):
    """The frozen text encoder of `head` (loaded once per process): from the release's files, else the original checkpoint."""
    from musicar.text.encoder import get_encoder
    return get_encoder(head.encoder_name, state=getattr(head, 'encoder_state', None))


def for_checkpoint(checkpoint_file, n_tab, text_encoder_state=None):
    """(head, names, widths) saved next to a checkpoint file (HUB_FILE next to a .safetensors one, else HEAD_FILE), or None
    when there is none; the layout must add up to the model's n_tab. text_encoder_state: the model's, for original_tower."""
    from pathlib import Path
    order = (HUB_FILE, HEAD_FILE) if str(checkpoint_file).endswith('.safetensors') else (HEAD_FILE, HUB_FILE)
    path = next((p for p in (Path(checkpoint_file).parent / f for f in order) if p.exists()), None)
    if path is None:
        return None
    ck = read(path)
    head = CaptionTableHead(**ck['config'])
    head.load_state_dict(ck['state'])
    head.defaults = ck.get('defaults', {})
    head.encoder_state = original_tower(checkpoint_file, text_encoder_state)
    names, widths = [n for n, _ in ck['layout']], [w for _, w in ck['layout']]
    assert sum(widths) == n_tab, f'{path}: layout {ck["layout"]} does not add up to the model\'s {n_tab} numbers'
    return head.eval(), names, widths


def describe(table, names, widths, genres):
    """One line: what a table vector (n_tab,) says, e.g. 'key D major (0.90), genre jazz (1.00)'; blocks at zero are
    'unknown'."""
    out, s = [], 0
    for name, w in zip(names, widths):
        v = table[s:s + w]
        s += w
        if not float(v.sum()):
            out.append(f'{name} unknown')
        elif name == 'key':
            out.append(f'key {KEY_NAMES[int(v.argmax())]} ({float(v.max()):.2f})')
        elif name == 'named' and w == NAMED:
            out.append(f'{round(float(v.sum()))} instruments named')
        elif name == 'tempo' and w == TEMPO_BINS:
            out.append(f'tempo {table_tempo(v.tolist()):.0f} bpm')
        elif name in NOTE_TABLES and w == NOTE_WIDTHS[name]:
            out.append(f'{name} {value_of(name, v.tolist()):.1f}')
        elif name == 'genre' and len(genres) == w:
            out.append(f'genre {genres[int(v.argmax())]} ({float(v.max()):.2f})')
        else:
            out.append(f'{name} set')
    return ', '.join(out)
