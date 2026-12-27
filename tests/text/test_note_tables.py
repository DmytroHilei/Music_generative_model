# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Attribute tables from a window's own notes (musicar/text/note_tables.py): the measures, the blocks, the caption's words (EN / UK),
the loader's side (notes as the model reads them, a random number shown in training) and a table head with a default. Run:
python tests/text/test_note_tables.py (or pytest tests/)."""

import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import ROOT, make_store, notes, run  # noqa: E402
from musicar.data.features import file_features, FIELDS  # noqa: E402
from musicar.data.loader import BOS_PITCH, NoteWindowDataset  # noqa: E402
from musicar.text.note_tables import (CENTRES, LEVEL_VALUES, NOTE_TABLES, WIDTHS, block, caption_block, caption_levels,  # noqa: E402
                                      caption_values, measure, shown, value_of)

T = 64
N_NOTE = sum(WIDTHS.values())


def test_measure():
    """Hand-made notes: two-note chords twice a second, a second instrument with its own loudness, drums only in the loudness."""
    pitch, vel = np.array([60, 64] * 20), np.full(40, 20)
    dt = np.array([25, 0] * 20)
    m = measure(pitch, vel, dt)
    assert m['loudness'] == 20 and m['register'] == 62 and m['texture'] == 2 and m['expression'] == 0
    assert abs(m['pace'] - 2) < 0.01, m
    prog = np.array([0, 40] * 20)
    vel2 = np.where(prog == 40, 10, 20)  # each instrument at one loudness: no expression, though the pooled spread is 5
    assert measure(pitch, vel2, dt, prog)['expression'] == 0 and vel2.std() == 5
    drums = np.where(prog == 40, 128, 0)
    d = measure(pitch, vel2, dt, drums)
    assert d['register'] == 60 and d['texture'] == 1 and d['loudness'] == 15
    only = measure(pitch, vel, dt, np.full(40, 128))
    assert only['register'] is None and only['texture'] is None and only['pace'] is not None
    assert set(measure(pitch[:5], vel[:5], dt[:5]).values()) == {None}
    tok = notes(400, seed=3)  # the same loudness and pitch as the caption tables' features
    f, m = dict(zip(FIELDS, file_features(tok, np.zeros(400, int))[0])), measure(tok[:, 0], tok[:, 1], tok[:, 3])
    assert np.isclose(f['vel_mean'], m['loudness']) and np.isclose(f['pitch_mean'], m['register']) and abs(f['ops'] / m['pace'] - 1) < 0.02


def test_blocks():
    for name, c in CENTRES.items():
        assert list(c) == sorted(c) and list(LEVEL_VALUES[name]) == sorted(LEVEL_VALUES[name])
        assert not block(name, None).any() and value_of(name, block(name, None)) is None
        for v in np.linspace(c[0], c[-1], 23):
            b = block(name, v)
            assert b.shape == (WIDTHS[name],) and np.isclose(b.sum(), 1) and (b > 0).sum() <= 2 and np.isclose(value_of(name, b), v, atol=1e-4)
        assert block(name, c[-1] + 99)[-1] == 1 and block(name, c[0] - 99)[0] == 1, 'clipped at the ends'
        assert LEVEL_VALUES[name][0] >= c[0] and LEVEL_VALUES[name][-1] <= c[-1]


def test_words():
    """The level each caption asks for; tables not listed must stay unknown."""
    cases = {
        'a very soft but busy piano piece': dict(loudness=-2, pace=1),
        'Loud, sparse and low-register organ music': dict(loudness=1, pace=-1, register=-1),
        'a fairly loud piece with thick chords': dict(loudness=0.5, texture=1),
        'A medium-textured piece with moderate dynamics': dict(loudness=0, texture=0),
        'mechanical, not loud': dict(expression=-1),
        'an expressive violin solo in a high register': dict(expression=1, register=1),
        'soft rock with a pop groove': {},
        'a fast Allegro in C major, 140 bpm': {},                            # tempo words: the tempo table
        'starts soft and ends very loud': {},                                # parts of the piece
        'A loud march. After a minute it becomes soft.': dict(loudness=1),   # only the sentence about the whole
        'soft and loud at once': {}, 'getting louder and louder': {},
        'a rock song with powerful drums': {}, '': {}, None: {},
        "дуже тиха, розріджена п'єса": dict(loudness=-2, pace=-1),
        'гучна й насичена музика у низькому регістрі': dict(loudness=1, pace=1, register=-1),
        'твір середньої гучності з тонкою фактурою': dict(loudness=0, texture=-1),
        'фактура середньої щільності': dict(texture=0),
        'насичені акорди, виразна мелодія': dict(texture=1, expression=1),
        'Починається тихо, а наприкінці стає гучною': {},
        'не гучна механічна музика': dict(expression=-1),
        'швидкий твір у темпі алегро': {},
        'Ударні гучні, ритм рівний': dict(loudness=1), 'струнні тихі': dict(loudness=-1),  # '-ні' of a word is no 'ні'
        'every soft note rings': dict(loudness=-1),                          # nor is 'every' a 'very'
    }
    for text, want in cases.items():
        got = {k: v for k, v in caption_levels(text).items() if v is not None}
        assert got == want, (text, got, want)
    v = caption_values('a very soft but busy piano piece')
    assert v['loudness'] == LEVEL_VALUES['loudness'][0] and v['pace'] == LEVEL_VALUES['pace'][3] and v['texture'] is None
    for low, high in (('soft', 'loud'), ('sparse', 'busy')):
        a, b = caption_values(f'a {low} piece'), caption_values(f'a {high} piece')
        assert any(a[k] is not None and a[k] < b[k] for k in NOTE_TABLES)


def test_shown():
    rng = random.Random(0)
    n = np.bincount([len(shown(NOTE_TABLES, rng)) for _ in range(6000)], minlength=6) / 6000
    assert np.allclose(n, 1 / 6, atol=0.02), n
    some = [shown(NOTE_TABLES, rng) for _ in range(2000)]
    assert all(0.45 < np.mean([k in s for s in some]) < 0.55 for k in NOTE_TABLES)


def stores(d, n=10):
    for split in ('train', 'validation'):
        files = [notes(200, seed=i + 50 * (split == 'train'), pitch=(40 + i, 70 + i)) for i in range(n)]
        make_store(d / f's_{split}', files, [np.random.default_rng(i).choice([0, 40, 128], 200) for i in range(n)])
        np.savez(d / f's_{split}.tables.npz', key=np.eye(24, dtype=np.float32)[np.arange(n)])
    return d / 's'


def dataset(prefix, split='train', names=('key',) + NOTE_TABLES, **kw):
    return NoteWindowDataset(f'store:{prefix}', '.', split, T, cache_dir=f'{prefix.parent}/cache', special_tokens=True, min_notes=8,
                             augment=split == 'train', programs=True, tables=str(prefix.parent), table_names=names, **kw)


def test_loader():
    with tempfile.TemporaryDirectory() as d:
        prefix = stores(Path(d))
        ds = dataset(prefix, table_dropout=0.0)
        assert ds.tab_width == 24 + N_NOTE and ds.tab_slices['loudness'] == slice(24, 24 + WIDTHS['loudness'])
        seen = []
        for s in range(300):
            random.seed(s)
            x, y = ds[s % len(ds)]
            assert x[-1].shape == (ds.tab_width,) and x[-1][:24].sum() == 1
            row = [torch.cat([a, b[-1:]]) for a, b in zip(x[:5], y)]  # the window's rows after the transposition
            keep = (row[0] < BOS_PITCH) & (row[0] >= 0)
            keep[-1] &= bool(y[0][-1] >= 0)
            want = measure(*(row[i][keep].numpy() for i in (0, 1, 3, 4)))
            on = [k for k in NOTE_TABLES if x[-1][ds.tab_slices[k]].any()]
            seen.append(len(on))
            for k in on:
                assert np.allclose(x[-1][ds.tab_slices[k]], block(k, want[k]), atol=1e-5), (s, k)
        assert min(seen) == 0 and max(seen) == 5 and 0.08 < np.mean(np.array(seen) == 0) < 0.26, np.bincount(seen)
        full = {m: dataset(prefix, 'validation', eval_stride=T, table_mode=m) for m in ('true', 'none', 'shuffled')}
        a, none, other = (full[m][0][0][-1] for m in ('true', 'none', 'shuffled'))
        assert all(a[full['true'].tab_slices[k]].any() for k in NOTE_TABLES) and not none.any()
        assert other.any() and not torch.equal(a, other) and torch.equal(a, full['true'][0][0][-1]), 'fixed in validation'
        for names in (('loudness',), ('loudness', 'key')):
            try:
                dataset(prefix, names=names)
            except AssertionError:
                continue
            raise AssertionError(f'{names} must be refused')


def test_generation_side():
    """table_from_captions fills the blocks from the words, the rest stays as before; attach keeps a default level, used only for a
    caption that doesn't name the table."""
    from musicar.text.table_head import ARIA_GENRES, CaptionTableHead, attach, describe, for_checkpoint, table_from_captions

    class Encoder:
        def encode(self, texts):
            return torch.zeros(len(texts), 16)
    names = ['genre', 'key', *NOTE_TABLES]
    widths = [len(ARIA_GENRES), 24, *WIDTHS.values()]
    head = CaptionTableHead(dim=16, hidden=8)
    caps = ['a very loud, busy waltz', 'a mechanical tune', 'a waltz', '']
    got = table_from_captions(head, Encoder(), caps, names, widths)
    base = table_from_captions(head, Encoder(), caps, names[:2], widths[:2])
    assert torch.equal(got[:, :base.shape[1]], base) and not got[2:, base.shape[1]:].any()
    line = describe(got[0], names, widths, ARIA_GENRES)
    assert 'loudness 30.0' in line and 'pace 9.3' in line and 'texture unknown' in line, line
    with tempfile.TemporaryDirectory() as d:
        attach(head, d, names, widths, {'expression': 1})
        loaded, n2, w2 = for_checkpoint(Path(d) / 'model_bf16.pt', sum(widths))
        with_default = table_from_captions(loaded, Encoder(), caps, n2, w2)[:, -WIDTHS['expression']:]
        want = [block('expression', LEVEL_VALUES['expression'][i]) for i in (3, 1, 3)] + [block('expression', None)]
        assert np.allclose(with_default, want)
        assert np.allclose(caption_block('expression', caps), [want[3], want[1], want[3], want[3]])


def test_train():
    """train.py on the CPU with a file table and the five note tables; its checkpoint takes them."""
    with tempfile.TemporaryDirectory() as d:
        prefix = stores(Path(d), n=16)
        cmd = [sys.executable, 'train.py', f'--csv_path=store:{prefix}', f'--out_dir={d}/out', '--device=cpu', '--compile=False',
               '--special_tokens=True', f'--block_size={T}', '--batch_size=4', '--gradient_accumulation_steps=1', '--n_layer=2',
               '--n_head=2', '--n_embd=32', '--n_programs=129', '--dropout=0.0', '--label_smoothing=0.0', '--pos_emb=rope', '--max_iters=6',
               '--lr_decay_iters=6', '--warmup_iters=1', '--eval_interval=3', '--eval_iters=3', '--num_workers=0', '--wandb_log=False',
               '--fp8=False', f'--tables={d}', f'--table_names=key,{",".join(NOTE_TABLES)}', '--always_save_checkpoint=True',
               '--checkpoint_format=bf16']
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        assert re.search(rf'tables: key,loudness.* {24 + N_NOTE} numbers per file', r.stdout), r.stdout[-2000:]
        w = torch.load(f'{d}/out/model_bf16.pt', map_location='cpu', weights_only=False)['model']['transformer.cond_tab.weight']
        assert w.shape == (32, 24 + N_NOTE) and w[:, 24:].abs().sum() > 0, 'the note tables were not trained'


if __name__ == '__main__':
    run(globals())
