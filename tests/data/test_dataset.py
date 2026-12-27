# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""NoteWindowDataset checks on synthetic token stores: python tests/data/test_dataset.py  (or pytest tests/)."""

import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import make_store, notes, run  # noqa: E402
from musicar.data.loader import (BOS_PITCH, DRUM_PROGRAM, EOS_PITCH, NoteWindowDataset,  # noqa: E402
                                 captioned_windows, collate_windows, density_level, elapsed_seconds, one_pass_plan,
                                 progress_level, remain_level, remaining_seconds, source_name, window_conditions)


def dataset(d, files, progs=None, name='toy', **kw):
    make_store(Path(d) / f'{name}_train', files, progs)
    return NoteWindowDataset(f'store:{d}/{name}', root_dir=d, split='train', block_size=16, cache_dir=d, **kw)


def test_windows_are_shifted_targets():
    with tempfile.TemporaryDirectory() as d:
        ds = dataset(d, [notes(40, 0), notes(10, 1), notes(30, 2)])
        assert ds.n_files == 2, 'files with <= block_size notes are dropped'
        x, y = ds[0]
        assert len(x) == len(y) == 4 and all(t.shape == (16,) for t in x + y)
        assert all(torch.equal(a[1:], b[:-1]) for a, b in zip(x, y)), 'y = the next note'
        assert ds.num_notes() == 70


def test_special_tokens_and_eval_stride():
    with tempfile.TemporaryDirectory() as d:
        ds = dataset(d, [notes(40, 0), notes(30, 1)], special_tokens=True, eval_stride=8)
        starts = ds.windows.tolist()
        assert starts == [[0, 0], [0, 8], [0, 16], [0, 24], [1, 0], [1, 8]], starts
        x, y = ds[0]
        assert x[0][0] == BOS_PITCH and all(t[0] == 0 for t in x[1:]), 'BOS: pitch 128, rest 0'
        tail = dataset(d, [notes(15, 3)], name='one', special_tokens=True, eval_stride=8)
        assert tail[0][1][0][-1] == EOS_PITCH, '[BOS] + 15 notes + [EOS] = one window, its last target is EOS'
        assert [tuple(t.tolist()) for t in ds[2][0]] == [tuple(t.tolist()) for t in ds[2][0]], 'deterministic'


def test_transposition_and_tempo():
    with tempfile.TemporaryDirectory() as d:
        base = notes(17, 0, pitch=(122, 126))  # block_size + 1 notes: one window, high so the shift is limited
        ds = dataset(d, [base], augment=True)
        raw = dataset(d, [base], name='raw')
        random.seed(0)
        shifts = set()
        for _ in range(50):
            x, _ = ds[0]
            diff = x[0] - raw[0][0][0]
            assert len(set(diff.tolist())) == 1, 'every note moves by the same interval'
            assert torch.equal(x[1], raw[0][0][1]) and torch.equal(x[2], raw[0][0][2])
            shifts.add(int(diff[0]))
        assert shifts <= set(range(-5, 3)) and len(shifts) > 3, shifts  # pitches 122..125: at most +2
        assert int(base[:, 0].max()) + max(shifts) <= 127
        mid = notes(17, 1, pitch=(60, 64))  # room both ways: aug_transpose sets the range
        wide, plain = dataset(d, [mid], name='wide', augment=True, aug_transpose=(-5, 6)), dataset(d, [mid], name='plain')
        wide_shifts = {int(wide[0][0][0][0] - plain[0][0][0][0]) for _ in range(300)}
        assert wide_shifts == set(range(-5, 7)), wide_shifts  # all 12 keys
        tempo = dataset(d, [base], name='tempo', augment=True, aug_tempo=0.5)
        x, _ = tempo[0]
        assert torch.all(x[2] <= 511) and torch.all((x[3] == 0) == (raw[0][0][3] == 0)), 'chords stay chords'


def test_stretch_unbiased():
    torch.manual_seed(0)
    b = torch.full((20000,), 7)
    s = NoteWindowDataset._stretch(b, 1.3, 511)
    assert set(s.unique().tolist()) == {9, 10} and abs(s.double().mean() - 9.1) < 0.05
    assert NoteWindowDataset._stretch(torch.tensor([0, 500]), 2.0, 511).tolist() == [0, 511]


def test_programs_drums():
    with tempfile.TemporaryDirectory() as d:
        n = notes(17, 0)
        prog = np.array([0, DRUM_PROGRAM] * 8 + [33])
        ds = dataset(d, [n], [prog], programs=True, augment=True)
        x, y = ds[0]
        assert len(x) == len(y) == 5
        drums = x[4] == DRUM_PROGRAM
        assert torch.all(x[2][drums] == 0) and torch.all(y[2][y[4] == DRUM_PROGRAM] == -1)
        assert torch.equal(x[0][drums], torch.from_numpy(n[:16, 0][prog[:16] == DRUM_PROGRAM]).long()), \
            'drum sounds are never transposed'
        piano = dataset(d, [n], [prog], name='piano')
        try:
            piano[0]
            raise AssertionError('a piano dataset must refuse a store with programs')
        except AssertionError as e:
            assert 'programs=True' in str(e), e


def test_pad_and_pack_short():
    with tempfile.TemporaryDirectory() as d:
        files = [notes(5, i) for i in range(6)] + [notes(70, 9)]
        pad = dataset(d, files, special_tokens=True, pad_short=True, min_notes=4, eval_stride=16)
        x, y = pad[0]  # [BOS] + 5 + [EOS] = 7 rows
        assert x[0][0] == BOS_PITCH and y[0][5] == EOS_PITCH and torch.all(y[0][6:] == -1)
        pack = dataset(d, files, name='pack', special_tokens=True, pack_short=True, min_notes=4)
        random.seed(1)
        packed = [pack[0] for _ in range(30)]
        multi = [x for x, _ in packed if (x[0] == BOS_PITCH).sum() > 1]
        assert multi and all(torch.all(y[0] >= 0) for _, y in packed), 'packed windows are full, no padding'


def test_source_weights():
    with tempfile.TemporaryDirectory() as d:
        make_store(Path(d) / 'low_train', [notes(40, 0, pitch=(20, 30))])
        make_store(Path(d) / 'high_train', [notes(400, 1, pitch=(90, 100))])
        kw = dict(root_dir=d, split='train', block_size=16, cache_dir=d)
        ds = NoteWindowDataset(f'store:{d}/low,store:{d}/high', source_weights=[1, 0], **kw)
        random.seed(0)
        assert all(ds[0][0][0].max() < 30 for _ in range(50))
        ds = NoteWindowDataset(f'store:{d}/low,store:{d}/high', **kw)
        low = sum(int(ds[0][0][0].max() < 30) for _ in range(400))
        assert 0 < low < 60, 'default: by size (24 vs 384 window starts)'


def test_file_frac():
    with tempfile.TemporaryDirectory() as d:
        files = [notes(20, i, pitch=(i, i + 1)) for i in range(120)]  # file i = pitch i throughout
        full = dataset(d, files)
        frac = {f: NoteWindowDataset(f'store:{d}/toy', root_dir=d, split='train', block_size=16, cache_dir=d,
                                     file_frac=f) for f in (0.25, 0.125)}
        quarter, eighth = (set(frac[f].file_ids.tolist()) for f in (0.25, 0.125))
        assert full.n_files == 120 and 15 <= len(quarter) <= 45, len(quarter)
        assert eighth < quarter, 'a smaller share is a subset of a larger one'
        again = NoteWindowDataset(f'store:{d}/toy', root_dir=d, split='train', block_size=16, cache_dir=d,
                                  file_frac=0.25)
        assert set(again.file_ids.tolist()) == quarter, 'the same files every time'
        assert frac[0.25].num_notes() == 20 * len(quarter)
        random.seed(0)
        assert all(int(frac[0.25][0][0][0][0]) in quarter for _ in range(200)), 'windows only from the kept files'
        make_store(Path(d) / 'other_train', [notes(20, i) for i in range(10)])
        both = NoteWindowDataset(f'store:{d}/toy,store:{d}/other', root_dir=d, split='train', block_size=16,
                                 cache_dir=d, file_frac=[0.25, 1])
        assert set(both.file_ids[both.store_ids == 0].tolist()) == quarter and (both.store_ids == 1).sum() == 10, \
            'one share per store: a quarter of the first, all of the second'


def test_conditions_and_collate():
    assert density_level([0.1, 0.5, 1.0, 64.0, 1000.0]).tolist() == [1, 1, 3, 15, 15]
    pitch = torch.tensor([[BOS_PITCH, 60, 62, 64], [60, 61, 62, EOS_PITCH]])
    dt = torch.tensor([[0, 25, 25, 25], [0, 0, 0, 0]])
    program = torch.tensor([[0, 33, 33, DRUM_PROGRAM], [0, 0, 0, 0]])
    inst, dens = window_conditions(pitch, dt, program, 129, 16)
    assert inst[0].nonzero().flatten().tolist() == [33, DRUM_PROGRAM] and inst[1].nonzero().flatten().tolist() == [0]
    assert dens.tolist() == [density_level(3 / 1.5).item(), density_level(3 / 0.5).item()]
    inst, dens = window_conditions(pitch, dt, program, 129, 16, drop_p=1.0)
    assert inst.sum() == 0 and dens.sum() == 0
    # a probability per row (cond_dropout_captioned): row 0 always dropped, row 1 always kept
    inst, dens = window_conditions(pitch, dt, program, 129, 16, drop_p=torch.tensor([1.0, 0.0]))
    assert inst[0].sum() == 0 and dens[0] == 0 and inst[1].nonzero().flatten().tolist() == [0] and dens[1] > 0
    # captioned: a file caption or any section caption ('' = none / dropped)
    has = captioned_windows(['a song', '', '', ''], [['', ''], ['', 'drums enter'], ['', ''], ['x', '']])
    assert has.tolist() == [True, True, False, True]
    assert captioned_windows(['a', '']).tolist() == [True, False]
    items = [((torch.zeros(4),) * 4 + (torch.tensor(i), f'cap {i}'), (torch.ones(4),) * 4) for i in range(3)]
    (streams, extra), y = collate_windows(items, extra_names=('style', 'text'))
    assert streams[0].shape == (3, 4) and extra['style'].tolist() == [0, 1, 2] and extra['text'][2] == 'cap 2'
    assert source_name('store:data/cache/gigamidi_clean,data/finetune/x.csv') == 'gigamidi_clean+x'



def test_remaining_seconds_and_levels():
    pitch = torch.tensor([60, 60, 60, EOS_PITCH, BOS_PITCH, 60, 60])
    dt = torch.tensor([0, 5, 10, 0, 0, 0, 25])
    rem = remaining_seconds(pitch, dt, tail=1.0)  # a packed window: a piece ends at the EOS, the next one is cut
    assert torch.allclose(rem, torch.tensor([0.3, 0.2, 0.0, 0.0, 1.5, 1.5, 1.0])), rem
    assert remain_level([0.0, 0.49, 0.5, 1200.0, 5000.0]).tolist() == [1, 1, 2, 32, 32]
    levels = remain_level(np.geomspace(0.5, 1199, 200))
    assert torch.all(levels[1:] >= levels[:-1]) and set(levels.tolist()) == set(range(2, 33))


def test_remain_input():
    """The seconds from each input row's onset to its piece's end: exact for the strided windows of a file, 0 at
    EOS, restarting in packed windows, and stretched with the notes by the tempo augmentation."""
    with tempfile.TemporaryDirectory() as d:
        f = notes(40, 0)
        ds = dataset(d, [f], special_tokens=True, eval_stride=8, remain=True)
        onset = np.concatenate([[0.0], np.cumsum(f[:, 3]) * 0.02])  # virtual rows: BOS, notes (EOS = last onset)
        onset = np.concatenate([onset, [onset[-1]]])
        for i, (_, v) in enumerate(ds.windows.tolist()):
            x, _ = ds[i]
            assert len(x) == 5 and x[4].dtype == torch.float32
            rows = np.arange(v, min(v + 16, len(onset)))
            assert np.allclose(x[4][:len(rows)].numpy(), onset[-1] - onset[rows], atol=1e-4), (v, x[4])
        files = [notes(5, i) for i in range(6)] + [notes(70, 9)]
        pack = dataset(d, files, name='pack', special_tokens=True, pack_short=True, min_notes=4, remain=True)
        random.seed(1)
        for _ in range(30):
            x, _ = pack[0]
            pitch, dt, rem = x[0], x[3], x[4]
            assert torch.all(rem[pitch == EOS_PITCH] == 0) and torch.all(rem >= 0)
            step = rem[:-1] - rem[1:]
            inside = (pitch[:-1] != EOS_PITCH)  # within a piece the remainder falls by each next note's step
            assert torch.allclose(step[inside], dt[1:][inside].float() * 0.02, atol=1e-4)
        tempo = dataset(d, [notes(60, 4)], name='tempo', augment=True, aug_tempo=0.5, remain=True)
        random.seed(2)
        for _ in range(10):
            x, _ = tempo[0]
            assert torch.allclose(x[4][:-1] - x[4][1:], x[3][1:].float() * 0.02, atol=1e-4)
        (streams, extra), _ = collate_windows([ds[0], ds[1]], extra_names=('remain',))
        assert extra['remain'].shape == (2, 16)


def test_elapsed_seconds_and_progress_levels():
    pitch = torch.tensor([60, 60, 60, EOS_PITCH, BOS_PITCH, 60, 60])
    dt = torch.tensor([0, 5, 10, 0, 0, 0, 25])
    el = elapsed_seconds(pitch, dt, head=2.0)  # a packed window: the first piece started 2 s before it
    assert torch.allclose(el, torch.tensor([2.0, 2.1, 2.3, 2.3, 0.0, 0.0, 0.5])), el
    total = el + remaining_seconds(pitch, dt, tail=1.0)
    assert torch.allclose(total[:4], torch.full((4,), 2.3)) and torch.allclose(total[4:], torch.full((3,), 1.5))
    assert progress_level([0.0, 4.9, 5.0, 9.99, 10.0, 30.0], [10.0] * 6).tolist() == [1, 8, 9, 16, 16, 16]


def test_elapsed_input():
    """elapsed (after remain): each row's onset from its piece's start, exact for the strided windows of a file (the
    window's start from the file), elapsed + remain = the piece's length; restarting at BOS in packed windows;
    stretched with the notes by the tempo augmentation."""
    with tempfile.TemporaryDirectory() as d:
        f = notes(40, 0)
        ds = dataset(d, [f], special_tokens=True, eval_stride=8, remain=True, elapsed=True)
        onset = np.concatenate([[0.0], np.cumsum(f[:, 3]) * 0.02])  # virtual rows: BOS, notes (EOS = last onset)
        onset = np.concatenate([onset, [onset[-1]]])
        for i, (_, v) in enumerate(ds.windows.tolist()):
            x, _ = ds[i]
            assert len(x) == 6 and x[5].dtype == torch.float32
            rows = np.arange(v, min(v + 16, len(onset)))
            assert np.allclose(x[5][:len(rows)].numpy(), onset[rows], atol=1e-4), (v, x[5])
            assert np.allclose((x[4] + x[5])[:len(rows)].numpy(), onset[-1], atol=1e-4)
        files = [notes(5, i) for i in range(6)] + [notes(70, 9)]
        pack = dataset(d, files, name='pack', special_tokens=True, pack_short=True, min_notes=4, remain=True,
                       elapsed=True)
        random.seed(1)
        for _ in range(30):
            x, _ = pack[0]
            pitch, dt, el = x[0], x[3], x[5]
            assert torch.all(el[pitch == BOS_PITCH] == 0) and torch.all(el >= 0)
            piece = torch.cumsum((pitch == BOS_PITCH).long(), 0)
            step = el[1:] - el[:-1]
            inside = (piece[1:] == piece[:-1]) & (pitch[:-1] != EOS_PITCH)
            assert torch.allclose(step[inside], dt[1:][inside].float() * 0.02, atol=1e-4)
        tempo = dataset(d, [notes(60, 4)], name='tempo', augment=True, aug_tempo=0.5, remain=True, elapsed=True)
        random.seed(2)
        for _ in range(10):
            x, _ = tempo[0]
            assert torch.allclose(x[5][1:] - x[5][:-1], x[3][1:].float() * 0.02, atol=1e-4)
        plain = dataset(d, [f], name='plain', special_tokens=True, eval_stride=8, elapsed=True)
        assert len(plain[0][0]) == 4, 'elapsed only with remain'


def test_boundary_start_end():
    """boundary_start / boundary_end: the shares of train windows placed at a piece's start / end; None = half of
    boundary_frac each (the old split); the other windows stay uniform over the piece."""
    import random
    with tempfile.TemporaryDirectory() as d:
        f = [notes(200, 0)]
        def kinds(ds, n=60):
            random.seed(0)
            out = set()
            for _ in range(n):
                x, y = ds[0]
                out.add('start' if x[0][0] == BOS_PITCH else 'end' if y[0][-1] == EOS_PITCH else 'middle')
            return out
        both = dataset(d, f, special_tokens=True, boundary_frac=1.0)
        assert (both.boundary_start, both.boundary_end) == (0.5, 0.5) and kinds(both) == {'start', 'end'}
        starts = dataset(d, f, name='s', special_tokens=True, boundary_frac=1.0, boundary_start=1.0, boundary_end=0.0)
        assert kinds(starts) == {'start'}
        ends = dataset(d, f, name='e', special_tokens=True, boundary_start=0.0, boundary_end=1.0)
        assert kinds(ends) == {'end'}
        half = dataset(d, f, name='h', special_tokens=True, boundary_start=0.5, boundary_end=0.0)
        assert half.boundary_frac == 0.5 and kinds(half) == {'start', 'middle'}
        plain = dataset(d, f, name='p', special_tokens=False, boundary_start=0.5, boundary_end=0.5)
        assert plain.boundary_frac == 0.0, 'no special tokens: no boundary placement'


def test_end_row_min():
    """end_row_min: 0 = a piece-end window's EOS is always the last target (the same windows as without the option); > 0 =
    at a random row from end_row_min to block_size, the rows after it masked, the length input 0 at the end."""
    import random
    with tempfile.TemporaryDirectory() as d:
        kw = dict(special_tokens=True, boundary_start=0.0, boundary_end=1.0, remain=True, elapsed=True)
        f = [notes(200, 0)]
        old, zero = dataset(d, f, name='o', **kw), dataset(d, f, name='z', end_row_min=0, **kw)
        ends = dataset(d, f, name='r', end_row_min=4, **kw)
        T, rows, total = ends.block_size, set(), float(f[0][:, 3].sum()) * 0.02
        for i in range(300):
            random.seed(i)
            x0, y0 = old[0]
            random.seed(i)
            x1, y1 = zero[0]
            assert all(torch.equal(a, b) for a, b in zip(x0 + y0, x1 + y1)) and y0[0][-1] == EOS_PITCH
            x, y = ends[0]
            e = int((y[0] == EOS_PITCH).nonzero())  # exactly one EOS target; it is window row e + 1
            rows.add(e + 1)
            assert len(x[0]) == T and all((s[e + 1:] == -1).all() for s in y), y
            assert (y[0][:e] >= 0).all() and BOS_PITCH not in x[0]
            assert torch.equal(y[0][:e], x[0][1:e + 1]), 'targets are the next notes up to EOS'
            assert abs(float(x[4][e])) < 1e-4 and abs(float(x[5][e]) - total) < 1e-3  # the last note: 0 s left
        assert rows == set(range(4, T + 1)), rows


def test_one_pass_plan_replay():
    """The one-pass plan over the replay store's files (data/cache/gigamidi_replay_train, skipped without it) at the
    scale ladder's block 2048: unique window ids, covered target rows = sum(n + 1) per epoch (more coverage checks:
    tests/data/test_one_pass.py)."""
    store = Path(__file__).resolve().parents[2] / 'data/cache/gigamidi_replay_train'
    if not (store / 'offsets.npy').exists():
        return
    n = np.diff(np.load(store / 'offsets.npy'))
    L = n[n >= 64] + 2
    for epochs in (1, 2):
        p = one_pass_plan(L, 2048, seed=1337, epochs=epochs)
        assert len(np.unique(p['plan'])) == len(p['plan'])
        tiled = len(p['full_file']) * 2048
        packed = int((p['piece_n'] - 1).sum())  # each piece's own targets (its first row is context or a join)
        assert tiled + packed == epochs * int((L - 1).sum()), (tiled, packed)


if __name__ == '__main__':
    run(globals())
