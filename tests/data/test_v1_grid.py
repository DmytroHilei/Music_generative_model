# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Token format v1 in the loader and the model (plan B1, musicar/data/v1.py): grid columns read from a v1 store, the
grid_share mask, pedal durations, v0 stores and BOS / EOS as 'unknown', and growth from a model without grid inputs
that keeps the loss at step 0."""
import csv
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from musicar.data import v1 as V1  # noqa: E402
from musicar.data.loader import BOS_PITCH, EOS_PITCH, NoteWindowDataset, collate_windows  # noqa: E402
from musicar.model.checkpoint import load_expanded, merge_model_args  # noqa: E402
from musicar.model.gpt import GPT, MusicConfig  # noqa: E402

COLS = ('beat', 'bar', 'tempo', 'meter', 'pedal')
LENS = (40, 50, 30)
SHARES = (0.95, 0.3, 0.9)  # file 1 has no credible grid at the default threshold 0.8


def make_v1_store(root, name='v1toy'):
    """<root>/cache/<name>_train: a 3-file v1 store; column value of note i = a function of i per column."""
    store = root / 'cache' / f'{name}_train'
    store.mkdir(parents=True)
    n = sum(LENS)
    rng = np.random.default_rng(0)
    i = np.arange(n)
    tokens = np.stack([rng.integers(40, 80, n), rng.integers(0, 32, n), rng.integers(1, 50, n),
                       rng.integers(0, 20, n)], 1)
    tokens.astype(np.uint16).tofile(store / 'tokens.u16')
    np.zeros(n, np.uint8).tofile(store / 'programs.u8')
    np.save(store / 'offsets.npy', np.concatenate([[0], np.cumsum(LENS)]).astype(np.int64))
    cols = dict(beat=i % 192, bar=(i // 4) % 256, tempo=(i % 32), meter=i % 15, pedal=i % 2,
                duration_pedal=tokens[:, 2] + 7)
    for c, v in cols.items():
        v.astype(np.uint16).tofile(store / f'{c}.u16')
    attrs = [dict(name=c, size=V1.VALUES[c],
                  specials=(['unknown'] if c in V1.TIMING else []) + [f'reserved_{k}' for k in range(16)])
             for c in COLS] + [dict(name='duration_pedal', size=512, specials=[f'reserved_{k}' for k in range(16)])]
    (store / 'meta.json').write_text(json.dumps(dict(n_files=len(LENS), n_notes=n, programs=True,
                                                     token_format='v1', vocab=dict(format='v1', attributes=attrs))))
    with open(store / 'files.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['source', 'md5', 'notes', 'grid', 'grid_share'])
        for k, (ln, sh) in enumerate(zip(LENS, SHARES)):
            w.writerow([f'f{k}.mid', f'{k:032x}', ln, 1, f'{sh:.3f}'])
    return store, tokens, cols


def dataset(root, **kw):
    args = dict(root_dir=str(root), split='train', block_size=64, special_tokens=True, programs=True,
                cache_dir=str(root / 'cache'), pad_short=True, min_notes=8, eval_stride=64)
    args.update(kw)
    return NoteWindowDataset(f"store:{root / 'cache' / 'v1toy'}", **args)


def file_windows(ds):
    """item index -> the store file of each (eval) window."""
    return [int(ds.file_ids[int(f)]) for f, _ in ds.windows.tolist()]


def test_grid_columns_mask_and_edges():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _, tokens, cols = make_v1_store(root)
        ds = dataset(root, grid=COLS)
        files = file_windows(ds)
        assert sorted(set(files)) == [0, 1, 2]
        starts = np.concatenate([[0], np.cumsum(LENS)])
        unknown = torch.tensor([V1.UNKNOWN[c] for c in COLS])
        for item, f in enumerate(files):
            x, _ = ds[item]
            pitch, grid = x[0], x[5]
            assert grid.shape == (64, len(COLS)) and grid.dtype == torch.int64
            assert pitch[0] == BOS_PITCH and torch.equal(grid[0], unknown), 'BOS row: grid unknown'
            eos = (pitch == EOS_PITCH).nonzero().flatten()
            end = int(eos[0]) if len(eos) else len(pitch)
            notes = torch.arange(1, end)  # the whole file fits (pad_short): BOS, its notes, EOS, padding
            a = starts[f]
            for j, c in enumerate(COLS):
                got = grid[notes, j]
                want = torch.from_numpy(cols[c][a:a + len(notes)].astype(np.int64))
                if c in V1.TIMING and SHARES[f] < V1.GRID_THRESHOLD:
                    assert (got == V1.UNKNOWN[c]).all(), (f, c)
                else:
                    assert torch.equal(got, want), (f, c)
            if len(eos):  # EOS and the padding after it: unknown
                assert (grid[eos[0]:] == unknown).all()
        # the threshold moves the mask: at 0.2 file 1 keeps its timing columns
        ds_low = dataset(root, grid=COLS, grid_threshold=0.2)
        item = file_windows(ds_low).index(1)
        assert ds_low[item][0][5][1, 0] == cols['beat'][starts[1]]


def test_pedal_durations_and_no_grid():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _, tokens, cols = make_v1_store(root)
        dry, pedal = dataset(root), dataset(root, v1_duration='pedal')
        assert len(dry[0][0]) == 5, 'without grid: the 4 streams + programs, as before'
        x_dry, x_ped = dry[0][0], pedal[0][0]
        notes = slice(1, int((x_dry[0] == EOS_PITCH).nonzero()[0]))  # between BOS and EOS (padding after it)
        assert torch.equal(x_ped[2][notes], x_dry[2][notes] + 7) and torch.equal(x_ped[0], x_dry[0])


def test_v0_store_and_mixed_batch():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        make_v1_store(root)
        v0 = root / 'cache' / 'v0toy_train'
        v0.mkdir()
        rng = np.random.default_rng(1)
        rng.integers(0, 80, (60, 4)).astype(np.uint16).tofile(v0 / 'tokens.u16')
        np.zeros(60, np.uint8).tofile(v0 / 'programs.u8')
        np.save(v0 / 'offsets.npy', np.array([0, 60], np.int64))
        (v0 / 'meta.json').write_text(json.dumps(dict(n_files=1, n_notes=60, programs=True)))
        src = f"store:{root / 'cache' / 'v1toy'},store:{v0.parent / 'v0toy'}"
        ds = NoteWindowDataset(src, root_dir=d, split='train', block_size=64, special_tokens=True, programs=True,
                               cache_dir=str(root / 'cache'), pad_short=True, min_notes=8, eval_stride=64, grid=COLS)
        unknown = torch.tensor([V1.UNKNOWN[c] for c in COLS])
        v0_items = [i for i, (f, _) in enumerate(ds.windows.tolist()) if int(ds.store_ids[int(f)]) == 1]
        assert v0_items and all((ds[i][0][5] == unknown).all() for i in v0_items)
        (streams, extra), y = collate_windows([ds[i] for i in range(len(ds))], extra_names=('program', 'grid'))
        assert extra['grid'].shape == (len(ds), 64, len(COLS))
        with pytest.raises(AssertionError):
            NoteWindowDataset(src, root_dir=d, split='train', block_size=64, special_tokens=True, programs=True,
                              cache_dir=str(root / 'cache'), grid=COLS, aug_tempo=0.1)


def tiny(**kw):
    torch.manual_seed(0)
    cfg = dict(n_layer=2, n_head=2, n_embd=32, block_size=64, dropout=0.0, pitch_size=130, n_programs=129,
               pos_emb='rope')
    return GPT(MusicConfig(**{**cfg, **kw})).eval()


def test_growth_keeps_the_loss():
    """A model without grid inputs, grown to the five columns (zero-init tables), gives the same loss at step 0 with
    any grid ids; after a step on the grid tables alone the loss moves."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        make_v1_store(root)
        ds = dataset(root, grid=COLS)
        (streams, extra), y = collate_windows([ds[i] for i in range(len(ds))], extra_names=('program', 'grid'))
        old = tiny()
        new = tiny(grid=','.join(COLS))
        changed = load_expanded(new, {k: v.clone() for k, v in old.state_dict().items()})
        assert sorted(changed) == sorted(f'transformer.grid_{c}.weight' for c in COLS), changed
        with torch.no_grad():
            _, loss_old = old(*streams, program=extra['program'], targets=y)
            _, loss_new = new(*streams, program=extra['program'], grid=extra['grid'], targets=y)
            _, loss_none = new(*streams, program=extra['program'], targets=y)  # grid None = unknown
        assert torch.allclose(loss_old, loss_new) and torch.allclose(loss_old, loss_none)
        opt = torch.optim.SGD([p for n, p in new.named_parameters() if 'grid_' in n], lr=1.0)
        new.train()
        _, loss = new(*streams, program=extra['program'], grid=extra['grid'], targets=y)
        loss.backward()
        opt.step()
        new.eval()
        with torch.no_grad():
            _, after = new(*streams, program=extra['program'], grid=extra['grid'], targets=y)
        assert not torch.allclose(after, loss_old)


def test_merge_model_args_adds_grid():
    from musicar.model.checkpoint import ARCH_KEYS, LEGACY_DEFAULTS
    saved = {k: LEGACY_DEFAULTS.get(k, MusicConfig.__dataclass_fields__[k].default) for k in ARCH_KEYS}
    saved.pop('grid')  # a checkpoint from before the key
    wanted = dict(saved, grid='beat,bar,tempo,meter')
    assert merge_model_args(saved, wanted, True, 64)['grid'] == 'beat,bar,tempo,meter'
    assert merge_model_args(saved, wanted, False, 64)['grid'] == ''  # a resume keeps the checkpoint's
    grown = dict(saved, grid='beat,bar')
    assert merge_model_args(grown, dict(wanted, grid='beat,bar,pedal'), True, 64)['grid'] == 'beat,bar,pedal'
    with pytest.raises(AssertionError):
        merge_model_args(grown, dict(wanted, grid='bar,beat'), True, 64)
