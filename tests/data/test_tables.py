"""Per-file attribute tables (MusicConfig.n_tab, NoteWindowDataset tables, train.py --tables): the zero-init table
leaves the model as it was, a zero vector adds nothing, the key block moves with the transposition, dropout and the
validation modes, and a short train.py run. Run: python tests/data/test_tables.py (or pytest tests/)."""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import ROOT, batch, make_store, notes, run, tiny  # noqa: E402
from musicar.data.loader import NoteWindowDataset, collate_windows  # noqa: E402

T = 32
N_GENRE = 3


def stores(d, n_train=12, n_val=6):
    """Synthetic train / validation stores 's_train', 's_validation' with a genre + key table each -> the prefix."""
    rng = np.random.default_rng(0)
    for split, n in (('train', n_train), ('validation', n_val)):
        make_store(d / f's_{split}', [notes(int(rng.integers(80, 160)), seed=100 * (split == 'train') + i)
                                      for i in range(n)])
        genre = np.zeros((n, N_GENRE), np.float32)
        genre[np.arange(n), np.arange(n) % N_GENRE] = 1
        genre[::4] = 0                                    # every 4th file: genre unknown
        key = np.zeros((n, 24), np.float32)
        key[np.arange(n), (2 * np.arange(n)) % 24] = 0.75
        key[np.arange(n), (2 * np.arange(n) + 7) % 24] = 0.25
        np.savez(d / f's_{split}.tables.npz', genre=genre, key=key)
    return d / 's'


def dataset(prefix, split='train', **kw):
    kw.setdefault('min_notes', 8)
    return NoteWindowDataset(f'store:{prefix}', '.', split, T, cache_dir=f'{prefix.parent}/cache', special_tokens=True,
                             augment=split == 'train', tables=str(prefix.parent), table_names=('genre', 'key'), **kw)


def test_zero_init_and_zero_vector():
    streams, _, targets = batch(T=16)
    plain, tab = tiny(), tiny(n_tab=N_GENRE + 24)
    assert not tab.transformer['cond_tab'].weight.any()
    g = torch.Generator().manual_seed(3)
    v = torch.rand(3, N_GENRE + 24, generator=g)
    state = {k: p for k, p in tab.state_dict().items() if 'cond_tab' not in k}
    plain.load_state_dict(state)
    base = plain(*streams, targets=targets)[1]
    assert torch.equal(tab(*streams, targets=targets, tab=v)[1], base), 'zero-init table changed the loss'
    torch.nn.init.normal_(tab.transformer['cond_tab'].weight, std=0.5)
    assert torch.equal(tab(*streams, targets=targets, tab=torch.zeros_like(v))[1], base), 'zero vector is not neutral'
    assert torch.equal(tab(*streams, targets=targets)[1], base), 'no vector is not neutral'
    on = tab(*streams, targets=targets, tab=v)[1]
    assert not torch.equal(on, base)
    per_pos = tab(*streams, targets=targets, tab=v[:, None].expand(-1, 16, -1))[1]
    assert torch.allclose(per_pos, on, atol=1e-6), 'per-position vectors differ from the per-file ones'


def test_table_gets_gradient_from_zero():
    streams, _, targets = batch(T=16)
    m = tiny(n_tab=5).train()
    loss = m(*streams, targets=targets, tab=torch.ones(3, 5))[1]
    loss.backward()
    assert m.transformer['cond_tab'].weight.grad.abs().sum() > 0


def test_items_modes_and_rotation():
    with tempfile.TemporaryDirectory() as d:
        prefix = stores(Path(d))
        tables = np.load(Path(d) / 's_validation.tables.npz')
        val = dataset(prefix, 'validation', eval_stride=T)
        x, _ = val[0]
        assert len(x) == 5 and x[4].shape == (N_GENRE + 24,) and x[4].dtype == torch.float32
        fid = int(val.file_ids[0])
        want = np.concatenate([tables['genre'][fid], tables['key'][fid]])
        assert np.allclose(x[4].numpy(), want)
        none = dataset(prefix, 'validation', eval_stride=T, table_mode='none')
        assert not none[0][0][4].any()
        shuf = dataset(prefix, 'validation', eval_stride=T, table_mode='shuffled')
        assert not np.allclose(shuf[0][0][4].numpy(), want)
        (streams, extra), _ = collate_windows([val[0], val[1]], extra_names=('tab',))
        assert extra['tab'].shape == (2, N_GENRE + 24)

        # training: the key block follows the transposition, the genre block does not
        train = dataset(prefix, 'train')
        tt = np.load(Path(d) / 's_train.tables.npz')
        f = 5
        v3, v0 = train._table_vector(f, 3).numpy(), train._table_vector(f, 0).numpy()
        fid = int(train.file_ids[f])
        assert np.allclose(v0, np.concatenate([tt['genre'][fid], tt['key'][fid]]))
        assert np.allclose(v3[:N_GENRE], v0[:N_GENRE])
        k0, k3 = v0[N_GENRE:], v3[N_GENRE:]
        for i in np.flatnonzero(k0):
            j = (i + 3) % 12 + 12 * (i // 12)          # tonic up 3 semitones, the mode kept
            assert np.isclose(k3[j], k0[i]), (i, j)
        assert np.isclose(k3.sum(), k0.sum())
        assert np.allclose(train._table_vector(f, -9).numpy(), v3), '-9 and +3 semitones are the same key'
        x, _ = train[0]
        assert x[4].shape == (N_GENRE + 24,)


def test_dropout_per_table():
    with tempfile.TemporaryDirectory() as d:
        prefix = stores(Path(d))
        ds = dataset(prefix, 'train', table_dropout=0.5)
        import random
        random.seed(0)
        f = 1                                           # a file with a known genre
        got = np.stack([ds._table_vector(f, 0).numpy() for _ in range(400)])
        g_on, k_on = got[:, :N_GENRE].any(1), got[:, N_GENRE:].any(1)
        assert 0.35 < g_on.mean() < 0.65 and 0.35 < k_on.mean() < 0.65
        assert (g_on & ~k_on).any() and (~g_on & k_on).any(), 'the tables are dropped independently'
        val = dataset(prefix, 'validation', eval_stride=T, table_dropout=0.5)
        assert all(val._table_vector(1, 0).any() for _ in range(20)), 'no dropout in validation'


def test_refuses_packed_windows():
    with tempfile.TemporaryDirectory() as d:
        prefix = stores(Path(d))
        for kw in (dict(pack_short=True), dict(pack_short=True, one_pass=True)):
            try:
                dataset(prefix, 'train', **kw)
            except AssertionError:
                continue
            raise AssertionError(f'{kw}: tables with several files per window must be refused')


def test_train_with_tables():
    """train.py --tables on the CPU: runs, prints the table gains, saves n_tab in the checkpoint."""
    with tempfile.TemporaryDirectory() as d:
        prefix = stores(Path(d), n_train=24, n_val=12)
        cmd = [sys.executable, 'train.py', f'--csv_path=store:{prefix}', f'--out_dir={d}/out', '--device=cpu',
               '--compile=False', '--special_tokens=True', f'--block_size={T}', '--batch_size=4',
               '--gradient_accumulation_steps=1', '--n_layer=2', '--n_head=2', '--n_embd=32', '--dropout=0.0',
               '--label_smoothing=0.0', '--pos_emb=rope', '--max_iters=6', '--lr_decay_iters=6', '--warmup_iters=1',
               '--eval_interval=3', '--eval_iters=3', '--num_workers=0', '--wandb_log=False', '--fp8=False',
               f'--tables={d}', '--table_names=genre,key', '--always_save_checkpoint=True', '--checkpoint_format=bf16']
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        assert re.search(r'tables: genre,key .* 27 numbers per file', r.stdout), r.stdout[-2000:]
        assert re.search(r'tab gain [+-]\d\.\d+ \(vs none [+-]\d\.\d+\)', r.stdout), r.stdout[-2000:]
        ck = torch.load(f'{d}/out/model_bf16.pt', map_location='cpu', weights_only=False)
        assert ck['model_args']['n_tab'] == N_GENRE + 24
        assert 'transformer.cond_tab.weight' in ck['model']


if __name__ == '__main__':
    run(globals())
