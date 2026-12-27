# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Two endings of one constant-LR run (train.py --save_state_iters, cloud/campaigns/table_sweep): the state a long run saves
at the branch step is exactly the state a short run has at its own cooldown start (same seed, same data up to there), a
resume from it under the short schedule runs to the end, and the real schedules (7,200 / 11,600 steps, 30% cooldown) agree
before 5,040. The data order after the branch differs from an unbroken short run, as after any resume (seed + iter_num).
Run: python tests/training/test_branch_state.py (or pytest tests/)."""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import ROOT, make_store, notes, run  # noqa: E402
from musicar.training.optim import cooldown_start, lr_at  # noqa: E402

T = 32


def stores(d):
    rng = np.random.default_rng(0)
    for split, n in (('train', 24), ('validation', 6)):
        make_store(d / f's_{split}', [notes(int(rng.integers(80, 160)), seed=100 * (split == 'train') + i)
                                      for i in range(n)])
    return d / 's'


def train(prefix, out, *extra):
    cmd = [sys.executable, 'train.py', f'--csv_path=store:{prefix}', f'--out_dir={out}', '--device=cpu',
           '--compile=False', '--special_tokens=True', f'--block_size={T}', '--batch_size=4',
           '--gradient_accumulation_steps=1', '--n_layer=2', '--n_head=2', '--n_embd=32', '--dropout=0.0',
           '--label_smoothing=0.0', '--pos_emb=rope', '--warmup_iters=1', '--lr_schedule=wsd', '--cooldown_frac=0.5',
           '--eval_interval=1000', '--eval_iters=1', '--num_workers=0', '--wandb_log=False', '--fp8=False',
           '--learning_rate=1e-3', '--min_lr=1e-5', '--checkpoint_format=full', '--ckpt_interval_min=1000', *extra]
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def same_state(a, b):
    assert a['iter_num'] == b['iter_num'], (a['iter_num'], b['iter_num'])
    assert a['model'].keys() == b['model'].keys()
    for k in a['model']:
        assert torch.equal(a['model'][k], b['model'][k]), f'weights differ: {k}'
    sa, sb = a['optimizer']['state'], b['optimizer']['state']
    assert sa.keys() == sb.keys()
    for i in sa:
        for k, v in sa[i].items():
            assert torch.equal(v, sb[i][k]) if torch.is_tensor(v) else v == sb[i][k], f'optimizer state {i}.{k} differs'


def test_schedules_agree_before_the_branch():
    assert cooldown_start(7200, 0.3) == 5040 and cooldown_start(11600, 0.3) == 8120
    args = (1e-4, 1e-5, 100, 0.3)
    lr = lambda it, n: lr_at(it, 'wsd', args[0], args[1], args[2], n, args[3])  # noqa: E731
    assert all(lr(it, 7200) == lr(it, 11600) for it in range(5040))
    assert lr(5040, 7200) == 1e-4 and lr(5041, 7200) < 1e-4 and lr(5041, 11600) == 1e-4
    assert abs(lr(7199, 7200) - 1e-5) < 1e-6 and abs(lr(11599, 11600) - 1e-5) < 1e-6


def test_branch_state_is_the_short_runs_cooldown_start():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        prefix = stores(d)
        # long schedule: 12 steps, cooldown from step 6; branch copy before step 3
        train(prefix, d / 'long', '--max_iters=12', '--lr_decay_iters=12', '--save_state_iters=3')
        # short schedule: 6 steps, cooldown from step 3 -> its pre_cooldown.pt is the state before step 3
        train(prefix, d / 'short', '--max_iters=6', '--lr_decay_iters=6')
        branch, short_pre = load(d / 'long' / 'state_it3.pt'), load(d / 'short' / 'pre_cooldown.pt')
        same_state(branch, short_pre)
        assert (d / 'long' / 'pre_cooldown.pt').exists() and load(d / 'long' / 'pre_cooldown.pt')['iter_num'] == 6
        # ending A: the branch copy resumed under the short schedule
        (d / 'endA').mkdir()
        shutil.copy(d / 'long' / 'state_it3.pt', d / 'endA' / 'ckpt.pt')
        out = train(prefix, d / 'endA', '--init_from=resume', '--max_iters=6', '--lr_decay_iters=6')
        assert 'resume: loading' in out, out[-2000:]
        end_a, end_long = load(d / 'endA' / 'ckpt.pt'), load(d / 'long' / 'ckpt.pt')
        assert end_a['iter_num'] == 6 and end_long['iter_num'] == 12
        assert end_a['config']['lr_decay_iters'] == 6
        assert any(not torch.equal(end_a['model'][k], branch['model'][k]) for k in branch['model']), 'ending A did not train'


if __name__ == '__main__':
    run(globals())
