# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# ~1 minute sanity run: python train.py config/pretrain/pretrain.py config/smoke.py
# The checkpoint goes to a fresh checkpoints/smoke_* folder that is deleted when train.py exits;
# KEEP_SMOKE=1 keeps it (e.g. to generate from it).
import atexit as _atexit
import os as _os
import shutil as _shutil
import tempfile as _tempfile

_os.makedirs('checkpoints', exist_ok=True)
out_dir = _tempfile.mkdtemp(prefix='smoke_', dir='checkpoints')
if not _os.environ.get('KEEP_SMOKE'):
    _atexit.register(_shutil.rmtree, out_dir, True)
wandb_log = False
max_iters = 30
eval_interval = 10
eval_iters = 5
gradient_accumulation_steps = 2
warmup_iters = 5
lr_decay_iters = 30
