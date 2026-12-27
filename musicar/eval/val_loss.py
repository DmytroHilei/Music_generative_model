# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Validation loss: optimized loss and true per-head CE over a fixed set of windows."""

import torch

from musicar.model.gpt import STREAM_ORDER


def summed_ce(metrics):
    """ce/total = the 4 note attributes (comparable with the piano runs); ce/total_all also counts the instrument head."""
    metrics['ce/total'] = sum(metrics[f'ce/{name}'] for name in STREAM_ORDER)
    if 'ce/program' in metrics:
        metrics['ce/total_all'] = metrics['ce/total'] + metrics['ce/program']
    if 'ce/late_pitch' in metrics:  # GPT.forward(late_from=...): the same over the late positions only
        metrics['ce/late_total'] = sum(metrics[f'ce/late_{name}'] for name in STREAM_ORDER)
    if 'ce/early_n_pitch' in metrics:  # GPT.forward(early_notes=...): summed CE / count over the whole evaluation
        for name in STREAM_ORDER:
            metrics[f'ce/early_{name}'] = metrics[f'ce/early_sum_{name}'] / max(metrics[f'ce/early_n_{name}'], 1e-9)
        metrics['ce/early_total'] = sum(metrics[f'ce/early_{name}'] for name in STREAM_ORDER)
        metrics['early_notes_seen'] = metrics['ce/early_n_pitch'] * metrics.get('batches', 1)  # total, not per batch


@torch.no_grad()
def estimate_val_loss(model, batches, ctx):
    """batches: iterable of ((streams, extra inputs), targets) on the model's device; ctx: the autocast context.
    Returns dict: 'loss' (optimized loss, with label smoothing), 'ce/<head>' (true CE, nats) and the summed CEs."""
    model.eval()
    sums, n = {}, 0
    for (streams, extra), Y in batches:
        with ctx:
            parts, loss = model(*streams, **extra, targets=Y)
        sums['loss'] = sums.get('loss', 0.0) + loss.item()
        for name, v in parts.items():
            sums[f'ce/{name}'] = sums.get(f'ce/{name}', 0.0) + v.item()
        n += 1
    model.train()
    out = {k: v / n for k, v in sums.items()}
    out['batches'] = n
    summed_ce(out)
    return out
