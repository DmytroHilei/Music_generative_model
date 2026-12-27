# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Does the caption fade with distance because of position (RoPE), or because later notes no longer need it?

On a T2 caption model (16 caption slots in front of the notes), teacher-forced on held-out captioned windows that start
at a piece's beginning (BOS) and run --notes notes, binned by the note's index (its distance from the slots):
  attention   share of the note queries' attention on the 16 caption slots, mean over heads and over the layers
              (and the largest single head), with the file's own caption, another file's caption and the null one
  influence   KL(prediction with the own caption || with another file's caption) per note, summed over the heads
              (pitch, velocity, duration, delta_time, program), and the CE gain of the own caption over the other
Reading (plan R0, retrain/gh200_retrain.md): attention falling with distance together with the influence = position
is a cause (a distance-free caption path, arm C2, can help); attention flat while the influence falls = the notes
already carry what the caption says (redundancy under teacher forcing, text_control.md section 3), C2 can't help.

    cd <checkout with data/cache/gigamidi_heldout_validation and data/labels>
    python eval/probes/slot_distance.py <musicar-L-caption folder> --windows 16 --notes 2048
CPU, float32; ~10-20 s per forward of the 450M at 2,048 notes. Writes results/probes/slot_distance_<name>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import musicar.model.gpt as gpt  # noqa: E402
from musicar.data.loader import NoteWindowDataset, collate_windows  # noqa: E402
from musicar.model.checkpoint import load_model  # noqa: E402
from musicar.text.encoder import model_encoder  # noqa: E402

BINS = (0, 32, 128, 512, 1024, 2048)
_sdpa = F.scaled_dot_product_attention
REC = None  # while set: {'slots': (lo, hi), 'notes': first note position, 'layers': [(n_q,) mean, (n_q,) max head]}


def recording_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, enable_gqa=False, **kw):
    """The trunk's causal self-attention, plus the share each note query gives the caption slots (mean / max head)."""
    out = _sdpa(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, enable_gqa=enable_gqa, **kw)
    if REC is not None and is_causal and q.size(2) == k.size(2) > 1:
        r = q.size(1) // k.size(1)
        k = k.repeat_interleave(r, 1).float()
        n = q.size(2)
        s = (q.float() @ k.transpose(-1, -2)) * kw.get('scale', q.size(-1) ** -0.5)
        s = s.masked_fill(torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1), float('-inf'))
        lo, hi = REC['slots']
        share = (torch.logsumexp(s[..., lo:hi], -1) - torch.logsumexp(s, -1)).exp()[:, :, REC['notes']:]
        REC['layers'].append((share.mean((0, 1)), share.mean(0).max(0).values))
    return out


def binned(x):
    """(n,) per-note values -> the mean in each BINS range (notes that exist)."""
    return [float(x[a:min(b, len(x))].mean()) if a < len(x) else float('nan') for a, b in zip(BINS[:-1], BINS[1:])]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint')
    p.add_argument('--store', default='store:data/cache/gigamidi_heldout#labeled')
    p.add_argument('--windows', type=int, default=16)
    p.add_argument('--notes', type=int, default=2048)
    p.add_argument('--threads', type=int, default=12)
    p.add_argument('--name', default=None)
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    global REC
    torch.set_num_threads(a.threads)
    model, it = load_model(a.checkpoint, device=a.device)
    model.pad_multiple = 0
    cfg = model.config
    assert cfg.text_prefix, 'a T2 caption model (text_prefix) is needed'
    if cfg.block_size < a.notes:  # e.g. a caption-phase checkpoint saved at block 512 (RoPE: nothing depends on it)
        assert cfg.pos_emb == 'rope', f'learned positions stop at block_size {cfg.block_size}'
        cfg.block_size = a.notes
    ds = NoteWindowDataset(a.store, root_dir='.', split='validation', block_size=a.notes, eval_stride=a.notes,
                           programs=bool(cfg.n_programs), special_tokens=True, pad_short=True, captions='data/labels')
    # windows at a piece start, of files long enough to fill the window, spread over the files
    starts = [i for i, (f, v) in enumerate(ds.windows.tolist()) if v == 0 and ds.lengths[f] >= a.notes + 2]
    idx = starts[::max(1, len(starts) // a.windows)][:a.windows]
    names = ('program', 'text') if cfg.n_programs else ('text',)
    (X, extra), Y = collate_windows([ds[i] for i in idx], extra_names=names)
    caps = list(extra['text'])
    other = caps[len(caps) // 2:] + caps[:len(caps) // 2]
    enc = model_encoder(model, a.device)
    print(f'{a.checkpoint} (it {it}): {len(idx)} windows of {a.notes} notes from BOS, '
          f'{sum(bool(c) for c in caps)} with a caption; e.g. "{next(c for c in caps if c)[:90]}"', flush=True)
    k = cfg.text_prefix
    sink = 1 if getattr(cfg, 'text_sink', False) else 0
    gpt.F.scaled_dot_product_attention = recording_sdpa
    att = {c: [] for c in ('own', 'other', 'null')}
    kl, gain = [], []
    tgt_names = model.head_names
    for w in range(len(idx)):
        if not caps[w]:
            continue
        streams = tuple(s[w:w + 1].to(a.device) for s in X)
        prog = extra['program'][w:w + 1].to(a.device) if cfg.n_programs else None
        tgt = dict(zip(tgt_names, (t[w:w + 1].to(a.device) for t in Y)))
        logits = {}
        for cond, text in (('own', caps[w]), ('other', other[w]), ('null', None)):
            states = enc.encode([text], tokens=True) if text else None
            REC = dict(slots=(sink, k), notes=k, layers=[])
            with torch.no_grad():
                h = model.encode(*streams, program=prog, text=states)
                if cond != 'null':
                    logits[cond] = {n: v.float().log_softmax(-1) for n, v in model.cascade(h, tgt).items()}
            mean = torch.stack([m for m, _ in REC['layers']])          # (layers, n)
            top = torch.stack([t for _, t in REC['layers']])
            att[cond].append((mean.cpu().numpy(), top.cpu().numpy()))
            REC = None
        d = sum((logits['own'][n].exp() * (logits['own'][n] - logits['other'][n])).sum(-1)[0] for n in tgt_names)
        ce = {c: sum(-logits[c][n][0].gather(-1, tgt[n][0].clamp(min=0)[:, None])[:, 0] * (tgt[n][0] >= 0)
                     for n in tgt_names) for c in ('own', 'other')}
        kl.append(d.cpu().numpy())
        gain.append((ce['other'] - ce['own']).cpu().numpy())
        print(f'  window {w + 1}/{len(idx)} done', flush=True)
    gpt.F.scaled_dot_product_attention = _sdpa

    res = dict(checkpoint=a.checkpoint, iter=it, windows=len(kl), notes=a.notes, bins=list(BINS))
    lines = [f'notes from BOS:            ' + ' | '.join(f'{x:>4}-{y:<4}' for x, y in zip(BINS[:-1], BINS[1:]))]
    for cond in ('own', 'other', 'null'):
        mean = np.mean([m for m, _ in att[cond]], 0)                    # (layers, n)
        top = np.max([t for _, t in att[cond]], 0)
        res[f'attention_{cond}'] = binned(mean.mean(0))
        res[f'attention_{cond}_top_head'] = binned(top.max(0))
        res[f'attention_{cond}_by_layer'] = [binned(row) for row in mean]
        lines.append(f'slot attention, {cond:<6}     ' + ' | '.join(f'{x:9.4f}' for x in res[f'attention_{cond}']))
    res['kl_own_other'] = binned(np.mean(kl, 0))
    res['ce_gain_own_over_other'] = binned(np.mean(gain, 0))
    lines.append('KL own || other caption   ' + ' | '.join(f'{x:9.4f}' for x in res['kl_own_other']))
    lines.append('CE gain of the own caption ' + ' | '.join(f'{x:9.4f}' for x in res['ce_gain_own_over_other']))
    lines.append('by layer (own caption):')
    for i, row in enumerate(res['attention_own_by_layer']):
        lines.append(f'  layer {i:2d}                 ' + ' | '.join(f'{x:9.4f}' for x in row))
    print('\n'.join(lines))
    out = Path('results/probes')
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'slot_distance_{a.name or Path(a.checkpoint).name}.json'
    path.write_text(json.dumps(res, indent=1))
    print('written', path)


if __name__ == '__main__':
    main()
