# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Shared pieces of the DPO stage (rl/): the teacher-forced scoring forward, the pairs.npz reader, caption states.

Scoring matches generation (piece.Generator.run with the options real_cont_pairs.py / caption_pairs.py pass): window
condition 'none' (cond zeros), no length input (remain None), null section captions, caption = the model's text
encoder token states or None, drum durations masked as in training. Rows are [opening | continuation]; only the
continuation notes are scored, summed over every head.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from musicar.data.loader import BOS_PITCH, DRUM_PROGRAM


def score_rows(model, rows, lens, first, bos, text=None, entropy=False, per_head=False):
    """Summed log-prob of the notes rows[i, first:lens[i]] given everything before them.

    rows (B, L, 5) long on the model's device: [pitch, velocity, duration, delta, program], anything past lens;
    lens (B,) notes per row; first: notes of the opening (the same for every row); bos: a BOS goes in front;
    text: None or (B, K, text_dim) caption token states. Gradients flow when called outside no_grad.
    Returns dict: logp (B,), n (B,) scored notes, + ent (B,) summed entropy, + heads (B, n_heads) per-head logp."""
    dev = rows.device
    B, L = rows.shape[:2]
    lens = torch.as_tensor(lens, device=dev)
    t = rows.clone()
    t[torch.arange(L, device=dev)[None] >= lens[:, None]] = 0  # padding: any valid token, never scored
    if bos:
        t = torch.cat([torch.tensor([BOS_PITCH, 0, 0, 0, 0], device=dev).expand(B, 1, 5), t], 1)
        lens, first = lens + 1, first + 1
    tok, prog = t[:, :, :4].clone(), t[:, :, 4]
    drums = prog == DRUM_PROGRAM
    tok[:, :, 2] = torch.where(drums, 0, tok[:, :, 2])
    x = [tok[:, :-1, j] for j in range(4)]
    y = [tok[:, 1:, j].clone() for j in range(4)]
    y[2] = torch.where(drums[:, 1:], -1, y[2])
    cfg = model.config
    kw = {}
    if cfg.n_programs:
        kw['program'] = prog[:, :-1]
        y.append(prog[:, 1:].clone())
    if cfg.cond_inst or cfg.n_density:
        kw['cond'] = (torch.zeros(B, cfg.n_programs or 1, device=dev), torch.zeros(B, dtype=torch.long, device=dev))
    if text is not None:
        kw['text'] = text
    pos = torch.arange(1, t.size(1), device=dev)[None]  # index of each target note in t
    keep = (pos >= first) & (pos < lens[:, None])
    y = [torch.where(keep, v, -1) for v in y]
    tgt = dict(zip(model.head_names, y))
    logits = model.cascade(model.encode(*x, **kw), tgt)
    out = dict(n=keep.sum(1).float())
    heads, ent = [], 0.0
    for name in model.head_names:
        lp = F.log_softmax(logits[name].float(), -1)
        m = tgt[name] != -1
        heads.append(torch.where(m, lp.gather(-1, tgt[name].clamp(min=0)[..., None])[..., 0], 0.0).sum(1))
        if entropy:
            ent = ent + torch.where(m, -(lp.exp() * lp).sum(-1), 0.0).sum(1)
    out['logp'] = torch.stack(heads, 1).sum(1)
    if entropy:
        out['ent'] = ent
    if per_head:
        out['heads'] = torch.stack(heads, 1)
    return out


def load_pairs(d):
    """pairs.npz (+ pairs.jsonl) of a pair directory as a dict; adds lengths for files that predate them."""
    d = Path(d)
    z = dict(np.load(d / 'pairs.npz', allow_pickle=False))
    P, M = z['chosen'].shape[:2]
    for side in ('chosen', 'rejected'):
        z.setdefault(f'{side}_len', np.full(P, M))
    if 'caption' not in z:
        z['caption'] = np.array([''] * P)
    import json
    z['meta'] = [json.loads(line) for line in open(d / 'pairs.jsonl')] if (d / 'pairs.jsonl').exists() else \
        [{}] * P
    return z


def pair_rows(z, i, device):
    """(rows (2, L, 5) [chosen; rejected] with the opening in front, lens (2,), opening length) of pair i."""
    o = z['prompt_tokens'][z['offsets'][i]:z['offsets'][i + 1]]
    lc, lr = int(z['chosen_len'][i]), int(z['rejected_len'][i])
    L = len(o) + max(lc, lr)
    rows = np.zeros((2, L, 5), np.int64)
    rows[0, :len(o) + lc] = np.concatenate([o, z['chosen'][i][:lc]])
    rows[1, :len(o) + lr] = np.concatenate([o, z['rejected'][i][:lr]])
    return torch.from_numpy(rows).to(device), [len(o) + lc, len(o) + lr], len(o)


def caption_states(model, captions, device):
    """{caption: (K, text_dim) token states on the CPU} for the non-empty captions, with the model's own text
    encoder (frozen); the encoder is dropped afterwards."""
    caps = sorted({c for c in captions if c})
    if not caps:
        return {}
    from musicar.text.encoder import model_encoder
    enc = model_encoder(model, device)
    out = {}
    with torch.no_grad():
        for k in range(0, len(caps), 64):
            s = enc.encode(caps[k:k + 64], tokens=True)
            for c, v in zip(caps[k:k + 64], s):
                out[c] = v.to('cpu', torch.bfloat16)
    del enc
    torch.cuda.empty_cache()
    return out
