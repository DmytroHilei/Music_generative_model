# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Pilot A4: does a requested key show up in generated pieces?

For each of the 24 keys, --rows pieces of --notes notes are sampled from BOS with the key block of the model's table
vector set to that key (probability 1, every other table unknown), plain sampling. The key of each piece is estimated
from its notes with the estimator that made the training labels (musicar.data.features.key_estimate), so the score
is "the estimator reads back the requested key". Two references:
  none     the same model with every attribute unknown (how often a requested key appears by chance)
  real     held-out pieces of the same length, their opening scored against their own file's key (the most the
           estimator can give on --notes notes)
With --head (a caption -> table head, tools/caption_head/train.py), also caption_en / caption_uk: the same 24 keys
requested by a sentence ('a piano piece in Bb major', "п'єса для фортепіано у сі-бемоль мажорі"), the table vector
made from it by the head, as at generation from a caption.

    .venv-cuda/bin/python tools/pilots/key_steer.py checkpoints/pilot_a4_gk --table-names genre,key \
        [--head results/caption_head/head.pt]

Writes results/pilots/key_steer_<run>.json and prints one line per condition.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from musicar.data.features import key_estimate  # noqa: E402
from musicar.data.loader import BOS_PITCH  # noqa: E402
from musicar.generation.sampling import generate, with_bos  # noqa: E402
from musicar.model.checkpoint import load_model  # noqa: E402

TIME_RESOLUTION = 0.02


EN_TONIC = ('C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B')
UK_TONIC = ('до', 'до-дієз', 'ре', 'мі-бемоль', 'мі', 'фа', 'фа-дієз', 'соль', 'ля-бемоль', 'ля', 'сі-бемоль', 'сі')


def caption_en(k):
    """A plain English request for key k (0..23), the usual flat / sharp spelling."""
    return f'a piano piece in {EN_TONIC[k % 12]} {"minor" if k >= 12 else "major"}'


def caption_uk(k):
    """The same request in Ukrainian (locative: 'у мі мінорі')."""
    return f"п'єса для фортепіано у {UK_TONIC[k % 12]} {'мінорі' if k >= 12 else 'мажорі'}"


def relation(est, want):
    """'exact', 'fifth' (a fifth up or down, same mode), 'relative', 'parallel' or 'other' for key indices 0..23."""
    if est == want:
        return 'exact'
    if est // 12 == want // 12 and (est - want) % 12 in (5, 7):
        return 'fifth'
    if est // 12 != want // 12:
        if est % 12 == want % 12:
            return 'parallel'
        major, minor = (want, est) if want < 12 else (est, want)
        if (minor % 12 - major % 12) % 12 == 9:
            return 'relative'
    return 'other'


def score(pieces, wanted):
    """pieces: list of (pitch, duration bins) arrays; wanted: key index per piece -> shares per relation."""
    out = dict(exact=0, fifth=0, relative=0, parallel=0, other=0, n=0)
    for (pitch, dur), want in zip(pieces, wanted):
        if len(pitch) < 16:
            continue
        est, _ = key_estimate(pitch, dur * TIME_RESOLUTION)
        if est < 0:
            continue
        out[relation(est, int(want))] += 1
        out['n'] += 1
    n = max(out['n'], 1)
    return {k: (v if k == 'n' else round(v / n, 4)) for k, v in out.items()}


def sample(model, tab, notes, temperature, top_p, seed):
    """(B, n_tab) vectors or None -> list of (pitch, duration) arrays of the notes before each row's EOS."""
    B = len(tab) if tab is not None else 0
    device = next(model.parameters()).device
    empty = tuple(torch.zeros(B, 0, dtype=torch.long, device=device) for _ in range(4))
    streams, programs = with_bos(empty, torch.zeros(B, 0, dtype=torch.long, device=device))
    torch.manual_seed(seed)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
        out = generate(model, *streams, max_new_tokens=notes, temperature=temperature, top_p=top_p,
                       programs=programs if model.config.n_programs else None, tab=tab, cuda_graph=False)
    pitch, dur = out[0][:, 1:].cpu().numpy(), out[2][:, 1:].cpu().numpy()
    pieces = []
    for p, d in zip(pitch, dur):
        end = np.flatnonzero(p >= BOS_PITCH)
        n = int(end[0]) if len(end) else len(p)
        pieces.append((p[:n], d[:n]))
    return pieces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint')
    ap.add_argument('--table-names', required=True, help="the run's --table_names, e.g. genre,key")
    ap.add_argument('--tables', default='data/labels/aria_train.tables.npz', help='for the table widths')
    ap.add_argument('--val-store', default='data/cache/ariafrac_validation')
    ap.add_argument('--val-tables', default='data/labels/ariafrac_validation.tables.npz')
    ap.add_argument('--rows', type=int, default=16, help='pieces per key')
    ap.add_argument('--notes', type=int, default=256)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--top-p', type=float, default=0.95)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--head', default=None, help='a caption -> table head (tools/caption_head/train.py): also request '
                    'every key by a caption (EN and UK sentences), the table vector made by the head ("caption")')
    a = ap.parse_args()
    names = [n for n in a.table_names.split(',') if n]
    z = np.load(a.tables)
    widths = [z[n].shape[1] for n in names]
    start = sum(widths[:names.index('key')])
    model, it = load_model(a.checkpoint, device=a.device)
    assert model.config.n_tab == sum(widths), (model.config.n_tab, widths)

    keys = np.repeat(np.arange(24), a.rows)
    tab = torch.zeros(len(keys), sum(widths), device=a.device)
    tab[torch.arange(len(keys)), start + torch.as_tensor(keys)] = 1.0
    res = {'checkpoint': a.checkpoint, 'iter': it, 'table_names': names, 'rows': a.rows, 'notes': a.notes,
           'temperature': a.temperature, 'top_p': a.top_p}
    res['requested'] = score(sample(model, tab, a.notes, a.temperature, a.top_p, a.seed), keys)
    # every attribute unknown: the same pieces count scored against the same requested keys
    res['none'] = score(sample(model, torch.zeros_like(tab), a.notes, a.temperature, a.top_p, a.seed), keys)
    conditions = ['requested', 'none']
    if a.head:
        from musicar.text.encoder import TextEncoder
        from musicar.text.table_head import CaptionTableHead, table_from_captions
        head = CaptionTableHead.load(a.head)
        enc = TextEncoder(head.encoder_name, device='cpu')
        for lang, prompt in (('en', caption_en), ('uk', caption_uk)):
            caps = [prompt(int(k)) for k in keys]
            ctab = table_from_captions(head, enc, caps, names, widths).to(a.device)
            read = ctab[:, start:start + 24]
            res[f'caption_{lang}_examples'] = sorted(set(caps))[:4]
            res[f'caption_{lang}_head_read'] = float(((read.sum(1) > 0) & (read.argmax(1).cpu() == torch.as_tensor(
                keys))).float().mean())
            res[f'caption_{lang}'] = score(sample(model, ctab, a.notes, a.temperature, a.top_p, a.seed), keys)
            conditions.append(f'caption_{lang}')

    # real openings against their file's key
    store = Path(a.val_store)
    off = np.load(store / 'offsets.npy')
    cols = int(round(os.path.getsize(store / 'tokens.u16') / 2 / off[-1]))
    tok = np.memmap(store / 'tokens.u16', dtype=np.uint16, mode='r').reshape(-1, cols)
    file_key = np.load(a.val_tables)['key'].astype(np.float32).argmax(1)
    long = np.flatnonzero(np.diff(off) >= a.notes)[:len(keys)]
    real = [(np.asarray(tok[off[i]:off[i] + a.notes, 0]), np.asarray(tok[off[i]:off[i] + a.notes, 2])) for i in long]
    res['real'] = score(real, file_key[long])

    out = Path('results/pilots')
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'key_steer_{Path(a.checkpoint).name}.json'
    path.write_text(json.dumps(res, indent=1))
    for k in conditions + ['real']:
        print(f'{k:>9}: ' + '  '.join(f'{n} {v}' for n, v in res[k].items()))
    print('written', path)


if __name__ == '__main__':
    main()
