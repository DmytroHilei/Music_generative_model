# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Train and evaluate the caption -> table head (musicar/text/table_head.py) on <dir>/texts.jsonl + emb.npy.

    MUSICAR_CACHE=... python tools/caption_head/train.py --dir results/caption_head \
        --key-table <labels>/aria_train.tables.npz

Evaluation on the held-out texts, per kind (short / medium / long / template / midicaps / synth, each also with
typos) and language:
  key   named: share predicted present / share with the exact key; not named: share wrongly predicted present
  genre named: share predicted present / share whose top class is one of the named ones; not named: false present
Then a list of hand-written prompts (EN / UK, typos) with what the head reads from them.
Writes <dir>/head.pt (CaptionTableHead.save, with the metrics) and <dir>/eval.md.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from musicar.text.table_head import ARIA_GENRES, CLASSIFIER_GENRES, KEY_NAMES, CaptionTableHead, key_templates, \
    parse_genres  # noqa: E402

PROMPTS = [  # (text, intended key or None, intended genre or None)
    ('sad piano piece in E minor', 'E minor', None), ('jazzy tune in B flat major', 'A# major', 'jazz'),
    ('epic film score in d minor', 'D minor', 'soundtrack'), ('calm ambient pads', None, 'ambient'),
    ('rock ballad in A major with guitar', 'A major', 'rock'), ('classcal piano sonata in C mjaor', 'C major', 'classical'),
    ('something happy', None, None), ('lofi beat in F#m', 'F# minor', None), ('a piece in a minor key', None, None),
    ('pop song in Eb major', 'D# major', 'pop'), ('ragtime piano', None, 'ragtime'), ('waltz in A minor', 'A minor', None),
    ('Blues shuffle in G major', 'G major', 'blues'), ('dreamy synth music', None, None),
    ('сумна мелодія для фортепіано в мі мінорі', 'E minor', None), ('джаз у сі-бемоль мажорі', 'A# major', 'jazz'),
    ('епічний саундтрек ре мінор', 'D minor', 'soundtrack'), ('спокійний ембієнт', None, 'ambient'),
    ('рок балада ля мажор з гітарою', 'A major', 'rock'), ('класична музика до мажор', 'C major', 'classical'),
    ('щось веселе', None, None), ('поп пісня мі-бемоль мажор', 'D# major', 'pop'),
    ('фортепяно у сол мінорі', 'G minor', None), ('техно з синтезатором', None, None),
]


def metrics(head, X, key, genre, idx):
    with torch.no_grad():
        o = head(X[idx])
    kp, gp = torch.sigmoid(o['key_present']) > 0.5, torch.sigmoid(o['genre_present']) > 0.5
    k, g = key[idx], genre[idx]
    has_k, has_g = k >= 0, g.sum(1) > 0
    top_g = o['genre'].argmax(1)
    r = dict(n=len(idx), n_key=int(has_k.sum()), n_genre=int(has_g.sum()))
    if has_k.any():
        r['key_found'] = float(kp[has_k].float().mean())
        r['key_exact'] = float((kp & (o['key'].argmax(1) == k))[has_k].float().mean())
    if (~has_k).any():
        r['key_false'] = float(kp[~has_k].float().mean())
    if has_g.any():
        r['genre_found'] = float(gp[has_g].float().mean())
        r['genre_right'] = float((gp & (g.gather(1, top_g[:, None])[:, 0] > 0))[has_g].float().mean())
    if (~has_g).any():
        r['genre_false'] = float(gp[~has_g].float().mean())
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', required=True)
    p.add_argument('--key-table', required=True, help="the model's training key table (for the key templates)")
    p.add_argument('--epochs', type=int, default=12)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--batch', type=int, default=2048)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--no-prompts', action='store_true', help='skip the hand-written prompts (no encoder load)')
    p.add_argument('--genres', choices=['aria', 'classifier'], default='aria',
                   help="genre classes: 'aria' (the 10 of texts.jsonl, V3's tables) or 'classifier' (the 18 of the genre "
                        "classifier, Polyhymnia's table: every text's genres parsed again with their words)")
    p.add_argument('--out', default=None, help='head file (default <dir>/head.pt; eval.md next to it)')
    a = p.parse_args()
    classes = CLASSIFIER_GENRES if a.genres == 'classifier' else ARIA_GENRES
    torch.manual_seed(a.seed)
    d = Path(a.dir)
    rows = [json.loads(l) for l in open(d / 'texts.jsonl')]
    X = torch.from_numpy(np.load(d / 'emb.npy').astype(np.float32))
    key = torch.tensor([r['key'] for r in rows])
    genre = torch.zeros(len(rows), len(classes))
    for i, r in enumerate(rows):
        for g in (r['genres'] if a.genres == 'aria' else parse_genres(r['text'], classes)):
            genre[i, classes.index(g)] = 1.0
    print(f'genres ({a.genres}): {int((genre.sum(1) > 0).sum()):,} of {len(rows):,} texts name one; '
          + ', '.join(f'{c} {int(genre[:, j].gt(0).sum()):,}' for j, c in enumerate(classes)), flush=True)
    train = torch.tensor([i for i, r in enumerate(rows) if r['split'] == 'train'])
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        if r['split'] == 'eval':
            groups[(r['kind'], r['lang'])].append(i)
    templates = key_templates(np.load(a.key_table)['key'].astype(np.float32))
    head = CaptionTableHead(dim=X.shape[1], genres=classes, templates=templates,
                            encoder=json.loads((d / 'emb.json').read_text())['encoder'])
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(train) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    head.train()
    for ep in range(a.epochs):
        perm = train[torch.randperm(len(train))]
        tot = 0.0
        for b in range(0, len(perm), a.batch):
            i = perm[b:b + a.batch]
            o = head(X[i])
            k, g = key[i], genre[i]
            hk, hg = k >= 0, g.sum(1) > 0
            loss = F.binary_cross_entropy_with_logits(o['key_present'], hk.float()) \
                + F.binary_cross_entropy_with_logits(o['genre_present'], hg.float())
            if hk.any():
                loss = loss + F.cross_entropy(o['key'][hk], k[hk])
            if hg.any():
                tg = g[hg] / g[hg].sum(1, keepdim=True)
                loss = loss - (tg * F.log_softmax(o['genre'][hg], -1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(i)
        print(f'epoch {ep + 1}: loss {tot / len(train):.4f}', flush=True)
    head.eval()

    lines = ['| kind | lang | n | key named | found | exact | false when not named | genre named | found | right | '
             'false when not named |', '|' + '---|' * 12]
    res = {}
    for (kind, lang), idx in sorted(groups.items()):
        m = metrics(head, X, key, genre, torch.tensor(idx))
        res[f'{kind}/{lang}'] = m
        f = lambda x: f'{m[x]:.3f}' if x in m else '-'  # noqa: E731
        lines.append(f"| {kind} | {lang} | {m['n']} | {m['n_key']} | {f('key_found')} | {f('key_exact')} | "
                     f"{f('key_false')} | {m['n_genre']} | {f('genre_found')} | {f('genre_right')} | {f('genre_false')} |")
    print('\n'.join(lines))

    plines = []
    if not a.no_prompts:
        from musicar.text.encoder import TextEncoder
        enc = TextEncoder(head.encoder_name, device='cpu')
        vec = enc.encode([t for t, _, _ in PROMPTS])
        with torch.no_grad():
            o = head(vec)
        ok = 0
        plines = ['| prompt | wanted key | read key (p present) | wanted genre | read genre (p present) |',
                  '|---|---|---|---|---|']
        for j, (t, wk, wg) in enumerate(PROMPTS):
            pk, pg = float(torch.sigmoid(o['key_present'][j])), float(torch.sigmoid(o['genre_present'][j]))
            rk = KEY_NAMES[int(o['key'][j].argmax())] if pk > 0.5 else None
            rg = classes[int(o['genre'][j].argmax())] if pg > 0.5 else None
            ok += (rk == wk) + (rg == wg)
            plines.append(f'| {t} | {wk or "-"} | {rk or "-"} ({pk:.2f}) | {wg or "-"} | {rg or "-"} ({pg:.2f}) |')
        plines.append(f'\n{ok} of {2 * len(PROMPTS)} key / genre readings as intended')
        print('\n'.join(plines))
    out = Path(a.out) if a.out else d / 'head.pt'
    head.save(out, metrics=res, key_table=a.key_table, n_train=len(train), genre_classes=a.genres)
    (out.parent / f'{out.stem}_eval.md' if a.out else d / 'eval.md').write_text('\n'.join(lines + [''] + plines) + '\n')
    print('written', out)


if __name__ == '__main__':
    main()
