# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Piano genre classifier from note statistics (soft genre for the v1 pretraining, step 1): trained on the Aria-MIDI
metadata genres, scored on aria_validation. The 16 note features are musicar.data.features (Python) = musicar_tok
census features (Rust), equal to 1e-13 on Galaxy files, so the model applies to any store's census features.

    PYTHONPATH=. .venv/bin/python data_prep/labels/pseudo/piano_genre.py train          # -> results/genre/piano_stats.{pt,json}
    PYTHONPATH=. .venv/bin/python data_prep/labels/pseudo/piano_genre.py apply --npz <usb>/v1/dedup/galaxy_minhash_files.npz \
        --out <usb>/v1/labels/galaxy_genre_piano.f16        # (files, n_classes) float16 probabilities, npz row order

Inputs: data/labels/aria_{train,validation}.features.npz (+ .jsonl genres). Classes: Aria's 10 genres. Files without a
genre are not used. Model: features -> log / standardised inputs (+ major / minor flag) -> MLP (2 x 256) or a linear
softmax; temperature fitted on a held-out 5% of train so the probabilities are calibrated (ECE reported).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # repo root: data_prep.* / musicar.* imports
from musicar.data.features import FIELDS  # noqa: E402
from musicar.data.paths import label_file  # noqa: E402

LABELS = Path('data/labels')
OUT = Path('results/genre')
LOGF = ('seconds', 'n_notes', 'nps', 'ops', 'notes_per_onset')


def inputs(F):
    """(N, 16) features in FIELDS order -> (N, 17) model inputs (no drums column: piano)."""
    F = np.asarray(F, np.float64)
    col = {k: F[:, j] for j, k in enumerate(FIELDS)}
    xs = [np.log1p(np.maximum(col[k], 0)) for k in LOGF]
    xs += [col[k] for k in ('pitch_mean', 'pitch_std', 'pitch_lo', 'pitch_hi', 'vel_mean', 'vel_std', 'key_conf',
                            'tempo_conf')]
    xs += [np.log(np.maximum(col['tempo'], 1.0)), (col['tempo'] <= 0).astype(np.float64)]
    key = col['key']
    xs += [(key >= 12).astype(np.float64), (key < 0).astype(np.float64)]
    return np.stack(xs, 1).astype(np.float32)


def load(split, classes=None):
    z = np.load(label_file(f'aria_{split}', '.features.npz', LABELS))
    F = np.stack([z[k] for k in FIELDS], 1)
    g = {}
    for line in open(label_file(f'aria_{split}', '.jsonl', LABELS)):
        r = json.loads(line)
        if r.get('aria', {}).get('genre'):
            g[r['file']] = r['aria']['genre']
    idx = np.array(sorted(g))
    if classes is None:
        classes = sorted(set(g.values()))
    y = np.array([classes.index(g[i]) for i in idx])
    return inputs(F[idx]), y, classes


class MLP(nn.Module):
    def __init__(self, d, k, hidden, mu, sd):
        super().__init__()
        self.register_buffer('mu', torch.tensor(mu))
        self.register_buffer('sd', torch.tensor(sd))
        self.register_buffer('temp', torch.tensor(1.0))
        layers, h = [], d
        for _ in range(hidden[1]):
            layers += [nn.Linear(h, hidden[0]), nn.GELU()]
            h = hidden[0]
        self.net = nn.Sequential(*layers, nn.Linear(h, k))

    def forward(self, x):
        return self.net((x - self.mu) / self.sd) / self.temp


def metrics(p, y, classes):
    pred = p.argmax(1)
    k = len(classes)
    rec = [float((pred[y == c] == c).mean()) if (y == c).any() else None for c in range(k)]
    prec = [float((y[pred == c] == c).mean()) if (pred == c).any() else None for c in range(k)]
    f1 = [2 * a * b / (a + b) if a and b else 0.0 for a, b in zip(rec, prec)]
    conf = p.max(1)
    bins = np.minimum((conf * 10).astype(int), 9)
    ece = sum(abs((pred[bins == b] == y[bins == b]).mean() - conf[bins == b].mean()) * (bins == b).mean()
              for b in range(10) if (bins == b).any())
    # share of files whose top class reaches 80% precision when thresholded on confidence (option A captions)
    o = np.argsort(-conf)
    hit = np.cumsum(pred[o] == y[o]) / np.arange(1, len(o) + 1)
    ok = np.flatnonzero(hit >= 0.8)
    return dict(acc=float((pred == y).mean()), macro_f1=float(np.mean(f1)), nll=float(-np.log(p[np.arange(len(y)), y]
                + 1e-12).mean()), ece=float(ece), share_at_prec80=float((ok.max() + 1) / len(y)) if len(ok) else 0.0,
                recall={c: r for c, r in zip(classes, rec)}, precision={c: q for c, q in zip(classes, prec)})


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    X, y, classes = load('train')
    Xv, yv, _ = load('validation', classes)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(y))
    cal, tr = perm[:len(y) // 20], perm[len(y) // 20:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    prior = np.bincount(y[tr], minlength=len(classes)) / len(tr)
    out = dict(classes=classes, n_train=int(len(tr)), n_cal=int(len(cal)), n_val=int(len(yv)),
               val_prior=metrics(np.tile(prior, (len(yv), 1)), yv, classes), models={})
    best = None
    for name, hidden in [('linear', (0, 0)), ('mlp', (256, 2))]:
        t = time.time()
        m = MLP(X.shape[1], len(classes), hidden, mu, sd)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
        Xt, yt = torch.tensor(X[tr]), torch.tensor(y[tr])
        steps = args.epochs * (len(tr) // 1024)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
        for ep in range(args.epochs):
            p = torch.randperm(len(tr))
            for a in range(0, len(tr) - 1023, 1024):
                b = p[a:a + 1024]
                loss = nn.functional.cross_entropy(m(Xt[b]), yt[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        with torch.no_grad():                         # temperature on the calibration split
            lc = m(torch.tensor(X[cal]))
            yc = torch.tensor(y[cal])
            ts = np.exp(np.linspace(np.log(0.5), np.log(3), 60))
            nll = [nn.functional.cross_entropy(lc / t_, yc).item() for t_ in ts]
            m.temp.fill_(float(ts[int(np.argmin(nll))]))
            pv = torch.softmax(m(torch.tensor(Xv)), 1).numpy()
        r = metrics(pv, yv, classes)
        r.update(temperature=float(m.temp), seconds=round(time.time() - t, 1))
        out['models'][name] = r
        print(f"{name}: acc {r['acc']:.3f} macro-F1 {r['macro_f1']:.3f} nll {r['nll']:.3f} ece {r['ece']:.3f} "
              f"share@prec80 {r['share_at_prec80']:.3f} ({r['seconds']} s)", flush=True)
        if best is None or r['nll'] < best[1]['nll']:
            best = (name, r, m, hidden)
    out['chosen'] = best[0]
    p = out['models']['val_prior'] = out.pop('val_prior')
    print(f"prior: acc {p['acc']:.3f} nll {p['nll']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best[2].state_dict(), hidden=best[3], d=X.shape[1], classes=classes, fields=FIELDS),
               OUT / 'piano_stats.pt')
    (OUT / 'piano_stats.json').write_text(json.dumps(out, indent=1))
    print(f"chosen {best[0]}; wrote {OUT / 'piano_stats.json'}", flush=True)


def apply(args):
    ck = torch.load(OUT / 'piano_stats.pt')
    m = MLP(ck['d'], len(ck['classes']), ck['hidden'], np.zeros(ck['d'], np.float32), np.ones(ck['d'], np.float32))
    m.load_state_dict(ck['state'])
    F = np.load(args.npz, mmap_mode='r')['feat']
    P = np.zeros((len(F), len(ck['classes'])), np.float16)
    with torch.no_grad():
        for a in range(0, len(F), 1 << 20):
            P[a:a + (1 << 20)] = torch.softmax(m(torch.tensor(inputs(F[a:a + (1 << 20)]))), 1).numpy()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    P.tofile(args.out)
    Path(args.out + '.json').write_text(json.dumps(dict(classes=ck['classes'], rows=len(P), dtype='float16',
                                                        source=str(args.npz), model=str(OUT / 'piano_stats.pt'))))
    print(f'wrote {args.out}: {P.shape}; mean probabilities',
          dict(zip(ck['classes'], P.astype(np.float32).mean(0).round(3).tolist())))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['train', 'apply'])
    ap.add_argument('--npz')
    ap.add_argument('--out')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    train(args) if args.cmd == 'train' else apply(args)


if __name__ == '__main__':
    main()
