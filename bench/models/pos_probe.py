# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""(From logs/night/pos_probe.py, 2026-12-24.) Loss by position in the piece, no captions, same clean held-out files for every checkpoint: one window of L notes from the file start ('long'),
and 512-note windows every 512 notes, notes 256-512 of each scored ('short'; 'same' = the long pass on those notes). Per-file means -> paired bootstrap over files."""
import sys, json, time; from pathlib import Path
sys.path.insert(0, '.')
import numpy as np, torch, torch.nn.functional as F
from musicar.data.loader import NoteWindowDataset
from musicar.model.checkpoint import load_model
D, L, N, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; paths = dict(x.split('=') for x in sys.argv[5].split(',')); names = list(paths)
S = 'store:data/datasets/music-stores/gigamidi_clean'; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
E = [e for e in (0, 512, 1024, 2048, 4096, 8192) if e <= L]
def data(block): return NoteWindowDataset(S, '.', split='validation', block_size=block, eval_stride=block, special_tokens=True, programs=True, pad_short=True)
big, small = data(L), data(512); long = np.flatnonzero(big.lengths > L); files = long[[int(i * len(long) / N) for i in range(min(N, len(long)))]]
print(len(long), 'files longer than', L, '| used', len(files), '|', dev, flush=True)
@torch.no_grad()
def ce(model, ds, windows, bs):
    ds.windows = np.asarray(windows, np.int64); o = []
    for b in range(0, len(windows), bs):
        it = [ds[i] for i in range(b, min(b + bs, len(windows)))]
        x = [torch.stack([w[0][k] for w in it]).to(dev) for k in range(5)]; y = [torch.stack([w[1][k] for w in it]).to(dev) for k in range(len(it[0][1]))]
        with torch.autocast(dev, torch.bfloat16, enabled=dev == 'cuda'):
            t = dict(zip(model.head_names, y)); lg = model.cascade(model.encode(*x[:4], program=x[4]), t)
        o.append(sum(F.cross_entropy(lg[n].float().transpose(1, 2), t[n], ignore_index=-1, reduction='none') for n in ('pitch', 'velocity', 'duration', 'delta_time')).cpu())
    return torch.cat(o).numpy()
res = json.load(open(out))['res'] if Path(out).exists() else {}
for n in [n for n in names if n not in res]:
    t0 = time.time(); model, it = load_model(f'{D}/{paths[n]}' if D != '-' else paths[n], dev, torch.bfloat16 if dev == 'cuda' else torch.float32); model.config.block_size = L
    a = ce(model, big, [(f, 0) for f in files], 1); r = np.full_like(a, np.nan)
    st = list(range(0, L - 511, 512)); s = ce(model, small, [(f, k) for f in files for k in st], 16).reshape(len(files), len(st), 512)
    for j, k in enumerate(st): lo = 0 if k == 0 else 256; r[:, k + lo:k + 512] = s[:, j, lo:]
    res[n] = {'long': [a[:, x:y].mean(1).tolist() for x, y in zip(E, E[1:])], 'short': [np.nanmean(r[:, x:y], 1).tolist() for x, y in zip(E, E[1:])], 'same': [np.nanmean(np.where(np.isnan(r), np.nan, a)[:, x:y], 1).tolist() for x, y in zip(E, E[1:])]}
    print(f'{n:20s} it {it} heads {model.head_names} {time.time() - t0:.0f}s', flush=True); del model; torch.cuda.empty_cache(); json.dump({'edges': E, 'res': res}, open(out, 'w'))
B = np.random.default_rng(0).integers(0, len(files), (5000, len(files))); ci = lambda d: '%+.3f (%+.3f %+.3f)' % (d.mean(), *np.percentile(d[B].mean(1), [2.5, 97.5]))
print('\npositions         ' + ''.join(f'{x}-{y}'.rjust(12) for x, y in zip(E, E[1:])))
for n in names:
    for k in ('long', 'same', 'short'): print(f'{n[:14]:14s} {k:5s}' + ''.join(f'{np.mean(v):12.3f}' for v in res[n][k]))
for p, q in [x.split(':') for x in sys.argv[6].split(',')]:
    if p in res and q in res: print(f'{p} - {q}:', ' | '.join(ci(np.array(u) - np.array(v)) for u, v in zip(res[p]['long'], res[q]['long'])))
