# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Piano genre from the model's hidden states (soft genre for the v1 pretraining, step 2): a small head on musicar-L's
mean-pooled layer states (eval/probes/embed_probe.py), trained on the Aria-MIDI genres, scored on aria_validation.

    P=<usb>/v1/probe
    python data_prep/labels/pseudo/piano_probe.py galaxy-sample --n 100000 --out $P/store/galaxy_sample   # CPU, .venv
    python data_prep/labels/pseudo/piano_probe.py embed --store $P/store/aria_train --labels data/labels/aria_train.jsonl \
        --out $P/aria_train.emb                                                                      # GPU
    python data_prep/labels/pseudo/piano_probe.py head --train $P/aria_train.emb --tag 224k_knn             # -> results/genre
    python data_prep/labels/pseudo/piano_probe.py apply --head results/genre/piano_probe_224k_knn.pt --emb $P/galaxy_sample.emb

galaxy-sample: random kept solo-piano Galaxy files (galaxy_minhash_files.npz, MinHash + pitch rule, basic quality
filters) read from sources.zlib, tokenized in the v0 format the model reads, first --notes notes -> a token store
(tokens.u16, programs.u8, offsets.npy, files.npz = row in the Galaxy index, md5, the file's full note count).
embed: per file the first --notes notes with BOS, layers 7 and 14 mean-pooled over positions >= --skip; written in
parts of --part files to <out>/part_*.npz (resumable), joined into <out>.npz (keys 7, 14, file, + genre with --labels).
head: --seeds MLPs (dropout 0.3, 512) on --layers, probabilities averaged, temperature on 10% of train; mixed with the
genre votes of the --k most similar training files (cosine in a whitened PCA space, weight --knn-weight, 0 = off), and
sharpened by a power fitted on the same 10%.
Metrics on the labelled aria_validation files (data/labels/aria_validation.emb.npz) -> results/genre/
piano_probe_<tag>.{pt,json} + .bank.npz (the training files that vote, ~240 MB).
apply: per file prob (calibrated, for the soft genre table), label (index into classes; argmax of prob / class
share^--prior-power, for one genre word: finds more of the rare genres) and nearest_sim (similarity of the closest
training file) -> --out or <emb>.genre_<tag>.npz, and the expected class shares (files; notes if known).
Settings picked on a 12% split of aria_train (26,813 files), not on aria_validation.
"""

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval' / 'probes'), str(Path(__file__).parent)]
USB = '/media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1'


def galaxy_sample(args):
    import musicar_tok
    from musicar.data.features import FIELDS
    z = np.load(args.index)
    bp = np.load(Path(args.index).with_name('galaxy_pitch6.npz'))['best_est']
    col = {k: z['feat'][:, j].astype(np.float64) for j, k in enumerate(FIELDS)}
    bad = ((col['vel_std'] < 1) | (col['seconds'] < 20) | (col['nps'] > 25) | (col['nps'] < 1)
           | (col['pitch_std'] < 4))
    ok = (z['best_est'] < 0.8) & (bp < 0.8) & (z['seg'] == 0) & ~bad
    pool = np.flatnonzero(ok)
    pick = np.sort(np.random.default_rng(args.seed).choice(pool, min(args.n, len(pool)), replace=False))
    pick = pick[np.argsort(z['off'][pick], kind='stable')]
    print(f'galaxy-sample: {len(pick):,} of {len(pool):,} kept piano files', flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    zoff, zsize = z['off'], z['size']  # an NpzFile re-reads the array on every z[...] access
    toks, progs, lens, rows = [], [], [], []
    with open(Path(args.galaxy) / 'sources.zlib', 'rb') as f:
        for a in range(0, len(pick), 2000):
            sel = pick[a:a + 2000]
            datas = []
            for i in sel:
                f.seek(int(zoff[i]))
                datas.append(zlib.decompress(f.read(int(zsize[i]))))
            for i, r in zip(sel, musicar_tok.tokenize_v0_many(datas, multi=True, fallback=lambda d: None)):
                if r is None or len(r[0]) < 64:
                    continue
                toks.append(r[0][:args.notes])
                progs.append(r[1][:args.notes])
                lens.append(len(toks[-1]))
                rows.append(i)
            print(f'  {a + len(sel):,} read, {len(rows):,} kept', flush=True)
    np.concatenate(toks).astype(np.uint16).tofile(out / 'tokens.u16')
    np.concatenate(progs).astype(np.uint8).tofile(out / 'programs.u8')
    np.save(out / 'offsets.npy', np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))
    rows = np.array(rows)
    np.savez(out / 'files.npz', row=rows, md5=z['md5'][rows], notes=z['notes'][rows])
    print(f'wrote {out}: {len(rows):,} files, {int(np.sum(lens)):,} notes', flush=True)


def embed_cmd(args):
    import torch
    from embed_probe import embed
    from musicar.model.checkpoint import load_model
    off = np.load(Path(args.store) / 'offsets.npy')
    genre = None
    if args.labels:
        g = {}
        for line in open(args.labels):
            r = json.loads(line)
            if r.get('aria', {}).get('genre'):
                g[r['file']] = r['aria']['genre']
        files = np.array(sorted(g))
        genre = np.array([g[i] for i in files])
    else:
        files = np.arange(len(off) - 1)
    if args.max_files:
        keep = np.sort(np.random.default_rng(0).choice(len(files), min(args.max_files, len(files)), replace=False))
        files, genre = files[keep], None if genre is None else genre[keep]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model = None
    ea = argparse.Namespace(notes=args.notes, skip=args.skip, windows=1, batch_size=args.batch_size, device='cuda',
                            compile=args.compile, stats=False)
    parts = [(k, a, min(a + args.part, len(files))) for k, a in enumerate(range(0, len(files), args.part))]
    for k, a, b in parts:
        p = out / f'part_{k:04d}.npz'
        if p.exists():
            continue
        if model is None:
            model, it = load_model(args.checkpoint, 'cuda', torch.bfloat16)
            print(f'{args.checkpoint} @{it}; {len(files):,} files in {len(parts)} parts', flush=True)
        fs = files[a:b]
        order = np.argsort(-np.minimum(np.diff(off)[fs], args.notes), kind='stable')
        emb, _ = embed(model, args.store, [{'file': int(fs[i])} for i in order], ea, ['7', '14'])
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        tmp = out / f'part_{k:04d}.tmp.npz'
        np.savez(tmp, **{l: v[inv].astype(np.float16) for l, v in emb.items()})
        tmp.rename(p)
        print(f'part {k + 1}/{len(parts)} done', flush=True)
    data = [np.load(out / f'part_{k:04d}.npz') for k, _, _ in parts]
    extra = {} if genre is None else dict(genre=genre)
    np.savez(str(out) + '.npz', **{l: np.concatenate([d[l] for d in data]) for l in ('7', '14')}, src_file=files,
             **extra)
    print(f'wrote {out}.npz: {len(files):,} files', flush=True)


def build(d, k):
    import torch.nn as nn
    return nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, k))


def neighbour_votes(bank, labels, q, k, n_classes, temp, chunk=1024):
    """Genre votes of the k most similar bank files (unit rows of bank and q, cosine), softmax(similarity / temp)
    weights -> (class shares (N, n_classes), similarity of the nearest file (N,))."""
    import torch
    P, top = [], []
    for b in q.split(chunk):
        v, i = (b @ bank.T).float().topk(min(k, len(bank)), 1)
        P.append(torch.zeros(len(b), n_classes, device=b.device).scatter_add_(1, labels[i], torch.softmax(v / temp, 1)))
        top.append(v[:, 0])
    return torch.cat(P), torch.cat(top)


def blend(p, votes, a, prior, power=1.0, floor=0.1):
    """(1 - a) * p + a * votes, the votes smoothed with floor * class prior; then ^power and renormalised (the average
    of two calibrated guesses is underconfident, power > 1 corrects that)."""
    q = ((1 - a) * p + a * (votes + floor * prior) / (1 + floor)) ** power
    return q / q.sum(1, keepdims=True)


def prior_label(p, prior, power):
    """Class index after dividing by prior^power: 0 = argmax, higher = more rare genres (recall up, precision down)."""
    return (np.asarray(p) / np.maximum(prior, 1e-6) ** power).argmax(1)


def predict(ck, x, dev, bank=None):
    """Probabilities (N, classes) and nearest-file similarity (None without a bank) of a saved head; x = (N, d) float16
    array of the layers in ck['layers']. Heads from before the neighbour votes hold one 'state' and no bank."""
    import torch
    mu, sd = (torch.as_tensor(ck[k], device=dev) for k in ('mu', 'sd'))
    states = ck['states'] if 'states' in ck else [ck['state']]
    ms = []
    for st in states:
        m = build(len(mu), len(ck['classes'])).to(dev)
        m.load_state_dict(st)
        ms.append(m.eval())
    if bank is not None:
        B, L = torch.as_tensor(bank['vec'], device=dev), torch.as_tensor(bank['label'], device=dev).long()
        W = torch.as_tensor(bank['proj'], device=dev)
        prior = torch.as_tensor(ck['prior'], device=dev).float()
    P, top = [], []
    with torch.no_grad():
        for a in range(0, len(x), 16384):
            h = (torch.as_tensor(x[a:a + 16384], device=dev).float() - mu) / sd
            p = sum(torch.softmax(m(h) / ck['temp'], 1) for m in ms) / len(ms)
            if bank is not None:
                q = torch.nn.functional.normalize(h @ W, dim=1).to(B.dtype)
                v, t = neighbour_votes(B, L, q, ck['k'], len(ck['classes']), ck['knn_temp'])
                p = blend(p, v, ck['knn_weight'], prior, ck['power'])
                top.append(t)
            P.append(p)
    return torch.cat(P).cpu().numpy(), torch.cat(top).cpu().numpy() if top else None


def head(args):
    import torch
    import torch.nn as nn
    from musicar.data.paths import label_file
    from piano_genre import metrics
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    root = Path(args.root)
    layers = args.layers.split(',')
    t = np.load(args.train)
    v = np.load(label_file('aria_validation', '.emb.npz', root / 'data/labels'))
    g = {}
    for line in open(label_file('aria_validation', '.jsonl', root / 'data/labels')):
        r = json.loads(line)
        if r.get('aria', {}).get('genre'):
            g[r['file']] = r['aria']['genre']
    vi = np.array(sorted(g))
    genre = t['genre']
    classes = sorted(set(genre.tolist()) | set(g.values()))
    ytr = np.array([classes.index(x) for x in genre])
    yte = np.array([classes.index(g[i]) for i in vi])
    xtr = torch.from_numpy(np.concatenate([t[l].astype(np.float16) for l in layers], 1)).to(dev)
    xte = np.concatenate([v[l][vi].astype(np.float16) for l in layers], 1)
    n, K = len(ytr), len(classes)
    perm = np.random.default_rng(0).permutation(n)
    cal, tr = (torch.tensor(i, device=dev) for i in (perm[:n // 10], perm[n // 10:]))
    s = xtr[tr[:40000]].float()
    mu, sd = s.mean(0), s.std(0) + 1e-6
    y = torch.tensor(ytr, device=dev)
    z = lambda i: (xtr[i].float() - mu) / sd  # noqa: E731
    steps = args.epochs * max(1, len(tr) // args.head_batch)
    states, logits = [], []
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        m = build(xtr.shape[1], K).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
        for _ in range(steps):
            i = tr[torch.randint(0, len(tr), (args.head_batch,), device=dev)]
            loss = nn.functional.cross_entropy(m(z(i)), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            logits.append(torch.cat([m(z(c)) for c in cal.split(16384)]))
        states.append({k: x.cpu() for k, x in m.state_dict().items()})
    ts = np.exp(np.linspace(np.log(0.5), np.log(8), 80))
    nll = [nn.functional.nll_loss((sum(torch.softmax(l / x, 1) for l in logits) / len(logits)).log(), y[cal]).item()
           for x in ts]
    prior = np.bincount(ytr, minlength=K) / n
    ck = dict(states=states, mu=mu.cpu().numpy(), sd=sd.cpu().numpy(), temp=float(ts[int(np.argmin(nll))]),
              classes=classes, layers=layers, prior=prior, prior_power=args.prior_power)
    bank = None
    if args.knn_weight:
        # neighbour space: whitened top principal components of the standardised states; every train file votes
        s = z(tr[:40000])
        _, sv, vh = torch.linalg.svd(s - s.mean(0), full_matrices=False)
        W = vh[:args.knn_dim].T / (sv[:args.knn_dim] / sv[0])
        with torch.no_grad():
            vec = torch.cat([nn.functional.normalize(z(i) @ W, dim=1).half() for i in
                             torch.arange(n, device=dev).split(16384)])
        # calibration files are scored without themselves in the bank, as new files will be
        pc = sum(torch.softmax(l / ck['temp'], 1) for l in logits) / len(logits)
        vc, _ = neighbour_votes(vec[tr], y[tr], vec[cal], args.k, K, args.knn_temp)
        pt = torch.tensor(prior, device=dev).float()
        ck['power'] = float(min(np.arange(0.8, 2.0, 0.02), key=lambda x: nn.functional.nll_loss(
            blend(pc, vc, args.knn_weight, pt, float(x)).log(), y[cal]).item()))
        bank = dict(vec=vec.cpu().numpy(), label=ytr.astype(np.uint8), proj=W.cpu().numpy())
        ck.update(k=args.k, knn_temp=args.knn_temp, knn_weight=args.knn_weight)
        del vec
    P, top = predict(ck, xte, dev, bank)
    r = metrics(P, yte, classes)
    conf, pred = P.max(1), P.argmax(1)
    lab = prior_label(P, prior, args.prior_power)
    rare = metrics(np.eye(K)[lab], yte, classes)
    r.update(temperature=ck['temp'], n_train=int(len(tr)), n_val=int(len(yte)), layers=layers, train=str(args.train),
             seeds=args.seeds, knn=dict(weight=args.knn_weight, k=args.k, temp=args.knn_temp, dim=args.knn_dim,
                                         power=ck.get('power')),
             label=dict(prior_power=args.prior_power, **{k: rare[k] for k in ('acc', 'macro_f1', 'recall', 'precision')}),
             top2=float((np.argsort(-P, 1)[:, :2] == yte[:, None]).any(1).mean()),
             by_conf={str(th): dict(share=float((conf >= th).mean()),
                                    precision=float((pred[conf >= th] == yte[conf >= th]).mean()))
                      for th in (0.5, 0.7, 0.8, 0.9)},
             val_counts=dict(zip(classes, np.bincount(yte, minlength=K).tolist())))
    if top is not None:
        r['nearest_sim_quartiles'] = np.quantile(top, (0.25, 0.5, 0.75)).round(3).tolist()
    out = root / 'results/genre'
    out.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out / f'piano_probe_{args.tag}.pt')
    if bank is not None:
        np.savez(out / f'piano_probe_{args.tag}.bank.npz', **bank)
    (out / f'piano_probe_{args.tag}.json').write_text(json.dumps(r, indent=1))
    print(f"head {args.tag}: {len(tr):,} train files, acc {r['acc']:.3f} macro-F1 {r['macro_f1']:.3f} nll {r['nll']:.3f}"
          f" ece {r['ece']:.3f} share@prec80 {r['share_at_prec80']:.3f} top-2 {r['top2']:.3f}", flush=True)
    print(' recall', {c: None if x is None else round(x, 2) for c, x in r['recall'].items()}, flush=True)
    print(f" label (prior^{args.prior_power}): acc {rare['acc']:.3f} macro-F1 {rare['macro_f1']:.3f} recall",
          {c: None if x is None else round(x, 2) for c, x in rare['recall'].items()}, flush=True)


def apply(args):
    import torch
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ck = torch.load(args.head, map_location='cpu', weights_only=False)
    bank = np.load(Path(args.head).with_suffix('.bank.npz')) if ck.get('knn_weight') else None
    z = np.load(args.emb)
    P, top = predict(ck, np.concatenate([z[l].astype(np.float16) for l in ck['layers']], 1), dev, bank)
    tag = Path(args.head).stem.replace('piano_probe_', '')
    out = str(args.emb).removesuffix('.npz') + f'.genre_{tag}.npz'
    if args.out:
        out = args.out
    extra = {} if top is None else dict(nearest_sim=top.astype(np.float16))
    if 'prior' in ck:
        extra['label'] = prior_label(P, ck['prior'], ck['prior_power']).astype(np.uint8)
    np.savez(out, prob=P.astype(np.float16), classes=np.array(ck['classes']), src_file=z['src_file'], **extra)
    res = dict(files=dict(zip(ck['classes'], P.mean(0).round(4).tolist())),
               conf_ge_0_8=float((P.max(1) >= 0.8).mean()), n=int(len(P)))
    if 'label' in extra:
        res['labels'] = dict(zip(ck['classes'], (np.bincount(extra['label'], minlength=P.shape[1]) / len(P)).round(4)
                                 .tolist()))
    if top is not None:
        res['nearest_sim_quartiles'] = np.quantile(top, (0.25, 0.5, 0.75)).round(3).tolist()
    if args.store and (Path(args.store) / 'files.npz').exists():
        w = np.load(Path(args.store) / 'files.npz')['notes'][z['src_file']].astype(np.float64)[:, None]
        res['notes'] = dict(zip(ck['classes'], ((P * w).sum(0) / w.sum()).round(4).tolist()))
    Path(out.removesuffix('.npz') + '.json').write_text(json.dumps(res, indent=1))
    print(f'apply {tag} -> {out}', json.dumps(res), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['galaxy-sample', 'embed', 'head', 'apply'])
    ap.add_argument('--index', default=f'{USB}/dedup/galaxy_minhash_files.npz')
    ap.add_argument('--galaxy', default=f'{USB}/galaxy_new')
    ap.add_argument('--n', type=int, default=100000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--notes', type=int, default=1024)
    ap.add_argument('--skip', type=int, default=32)
    ap.add_argument('--store')
    ap.add_argument('--labels')
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--part', type=int, default=20000)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--compile', action='store_true', help='embed: torch.compile the blocks that are run')
    ap.add_argument('--checkpoint', default=f'{USB}/probe/musicar-L')
    ap.add_argument('--out')
    ap.add_argument('--train')
    ap.add_argument('--tag', default='20k')
    ap.add_argument('--layers', default='7,14')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--head-batch', type=int, default=512)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--knn-weight', type=float, default=0.3)
    ap.add_argument('--k', type=int, default=20)
    ap.add_argument('--knn-temp', type=float, default=0.03)
    ap.add_argument('--knn-dim', type=int, default=512)
    ap.add_argument('--prior-power', type=float, default=0.15)
    ap.add_argument('--root', default=str(ROOT), help='checkout with data/labels and results/')
    ap.add_argument('--head')
    ap.add_argument('--emb')
    args = ap.parse_args()
    dict(embed=embed_cmd, head=head, apply=apply)[args.cmd](args) if args.cmd != 'galaxy-sample' else galaxy_sample(args)


if __name__ == '__main__':
    main()
