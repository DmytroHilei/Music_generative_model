"""
Piano genre from the model's hidden states (soft genre for the v1 pretraining, step 2): a small head on musicar-L's
mean-pooled layer states (eval/probes/embed_probe.py), trained on the Aria-MIDI genres, scored on aria_validation.

    P=<usb>/v1/probe
    python data_prep/labels/pseudo/piano_probe.py galaxy-sample --n 100000 --out $P/store/galaxy_sample   # CPU, .venv
    python data_prep/labels/pseudo/piano_probe.py embed --store $P/store/aria_train --labels data/labels/aria_train.jsonl \
        --out $P/aria_train.emb                                                                      # GPU
    python data_prep/labels/pseudo/piano_probe.py head --train $P/aria_train.emb --tag 224k                 # -> results/genre
    python data_prep/labels/pseudo/piano_probe.py apply --head results/genre/piano_probe_224k.pt --emb $P/galaxy_sample.emb

galaxy-sample: random kept solo-piano Galaxy files (galaxy_minhash_files.npz, MinHash + pitch rule, basic quality
filters) read from sources.zlib, tokenized in the v0 format the model reads, first --notes notes -> a token store
(tokens.u16, programs.u8, offsets.npy, files.npz = row in the Galaxy index, md5, the file's full note count).
embed: per file the first --notes notes with BOS, layers 7 and 14 mean-pooled over positions >= --skip; written in
parts of --part files to <out>/part_*.npz (resumable), joined into <out>.npz (keys 7, 14, file, + genre with --labels).
head: MLP (dropout 0.3, 512) on --layers, temperature on 10% of train, metrics on the labelled aria_validation files
(data/labels/aria_validation.emb.npz) -> results/genre/piano_probe_<tag>.{pt,json}.
apply: probabilities per file -> <emb>.genre_<tag>.npz and the expected class shares (files; notes if known).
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


def X(z, idx, layers):
    return np.concatenate([z[l][idx].astype(np.float32) for l in layers], 1)


def build(d, k):
    import torch.nn as nn
    return nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, k))


def head(args):
    import torch
    import torch.nn as nn
    from piano_genre import metrics
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    layers = args.layers.split(',')
    t = np.load(args.train)
    from musicar.data.paths import label_file
    v = np.load(label_file('aria_validation', '.emb.npz', ROOT / 'data/labels'))
    g = {}
    for line in open(ROOT / 'data/labels/aria_validation.jsonl'):
        r = json.loads(line)
        if r.get('aria', {}).get('genre'):
            g[r['file']] = r['aria']['genre']
    vi = np.array(sorted(g))
    classes = sorted(set(t['genre'].tolist()) | set(g.values()))
    ytr = np.array([classes.index(x) for x in t['genre']])
    yte = np.array([classes.index(g[i]) for i in vi])
    xtr, xte = X(t, np.arange(len(ytr)), layers), X(v, vi, layers)
    n = len(ytr)
    perm = np.random.default_rng(0).permutation(n)
    cal, tr = perm[:n // 10], perm[n // 10:]
    mu, sd = xtr[tr].mean(0), xtr[tr].std(0) + 1e-6
    T = lambda x: torch.tensor((x - mu) / sd, device=dev)  # noqa: E731
    A, C, B = T(xtr[tr]), T(xtr[cal]), T(xte)
    ya, yc = torch.tensor(ytr[tr], device=dev), torch.tensor(ytr[cal], device=dev)
    m = build(A.shape[1], len(classes)).to(dev)
    steps = args.epochs * max(1, len(tr) // 256)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    m.train()
    for _ in range(steps):
        i = torch.randint(0, len(tr), (256,), device=dev)
        loss = nn.functional.cross_entropy(m(A[i]), ya[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
    m.eval()
    with torch.no_grad():
        lc, lt = m(C), m(B)
        ts = np.exp(np.linspace(np.log(0.5), np.log(8), 80))
        temp = float(ts[int(np.argmin([nn.functional.cross_entropy(lc / x, yc).item() for x in ts]))])
        P = torch.softmax(lt / temp, 1).cpu().numpy()
    r = metrics(P, yte, classes)
    conf, pred = P.max(1), P.argmax(1)
    r.update(temperature=temp, n_train=int(len(tr)), n_val=int(len(yte)), layers=layers, train=str(args.train),
             top2=float((np.argsort(-P, 1)[:, :2] == yte[:, None]).any(1).mean()),
             by_conf={str(th): dict(share=float((conf >= th).mean()),
                                    precision=float((pred[conf >= th] == yte[conf >= th]).mean()))
                      for th in (0.5, 0.7, 0.8, 0.9)},
             val_counts=dict(zip(classes, np.bincount(yte, minlength=len(classes)).tolist())))
    out = ROOT / 'results/genre'
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=m.state_dict(), mu=mu, sd=sd, temp=temp, classes=classes, layers=layers),
               out / f'piano_probe_{args.tag}.pt')
    (out / f'piano_probe_{args.tag}.json').write_text(json.dumps(r, indent=1))
    print(f"head {args.tag}: {len(tr):,} train files, acc {r['acc']:.3f} macro-F1 {r['macro_f1']:.3f} nll {r['nll']:.3f}"
          f" ece {r['ece']:.3f} share@prec80 {r['share_at_prec80']:.3f} top-2 {r['top2']:.3f}", flush=True)
    print(' recall', {c: None if x is None else round(x, 2) for c, x in r['recall'].items()}, flush=True)


def apply(args):
    import torch
    ck = torch.load(args.head, weights_only=False)
    z = np.load(args.emb)
    x = (X(z, np.arange(len(z[ck['layers'][0]])), ck['layers']) - ck['mu']) / ck['sd']
    m = build(x.shape[1], len(ck['classes']))
    m.load_state_dict(ck['state'])
    m.eval()
    with torch.no_grad():
        P = torch.cat([torch.softmax(m(torch.tensor(x[a:a + 65536])) / ck['temp'], 1)
                       for a in range(0, len(x), 65536)]).numpy()
    tag = Path(args.head).stem.replace('piano_probe_', '')
    out = str(args.emb).removesuffix('.npz') + f'.genre_{tag}.npz'
    np.savez(out, prob=P.astype(np.float16), classes=np.array(ck['classes']), src_file=z['src_file'])
    res = dict(files=dict(zip(ck['classes'], P.mean(0).round(4).tolist())),
               conf_ge_0_8=float((P.max(1) >= 0.8).mean()), n=int(len(P)))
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
    ap.add_argument('--layers', default='14')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--head')
    ap.add_argument('--emb')
    args = ap.parse_args()
    dict(embed=embed_cmd, head=head, apply=apply)[args.cmd](args) if args.cmd != 'galaxy-sample' else galaxy_sample(args)


if __name__ == '__main__':
    main()
