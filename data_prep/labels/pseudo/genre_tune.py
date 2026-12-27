# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Genre classifier for piano and multi-instrument files: musicar-L's middle layers fine-tuned on the classification loss.

    M=<checkout with data/>; W=$M/results/genre/tune
    python data_prep/labels/pseudo/genre_tune.py build --root $M --out $W/data.npz            # CPU; needs pyarrow
    python data_prep/labels/pseudo/genre_tune.py frozen --data $W/data.npz --out $W/frozen    # baseline: head only
    python data_prep/labels/pseudo/genre_tune.py train --data $W/data.npz --out $W/tune8_14   # layers 8-14 + head

build: the first --notes notes of labelled files. Multi-instrument: GigaMIDI v2 metadata styles (md5 through the note
hash) of the stores in STORES. Piano: Aria genres, --aria-train random training files. One class list (CLASSES, FOLD);
a file with several genres has a uniform target over them. Splits: GigaMIDI by artist (files without one: by note
hash) 82 / 6 / 12% train / dev / test, training files with the timing + pitch hash of a dev / test file dropped; Aria:
the 12% split piano_probe.py's settings were picked on gives dev and test, the rest gives train.
frozen: layers 7 and 14 mean-pooled, MLP heads (piano_probe.py's recipe). train: blocks up to --last, the first
--freeze of them fixed, mean + attention pooling, linear head; windows of --window notes, transposed by -5..+6
semitones; the checkpoint with the lowest dev loss is kept. Both: temperature from dev, scores on test per source ->
<out>.json, <out>.pt.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
PROBE = '/media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1/probe'
STORES = ('music-stores/gigamidi_heldout_validation', 'b_pairs/gigamidi_v0_train',
          'music-stores/gigamidi_clean_validation')
# class -> the vocabulary ids (musicar.text.vocab GENRE) and Aria genres it takes
FOLD = {
    'classical': 'classical medieval renaissance baroque romanticera modernclassical atonal',
    'soundtrack': 'soundtrack musical', 'game': 'game', 'pop': 'pop', 'rock': 'rock alternative indie grunge rocknroll',
    'metal': 'metal', 'punk': 'punkrock', 'jazz': 'jazz swing', 'blues': 'blues',
    'folk': 'folk traditional celtic bluegrass world', 'country': 'country', 'latin': 'latin',
    'electronic': 'electronic dance house techno trance dnb breakbeat industrial', 'rnb': 'rnb funk disco',
    'hiphop': 'hiphop', 'ambient': 'ambient newage chillout easylistening', 'ragtime': 'ragtime', 'reggae': 'reggae ska',
}
CLASSES = list(FOLD)
CLASS_OF = {g: c for c, v in FOLD.items() for g in v.split()}
SPLITS = ('train', 'dev', 'test')


def fold(ids):
    """Vocabulary ids -> target row (uniform over the classes they fold into), None without a class."""
    ks = sorted({CLASSES.index(CLASS_OF[i]) for i in ids if i in CLASS_OF})
    if not ks:
        return None
    y = np.zeros(len(CLASSES), np.float32)
    y[ks] = 1 / len(ks)
    return y


def split_of(key, dev=0.06, test=0.12):
    """0 train / 1 dev / 2 test from a hash of the group key."""
    import hashlib
    u = int.from_bytes(hashlib.blake2b(str(key).encode(), digest_size=8).digest(), 'big') / 2 ** 64
    return 2 if u < test else 1 if u < test + dev else 0


def build_cmd(args):
    import pandas as pd
    from data_prep.common.hashes import note_hashes
    from musicar.text.captions import gigamidi_ids
    root = Path(args.root)
    h = np.load(root / 'data/gigamidi/gigamidi_hashes.npz')
    o = np.argsort(h['exact'], kind='stable')
    exact, md5 = h['exact'][o], h['md5'][o]
    label = {}
    for r in pd.read_parquet(root / 'data/gigamidi/gigamidi_meta.parquet', columns=['md5', 'artist', 'styles']
                             ).to_dict('records'):
        artist = r['artist'] if isinstance(r['artist'], str) else ''
        ids = gigamidi_ids({'styles': [] if r['styles'] is None else list(r['styles']), 'artist': artist})
        y = fold(ids.get('genre', []) + ids.get('use', []))
        if y is not None:
            label[r['md5']] = (y, ' '.join(sorted(artist.lower().replace(',', ' ').split())))
    toks, progs, ys, split, src, loose = [], [], [], [], [], []
    seen = set()

    def add(t, p, y, s, source, lo):
        toks.append(np.array(t[:args.notes]))
        progs.append(np.array(p[:args.notes]))
        ys.append(y), split.append(s), src.append(source), loose.append(lo)

    for name in STORES:
        d = root / 'data/datasets' / name
        off = np.load(d / 'offsets.npy')
        tok = np.memmap(d / 'tokens.u16', np.uint16, 'r', shape=(int(off[-1]), 4))
        prog = np.memmap(d / 'programs.u8', np.uint8, 'r')
        ids = pd.read_csv(d / 'files.csv', dtype=str).md5.tolist() if (d / 'files.csv').exists() else None
        n0 = len(ys)
        for i in range(len(off) - 1):
            t, p = tok[off[i]:off[i + 1]], prog[off[i]:off[i + 1]]
            if len(t) < 64 or (ids is not None and ids[i] not in label):
                continue
            ex, lo = note_hashes(t, p)
            m = ids[i] if ids is not None else ''
            if not m:
                j = np.searchsorted(exact, np.uint64(ex))
                m = md5[j].hex() if j < len(exact) and exact[j] == np.uint64(ex) else ''
            if m not in label or lo in seen or (p != 128).mean() < 0.2:
                continue
            seen.add(lo)
            y, artist = label[m]
            add(t, p, y, split_of(artist or lo), 0, lo)
        print(f'{name}: {len(ys) - n0:,} labelled files', flush=True)
    held = {lo for lo, s in zip(loose, split) if s}
    keep = [not (s == 0 and lo in held) for lo, s in zip(loose, split)]

    import csv
    with open(root / 'data/aria/aria.csv') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'train']
    files = np.array([i for i, r in enumerate(rows) if r['genre']])
    rec = np.unique([rows[i]['file_id'] for i in files], return_inverse=True)[1]
    dv = (np.random.default_rng(1).random(rec.max() + 1) < 0.12)[rec]
    rng = np.random.default_rng(0)
    tr = rng.choice(files[~dv], args.aria_train, replace=False)
    he = rng.permutation(files[dv])[:args.aria_dev + args.aria_test]
    off = np.load(Path(PROBE) / 'store/aria_train/offsets.npy')
    tok = np.memmap(Path(PROBE) / 'store/aria_train/tokens.u16', np.uint16, 'r', shape=(int(off[-1]), 4))
    want = sorted([(int(i), 0) for i in tr] + [(int(i), 1 if k < args.aria_dev else 2) for k, i in enumerate(he)])
    for i, s in want:
        t = tok[off[i]:off[i + 1]]
        if len(t) >= 64:
            add(t, np.zeros(min(len(t), args.notes), np.uint8), fold([rows[i]['genre']]), s, 1, 0)
            keep.append(True)
    k = np.flatnonzero(keep)
    lens = np.array([len(toks[i]) for i in k])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    y, split, src = np.stack(ys)[k], np.array(split)[k], np.array(src)[k]
    np.savez(out, tokens=np.concatenate([toks[i] for i in k]), programs=np.concatenate([progs[i] for i in k]),
             offsets=np.concatenate([[0], np.cumsum(lens)]), y=y, split=split.astype(np.uint8), src=src.astype(np.uint8),
             classes=np.array(CLASSES))
    for s in (0, 1):
        for q in range(3):
            m = (src == s) & (split == q)
            print(('gigamidi', 'aria')[s], SPLITS[q], f'{m.sum():,}',
                  {c: int(n) for c, n in zip(CLASSES, (y[m] > 0).sum(0)) if n}, flush=True)


class Data:
    def __init__(self, path):
        z = np.load(path)
        self.tok, self.prog, self.off = z['tokens'], z['programs'], z['offsets']
        self.y, self.split, self.src = z['y'], z['split'], z['src']
        self.classes = z['classes'].tolist()

    def batch(self, files, window, rng=None):
        """Padded (tokens, programs, lengths, bos). rng: random window (BOS only at a piece start) and transposition
        of the pitched notes that keeps them in 0..127."""
        wins = []
        for i in files:
            a, b = int(self.off[i]), int(self.off[i + 1])
            s = 0 if rng is None or b - a <= window or rng.random() < 0.5 else int(rng.integers(0, b - a - window + 1))
            wins.append((a + s, min(b, a + s + window), s == 0))
        L = max(b - a for a, b, _ in wins)
        tok, prog = np.zeros((len(wins), L, 4), np.int64), np.zeros((len(wins), L), np.int64)
        for j, (a, b, _) in enumerate(wins):
            tok[j, :b - a], prog[j, :b - a] = self.tok[a:b], self.prog[a:b]
            if rng is not None:
                m = np.flatnonzero(prog[j, :b - a] != 128)
                sh = int(rng.integers(-5, 7))
                if len(m) and tok[j, m, 0].min() + sh >= 0 and tok[j, m, 0].max() + sh <= 127:
                    tok[j, m, 0] += sh
        return tok, prog, np.array([b - a for a, b, _ in wins]), np.array([w[2] for w in wins])


def net_class():
    import torch
    import torch.nn as nn

    class Net(nn.Module):
        """musicar-L's first blocks (float32 from block `freeze` on) -> mean + attention pooling -> class logits."""

        def __init__(self, checkpoint, n_classes, freeze=8, last=14, drop=0.2):
            super().__init__()
            from musicar.model.checkpoint import load_model
            self.lm, _ = load_model(checkpoint, 'cpu', torch.bfloat16)
            self.lm.transformer.h = self.lm.transformer.h[:last + 1]
            for p in self.lm.parameters():
                p.requires_grad_(False)
            self.tuned = [*self.lm.transformer.h[freeze:], self.lm.transformer.ln_f]
            for m in self.tuned:
                m.float()
                for p in m.parameters():
                    p.requires_grad_(True)
            d = self.lm.config.n_embd
            self.query = nn.Linear(d, 4)
            self.norm = nn.LayerNorm(5 * d)
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(5 * d, n_classes))

        def forward(self, tok, prog, lens, bos):
            from musicar.generation.sampling import prompt_inputs
            streams, progs, cond = prompt_inputs(self.lm, tok, prog)
            shift = streams[0].size(1) - tok.size(1)
            h = self.lm.encode(*streams, program=progs, cond=cond).float()
            pos = torch.arange(h.size(1), device=h.device)
            m = (pos >= shift) & (pos < (lens + shift)[:, None])
            mean = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True)
            w = torch.softmax(self.query(h).float().masked_fill(~m[..., None], -1e9), 1)
            att = torch.einsum('btq,btd->bqd', w, h).flatten(1)
            return self.head(self.norm(torch.cat([mean, att], 1)))

    return Net


def average_precision(s, t):
    o = np.argsort(-s, kind='stable')
    h = t[o]
    return float((np.cumsum(h) / np.arange(1, len(h) + 1))[h].mean()) if h.any() else float('nan')


def scores(p, y, classes, prior=None, power=0.0):
    """p: probabilities, y: target rows. acc = the top class is one of the file's genres; nll of the soft target;
    per class: average precision, recall (files with the genre whose top class it is), precision."""
    q = (p / np.maximum(prior, 1e-6) ** power if power else p).argmax(1)
    hit = y[np.arange(len(y)), q] > 0
    conf = p.max(1)
    top = y[np.arange(len(y)), p.argmax(1)] > 0
    b = np.minimum((conf * 10).astype(int), 9)
    per = {}
    for k, c in enumerate(classes):
        t = y[:, k] > 0
        if t.sum() >= 10:
            per[c] = dict(n=int(t.sum()), ap=average_precision(p[:, k], t), recall=float((q[t] == k).mean()),
                          precision=float(t[q == k].mean()) if (q == k).any() else None)
    f1 = [2 * v['recall'] * (v['precision'] or 0) / max(v['recall'] + (v['precision'] or 0), 1e-9) for v in per.values()]
    return dict(n=len(y), acc=float(hit.mean()), nll=float(-(y * np.log(p + 1e-9)).sum(1).mean()),
                macro_f1=float(np.mean(f1)), mean_ap=float(np.mean([v['ap'] for v in per.values()])),
                ece=float(sum(abs(top[b == i].mean() - conf[b == i].mean()) * (b == i).mean()
                              for i in range(10) if (b == i).any())),
                conf80=dict(share=float((conf >= 0.8).mean()),
                            precision=float(top[conf >= 0.8].mean()) if (conf >= 0.8).any() else None), per_class=per)


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def report(D, dev_logits, test_logits, out, extra):
    """Temperature from dev, scores on test for all files and per source; probabilities kept for paired tests."""
    dv, te = np.flatnonzero(D.split == 1), np.flatnonzero(D.split == 2)
    ts = np.exp(np.linspace(np.log(0.5), np.log(4), 80))
    temp = float(min(ts, key=lambda t: -(D.y[dv] * np.log(softmax(dev_logits / t) + 1e-9)).sum(1).mean()))
    p, y = softmax(test_logits / temp), D.y[te]
    prior = D.y[D.split == 0].mean(0)
    r = dict(extra, temperature=temp, prior=prior.tolist())
    for name, m in (('all', np.ones(len(te), bool)), ('gigamidi', D.src[te] == 0), ('aria', D.src[te] == 1)):
        s = r[name] = scores(p[m], y[m], D.classes)
        r[name + '_label'] = scores(p[m], y[m], D.classes, prior, 0.15)
        print(f"{name:9s} n {s['n']:5d} acc {s['acc']:.3f} nll {s['nll']:.3f} macro-F1 {s['macro_f1']:.3f} "
              f"(prior^0.15 {r[name + '_label']['macro_f1']:.3f}) mAP {s['mean_ap']:.3f} ece {s['ece']:.3f} | AP",
              *(f"{c}={v['ap']:.2f}" for c, v in s['per_class'].items()), flush=True)
    Path(str(out) + '.json').write_text(json.dumps(r, indent=1))
    np.savez(str(out) + '.test.npz', prob=p.astype(np.float32), files=te)
    return temp


def frozen_cmd(args):
    import torch
    import torch.nn.functional as F
    from musicar.generation.sampling import prompt_inputs
    from musicar.model.checkpoint import load_model
    from piano_probe import build
    D = Data(args.data)
    cache = Path(str(args.out) + '.emb.npy')
    if not cache.exists():
        lm, _ = load_model(args.checkpoint, 'cuda', torch.bfloat16)
        lm.transformer.h = lm.transformer.h[:15]
        got = {}
        for i in (7, 14):
            lm.transformer.h[i].register_forward_hook(lambda m, a, o, i=i: got.__setitem__(i, o))
        order = np.argsort(-np.diff(D.off), kind='stable')
        E = np.zeros((len(order), 2 * lm.config.n_embd), np.float16)
        t0 = time.time()
        with torch.no_grad():
            for a in range(0, len(order), args.batch):
                f = order[a:a + args.batch]
                tok, prog, lens, _ = D.batch(f, 1024)
                st, pr, cond = prompt_inputs(lm, torch.from_numpy(tok).cuda(), torch.from_numpy(prog).cuda())
                lm.encode(*st, program=pr, cond=cond)
                pos = torch.arange(st[0].size(1), device='cuda')
                hi = torch.tensor(lens, device='cuda')[:, None] + 1
                lo = torch.where(hi > 49, 33, 1)
                m = ((pos >= lo) & (pos < hi))[..., None].float()
                E[f] = torch.cat([(got[i].float() * m).sum(1) / m.sum(1) for i in (7, 14)], 1).half().cpu().numpy()
                if a // args.batch % 200 == 0:
                    print(f'embed {a:,}/{len(order):,} {time.time() - t0:.0f} s', flush=True)
        np.save(cache, E)
        del lm
    E = torch.from_numpy(np.load(cache)).cuda().float()
    tr, dv, te = (torch.tensor(np.flatnonzero(D.split == s), device='cuda') for s in range(3))
    mu, sd = E[tr].mean(0), E[tr].std(0) + 1e-6
    E = (E - mu) / sd
    Y = torch.from_numpy(D.y).cuda()
    lo, states = {1: 0, 2: 0}, []
    for seed in range(3):
        torch.manual_seed(seed)
        m = build(E.size(1), len(D.classes)).cuda()
        steps = 12 * len(tr) // 256
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.1)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
        for _ in range(steps):
            i = tr[torch.randint(0, len(tr), (256,), device='cuda')]
            loss = F.cross_entropy(m(E[i]), Y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        m.eval()
        states.append({k: v.cpu() for k, v in m.state_dict().items()})
        with torch.no_grad():
            for s, i in ((1, dv), (2, te)):
                lo[s] = lo[s] + torch.softmax(m(E[i]), 1).cpu().numpy() / 3
    temp = report(D, np.log(lo[1] + 1e-9), np.log(lo[2] + 1e-9), args.out, dict(kind='frozen'))
    # temp divides the log of the heads' mean probability, before the softmax
    torch.save(dict(states=states, mu=mu.cpu().numpy(), sd=sd.cpu().numpy(), temp=temp, classes=D.classes,
                    layers=['7', '14'], base=args.checkpoint, prior=D.y[D.split == 0].mean(0)), str(args.out) + '.pt')


def train_cmd(args):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(args.seed)
    D = Data(args.data)
    tr, dv, te = (np.flatnonzero(D.split == s) for s in range(3))
    if args.dev_max:
        rng0 = np.random.default_rng(0)
        dv_fast = np.sort(rng0.choice(dv, min(args.dev_max, len(dv)), replace=False))
    net = net_class()(args.checkpoint, len(D.classes), args.freeze, args.last).cuda()
    head = [*net.query.parameters(), *net.norm.parameters(), *net.head.parameters()]
    body = [p for m in net.tuned for p in m.parameters()]
    print(f'trained parameters: trunk {sum(p.numel() for p in body) / 1e6:.0f}M, head '
          f'{sum(p.numel() for p in head) / 1e3:.0f}k; {len(tr):,} train files', flush=True)
    opt = torch.optim.AdamW([dict(params=body, lr=args.lr, weight_decay=0.05),
                             dict(params=head, lr=args.head_lr, weight_decay=0.05)], fused=True)
    per_epoch = len(tr) // args.batch
    steps = args.steps or args.epochs * per_epoch
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, [args.lr, args.head_lr], total_steps=steps, pct_start=0.1)
    rng = np.random.default_rng(args.seed)

    def cuda(b):
        return [torch.from_numpy(x).cuda(non_blocking=True) for x in b]

    @torch.no_grad()
    def predict(files):
        net.eval()
        order = files[np.argsort(-np.diff(D.off)[files], kind='stable')]
        out = {}
        for a in range(0, len(order), args.batch):
            with torch.autocast('cuda', torch.bfloat16):
                lg = net(*cuda(D.batch(order[a:a + args.batch], 1024)))
            out.update(zip(order[a:a + args.batch].tolist(), lg.float().cpu().numpy()))
        net.train()
        return np.stack([out[i] for i in files.tolist()])

    def snapshot():
        return {k: v.detach().to('cpu', torch.bfloat16) for k, v in net.state_dict().items()
                if not k.startswith('lm.') or any(k.startswith(f'lm.transformer.h.{i}.')
                                                  for i in range(args.freeze, args.last + 1)) or '.ln_f.' in k}

    best, best_state, t0, notes, run = 1e9, None, time.time(), 0, []
    order = np.zeros(0, int)
    net.train()
    for step in range(steps):
        if len(order) < args.batch:
            # batches of similar length: shuffled, sorted inside chunks of 50 batches, batches shuffled
            o = rng.permutation(tr)
            L = np.diff(D.off)
            chunks = [c[np.argsort(-L[c], kind='stable')] for c in np.array_split(o, max(1, len(o) // (50 * args.batch)))]
            bs = [c[a:a + args.batch] for c in chunks for a in range(0, len(c) - args.batch + 1, args.batch)]
            order = np.concatenate([bs[i] for i in rng.permutation(len(bs))])
        f, order = order[:args.batch], order[args.batch:]
        b = D.batch(f, args.window, rng)
        with torch.autocast('cuda', torch.bfloat16):
            lg = net(*cuda(b))
        loss = F.cross_entropy(lg.float(), torch.from_numpy(D.y[f]).cuda(), label_smoothing=0.05)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(body + head, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sch.step()
        notes += int(b[2].sum())
        run.append(loss.detach())
        if (step + 1) % 100 == 0 or step + 1 == steps:
            el = time.time() - t0
            print(f'step {step + 1}/{steps} loss {torch.stack(run).mean().item():.3f} {notes / el:,.0f} notes/s '
                  f'{el / 60:.1f} min, left {el / (step + 1) * (steps - step - 1) / 60:.0f} min, '
                  f'{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
            run = []
        if (step + 1) % args.eval_every == 0 or step + 1 == steps:
            v = dv_fast if args.dev_max else dv
            p = softmax(predict(v))
            nll = float(-(D.y[v] * np.log(p + 1e-9)).sum(1).mean())
            acc = float((D.y[v][np.arange(len(v)), p.argmax(1)] > 0).mean())
            print(f'dev @{step + 1}: nll {nll:.4f} acc {acc:.4f}{" *" if nll < best else ""}', flush=True)
            if nll < best and not args.steps:
                best, best_state = nll, snapshot()
    if args.steps:
        return
    ck = dict(state=best_state, temp=1.0, classes=D.classes, freeze=args.freeze, last=args.last, base=args.checkpoint,
              prior=D.y[tr].mean(0))
    torch.save(ck, str(args.out) + '.pt')  # before the scoring: a crash there must not cost the weights
    net.load_state_dict(best_state, strict=False)
    dl, tl = predict(dv), predict(te)
    ck['temp'] = report(D, dl, tl, args.out, dict(kind='tuned', best_dev_nll=best, args=vars(args)))
    torch.save(ck, str(args.out) + '.pt')
    print(f'wrote {args.out}.pt', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['build', 'frozen', 'train'])
    ap.add_argument('--root', default=str(ROOT))
    ap.add_argument('--data')
    ap.add_argument('--out', required=True)
    ap.add_argument('--checkpoint', default=f'{PROBE}/musicar-L')
    ap.add_argument('--notes', type=int, default=1024)
    ap.add_argument('--aria-train', type=int, default=20000)
    ap.add_argument('--aria-dev', type=int, default=1500)
    ap.add_argument('--aria-test', type=int, default=4000)
    ap.add_argument('--freeze', type=int, default=8)
    ap.add_argument('--last', type=int, default=14)
    ap.add_argument('--window', type=int, default=512)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--steps', type=int, default=0, help='> 0: a speed test of this many steps, nothing saved')
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--dev-max', type=int, default=1500)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--head-lr', type=float, default=5e-4)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    dict(build=build_cmd, frozen=frozen_cmd, train=train_cmd)[args.cmd](args)


if __name__ == '__main__':
    main()
