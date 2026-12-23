"""
Genre probabilities (the 18 classes of genre_tune.py) for the training files of the v1 lists: input to the soft genre
table and to the repeat weights.

    PYTHONPATH=. .venv/bin/python data_prep/labels/pseudo/genre_apply.py check                 # = tune8_14.test.npz?
    PYTHONPATH=. .venv/bin/python data_prep/labels/pseudo/genre_apply.py galaxy --out <dir>    # pool + captioned
    PYTHONPATH=. .venv/bin/python data_prep/labels/pseudo/genre_apply.py census --out <dir> [--sources gigamidi,...]

Every file is read as genre_tune.py's predict reads it: the first --notes notes from the piece start (BOS in front),
probability = softmax(logits / the checkpoint's temperature). Default: torch.compile with length buckets + torchao float8
(tensorwise, as in training; needs torchao): 94k notes/s on the laptop RTX 5060 vs 48k compiled bf16 and 33k eager,
test accuracy 0.858 vs 0.856, same top-1 as the saved test predictions on 99.2% of the files.
galaxy: the Galaxy files of galaxy_filter.npz's pool plus the captioned ones, MIDI from sources.zlib, Rust v0 tokens
(multi-instrument, as galaxy_minhash.py).
census: the census training files of the final lists (files.npz in_lists), store by store from the Hub export
(census_pitch.hub_stream); offsets from <census-work>/cache. In the multi-instrument stores (meta programs: true)
tokens.u16 and programs.u8 are separate tar members: the heads of whichever comes first are written in file order
through zstd to --tmp (Discover's token heads: 18.3 GB raw), the second one reads them back in the same order and runs
the classifier. Piano stores: program 0.
Writes <out>/genre_<part>_<k>.npz (pos = position in final_list's combined order, prob float16 (n, 18), classes) and
<out>/done.txt (parts done; a rerun skips them).
"""

import argparse
import json
import subprocess
import sys
import tarfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
from genre_tune import net_class  # noqa: E402

USB = '/media/dmytro-hilei/40B0-A677/musicar/data/datasets'
HOME = '/home/dmytro-hilei/pythonProjects/MusicAutoregresiveModel'


BUCKET = 128   # compiled runs: lengths padded up to a multiple of this, the batch to its full size (few shapes)


class Classifier:
    def __init__(self, ck_path, batch, bf16=False, compile=False, mode=None, fp8=''):
        """bf16: the whole net in bfloat16 (the tuned blocks are float32 in the checkpoint recipe); compile:
        torch.compile with padded shapes (lengths up to a multiple of BUCKET, full batches); fp8: torchao float8
        recipe for the trunk's Linears as in training (musicar.training.fp8, trunk padded to a multiple of 16), with
        compile only."""
        import torch
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        self.net = net_class()(ck['base'], len(ck['classes']), ck['freeze'], ck['last'])
        missing, unexpected = self.net.load_state_dict(ck['state'], strict=False)
        assert not unexpected and all(k.startswith('lm.') for k in missing), (missing[:5], unexpected[:5])
        self.net = self.net.cuda().eval()
        if bf16:
            self.net = self.net.to(torch.bfloat16)
        from musicar.training.fp8 import convert_fp8, fp8_supported
        if fp8 and not (compile and fp8_supported('cuda')):
            print('fp8 off: needs compile and an sm_89+ GPU', flush=True)
            fp8 = ''
        if fp8:
            convert_fp8(self.net.lm.transformer.h, fp8)
            self.net.lm.pad_multiple = 16
        torch._dynamo.config.recompile_limit = 32          # one graph per length bucket (8 at 1024 notes)
        self.fwd = torch.compile(self.net, dynamic=False, mode=mode) if compile else self.net
        self.pad = compile
        self.temp, self.classes, self.batch = float(ck['temp']), list(ck['classes']), batch

    def __call__(self, toks, progs):
        """Probabilities (n, C) float32 for lists of (L_i, 4) token and (L_i,) program arrays, L_i >= 1."""
        import torch
        n = len(toks)
        lens = np.array([len(t) for t in toks])
        order = np.argsort(-lens, kind='stable')
        out = np.zeros((n, len(self.classes)), np.float32)
        with torch.no_grad():
            for a in range(0, n, self.batch):
                idx = order[a:a + self.batch]
                L = int(lens[idx].max())
                B = len(idx)
                if self.pad:
                    L, B = -(-L // BUCKET) * BUCKET, self.batch
                tok = np.zeros((B, L, 4), np.int64)
                prog = np.zeros((B, L), np.int64)
                ln = np.ones(B, np.int64)               # padding rows: one note, result dropped
                for j, i in enumerate(idx):
                    tok[j, :lens[i]], prog[j, :lens[i]] = toks[i], progs[i]
                    ln[j] = lens[i]
                b = [torch.from_numpy(x).cuda(non_blocking=True) for x in (tok, prog, ln, np.ones(B, bool))]
                with torch.autocast('cuda', torch.bfloat16):
                    lg = self.fwd(*b).float() / self.temp
                out[idx] = torch.softmax(lg, 1)[:len(idx)].cpu().numpy()
        return out


class Writer:
    every = 500_000   # files per part

    def __init__(self, out, part, classes):
        self.out, self.part, self.classes, self.k = Path(out), part, classes, 0
        self.pos, self.prob, self.n = [], [], 0

    def add(self, pos, prob):
        self.pos.append(np.asarray(pos, np.int64))
        self.prob.append(prob.astype(np.float16))
        self.n += len(pos)
        if self.n >= self.every:
            self.flush()

    def flush(self):
        if self.pos:
            np.savez(self.out / f'genre_{self.part}_{self.k:03d}.npz', pos=np.concatenate(self.pos),
                     prob=np.concatenate(self.prob), classes=np.array(self.classes))
            self.k, self.pos, self.prob, self.n = self.k + 1, [], [], 0


def done_parts(out):
    p = Path(out) / 'done.txt'
    return set(p.read_text().split()) if p.exists() else set()


def mark_done(out, part):
    with open(Path(out) / 'done.txt', 'a') as f:
        f.write(part + '\n')


def check(args):
    """The test files of genre_tune.py's data.npz through this path; must equal tune8_14.test.npz."""
    clf = Classifier(args.checkpoint, args.batch, compile=not args.eager, fp8=args.fp8)
    z = np.load(args.data)
    ref = np.load(Path(args.checkpoint).with_suffix('.test.npz'))
    files = ref['files'][:args.check_n]
    off, tokens, programs = z['offsets'], z['tokens'], z['programs']   # an NpzFile re-reads an array per access
    toks = [tokens[off[i]:min(off[i + 1], off[i] + args.notes)] for i in files]
    progs = [programs[off[i]:min(off[i + 1], off[i] + args.notes)] for i in files]
    t = time.time()
    p = clf(toks, progs)
    el = time.time() - t
    d = np.abs(p - ref['prob'][:args.check_n])
    print(f'{len(files)} files: max |dp| {d.max():.4f}, mean {d.mean():.5f}, argmax equal '
          f'{(p.argmax(1) == ref["prob"][:args.check_n].argmax(1)).mean():.4f}; '
          f'{sum(len(t) for t in toks) / el:,.0f} notes/s', flush=True)


def galaxy(args):
    import musicar_tok
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if 'galaxy' in done_parts(out):
        print('galaxy: done', flush=True)
        return
    gz = np.load(f'{USB}/v1/dedup/galaxy_minhash_files.npz')
    gf = np.load(args.galaxy_filter)
    assert np.array_equal(gf['md5'], gz['md5'])
    sel = np.flatnonzero(gf['pool'] | (gf['captioned'] & gf['keep']))
    if args.limit:
        sel = sel[:args.limit]
    Nc = int(gz['n_census'])
    off, size = gz['off'], gz['size']
    src = f'{USB}/v1/galaxy_new/sources.zlib'
    clf = Classifier(args.checkpoint, args.batch, compile=not args.eager, fp8=args.fp8)
    w = Writer(out, 'galaxy', clf.classes)
    chunks = [sel[a:a + args.chunk] for a in range(0, len(sel), args.chunk)]

    def load(c):
        o = np.argsort(off[c])
        c = c[o]
        with open(src, 'rb') as f:
            datas = []
            for i in c:
                f.seek(int(off[i]))
                datas.append(zlib.decompress(f.read(int(size[i]))))
        res = musicar_tok.tokenize_v0_many(datas, multi=True, fallback=lambda d: None)
        keep = [(i, r) for i, r in zip(c, res) if r is not None and len(r[0])]
        return (np.array([i for i, _ in keep], np.int64), [r[0][:args.notes] for _, r in keep],
                [r[1][:args.notes] for _, r in keep], len(c) - len(keep))
    t0, n_done, n_bad, notes, wait = time.time(), 0, 0, 0, 0.0
    with ThreadPoolExecutor(1) as ex:
        fut = ex.submit(load, chunks[0]) if chunks else None
        for k in range(len(chunks)):
            tw = time.time()
            rows, toks, progs, bad = fut.result()
            wait += time.time() - tw
            if k + 1 < len(chunks):
                fut = ex.submit(load, chunks[k + 1])
            if len(rows):
                w.add(Nc + rows, clf(toks, progs))
            n_done += len(rows)
            n_bad += bad
            notes += sum(len(t) for t in toks)
            if k % 10 == 0 or k == len(chunks) - 1:
                el = time.time() - t0
                print(f"{time.strftime('%H:%M')} galaxy {n_done:,}/{len(sel):,} files {100 * (k + 1) / len(chunks):.1f}% "
                      f'({n_bad} unreadable), GPU waiting for data {100 * wait / (time.time() - t0):.0f}%, '
                      f'{notes / el:,.0f} notes/s, ETA {el / (k + 1) * (len(chunks) - k - 1) / 3600:.1f} h', flush=True)
    w.flush()
    if not args.limit:
        mark_done(out, 'galaxy')


def census(args):
    from data_prep.dedup.census_pitch import hub_stream
    from data_prep.dedup.minhash_full import SOURCES
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(args.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    cz = np.load(f'{args.census_work}/minhash_full_files.npz')
    stores = [str(s) for s in cz['stores']]
    f = np.load(args.final_files)
    Nc = len(cz['store'])
    assert int((f['source'] < len(SOURCES)).sum()) == Nc
    want_all = f['in_lists'][:Nc]
    done = done_parts(out)
    clf = Classifier(args.checkpoint, args.batch, compile=not args.eager, fp8=args.fp8)
    for source in (args.sources.split(',') if args.sources else SOURCES):
        mine = [s for s in stores if s.rsplit('_', 1)[0] == source and s.endswith('_train')]
        todo = [s for s in mine if f'census_{s}' not in done and want_all[cz['store'] == stores.index(s)].any()]
        if not todo:
            print(f'{source}: done', flush=True)
            continue
        proc, err = hub_stream(source, args.tar.format(source=source) if args.tar else None)
        with tarfile.open(fileobj=proc.stdout, mode='r|') as tf:
            state = {}
            for m in tf:
                parts = m.name.split('/')
                if len(parts) < 3 or parts[-2] not in todo or parts[-1] not in ('tokens.u16', 'programs.u8'):
                    continue
                store, kind = parts[-2], parts[-1]
                meta = json.loads((Path(args.census_work) / 'cache' / store / 'meta.json').read_text())
                local = np.load(Path(args.census_work) / 'cache' / store / 'offsets.npy')
                pos = np.flatnonzero(cz['store'] == stores.index(store))
                assert np.array_equal(cz['sidx'][pos], np.arange(len(pos)))
                want = np.flatnonzero(want_all[pos])            # store indices to label
                rows = np.diff(local)
                head = np.minimum(rows, args.notes)
                width = 8 if kind == 'tokens.u16' else 1
                assert m.size == int(local[-1]) * width, f'{store} {kind}: {m.size} bytes'
                fobj = tf.extractfile(m)
                multi = bool(meta.get('programs'))
                st = state.setdefault(store, {})
                if multi and not st:
                    # first of the two members: the heads of the wanted files in file order, zstd-compressed on disk
                    path = tmp / f'{store}.{kind}.head.zst'
                    zw = subprocess.Popen(['zstd', '-q', '-f', '-1', '-T4', '-o', str(path)], stdin=subprocess.PIPE)
                    wset = np.zeros(len(rows), bool)
                    wset[want] = True
                    j, t0 = 0, time.time()
                    print(f"{time.strftime('%H:%M')} {store}: buffering {kind} heads of {len(want):,} files", flush=True)
                    for i in range(len(rows)):
                        b = fobj.read(int(rows[i]) * width)
                        assert len(b) == int(rows[i]) * width
                        if i % 500_000 == 0 and i:
                            print(f"{time.strftime('%H:%M')} {store}: buffering {100 * i / len(rows):.1f}%, "
                                  f'ETA {(time.time() - t0) / i * (len(rows) - i) / 3600:.1f} h', flush=True)
                        if wset[i]:
                            zw.stdin.write(b[:int(head[i]) * width])
                            j += 1
                    zw.stdin.close()
                    assert zw.wait() == 0, f'{store}: zstd rc {zw.returncode}'
                    st.update(kind=kind, path=path, nbytes=head[want] * width)
                    print(f"{time.strftime('%H:%M')} {store}: {kind} heads of {len(want):,} files buffered, "
                          f'{st["nbytes"].sum() / 1e9:.2f} GB -> {path.stat().st_size / 1e9:.2f} GB', flush=True)
                    continue
                # second member (or a piano store's tokens): classify while reading
                w = Writer(out, f'census_{store}', clf.classes)
                # parts of an interrupted run of this store: whole chunks in file order, so skip their files
                parts = sorted(out.glob(f'genre_census_{store}_*.npz'))
                assert [q.name for q in parts] == [f'genre_census_{store}_{k:03d}.npz' for k in range(len(parts))], parts
                prev = np.concatenate([np.load(q)['pos'] for q in parts]) if parts else np.zeros(0, np.int64)
                w.k, skip = len(parts), 0
                if parts:
                    print(f"{time.strftime('%H:%M')} {store}: {len(prev):,} files already labelled in {len(parts)} parts, "
                          'skipped', flush=True)
                wset = np.zeros(len(rows), bool)
                wset[want] = True
                t0, j, batch_rows, bt, bp, notes, nb = time.time(), 0, [], [], [], 0, 0
                ex, fut, wait = ThreadPoolExecutor(1), None, 0.0   # the classifier runs on chunk k while k + 1 is read
                print(f"{time.strftime('%H:%M')} {store}: classifying {len(want):,} files", flush=True)
                if multi:
                    zr = subprocess.Popen(['zstd', '-dc', str(st['path'])], stdout=subprocess.PIPE)
                for i in range(len(rows)):
                    b = fobj.read(int(rows[i]) * width)
                    assert len(b) == int(rows[i]) * width
                    if not wset[i]:
                        continue
                    h = int(head[i])
                    arr = np.frombuffer(b[:h * width], np.uint16 if width == 8 else np.uint8)
                    if multi:
                        n = int(st['nbytes'][j])
                        other = np.frombuffer(zr.stdout.read(n), np.uint8)
                        assert len(other) == n, (store, j, len(other), n)
                        if kind == 'tokens.u16':
                            tok, prog = arr.reshape(-1, 4), np.asarray(other)
                        else:
                            tok, prog = np.asarray(other).view(np.uint16).reshape(-1, 4), arr
                    else:
                        tok, prog = arr.reshape(-1, 4), np.zeros(h, np.uint8)
                    j += 1
                    if h == 0:
                        continue
                    if skip < len(prev):
                        assert pos[i] == prev[skip], (store, i, skip)
                        skip += 1
                        continue
                    batch_rows.append(pos[i])
                    bt.append(tok.copy())
                    bp.append(prog.copy())
                    notes += h
                    if len(batch_rows) >= args.chunk:
                        t1 = time.time()
                        if fut:
                            w.add(*fut.result())
                        wait += time.time() - t1
                        fut = ex.submit(lambda r=batch_rows, t=bt, p=bp: (r, clf(t, p)))
                        batch_rows, bt, bp = [], [], []
                        el = time.time() - t0
                        nb += 1
                        if nb % 10 == 0:
                            print(f"{time.strftime('%H:%M')} {store}: {j:,}/{len(want):,} files {100 * j / len(want):.1f}% "
                                  f'{notes / el:,.0f} notes/s, waiting for the classifier {100 * wait / el:.0f}%, '
                                  f'ETA {el / max(1, j - skip) * (len(want) - j) / 3600:.1f} h', flush=True)
                if fut:
                    w.add(*fut.result())
                if batch_rows:
                    w.add(batch_rows, clf(bt, bp))
                ex.shutdown()
                w.flush()
                assert j == len(want) and skip == len(prev), (store, j, len(want), skip, len(prev))
                if multi:
                    assert zr.stdout.read(1) == b'' and zr.wait() == 0, f'{store}: buffer read back'
                    st['path'].unlink()
                mark_done(out, f'census_{store}')
                print(f"{time.strftime('%H:%M')} {store}: {j:,} files labelled", flush=True)
        while proc.stdout.read(1 << 20):
            pass
        proc.stdout.close()
        rc = proc.wait()
        if err:
            raise RuntimeError(f'{source}: download failed: {err[0]!r}')
        assert rc == 0, f'{source}: zstd rc {rc}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['check', 'galaxy', 'census'])
    ap.add_argument('--checkpoint', default=f'{HOME}/results/genre/tune/tune8_14.pt')
    ap.add_argument('--data', default=f'{HOME}/results/genre/tune/data.npz')
    ap.add_argument('--out', default=f'{HOME}/data/datasets/v1/genre')
    ap.add_argument('--galaxy-filter', default=f'{HOME}/data/datasets/v1/galaxy_filter/galaxy_filter.npz')
    ap.add_argument('--final-files', default=f'{USB}/v1/final_list_2026-12-22/files.npz')
    ap.add_argument('--census-work', default=f'{USB}/census')
    ap.add_argument('--sources', default='')
    ap.add_argument('--tar', default='', help='local tar path pattern with {source} instead of the Hub')
    ap.add_argument('--tmp', default=f'{USB}/v1/tmp_genre')
    ap.add_argument('--notes', type=int, default=1024)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--eager', action='store_true', help='no torch.compile (compiled: +45%% on the RTX 5060)')
    ap.add_argument('--fp8', default='tensorwise', help="torchao float8 recipe, '' = bf16 (tensorwise: 2x compiled bf16)")
    ap.add_argument('--chunk', type=int, default=4096)
    ap.add_argument('--limit', type=int, default=0, help='galaxy: only the first N files (a test; not marked done)')
    ap.add_argument('--check-n', type=int, default=2000)
    args = ap.parse_args()
    dict(check=check, galaxy=galaxy, census=census)[args.cmd](args)


if __name__ == '__main__':
    main()
