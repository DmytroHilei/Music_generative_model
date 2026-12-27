# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Piano caption set: labelled Aria files and Galaxy files with a probe genre, written like prepare.py's sets.

    P=tools/caption_pilot/prepare_piano.py; D=results/caption_census3
    .venv/bin/python $P aria --out $D --n 14000            # new folder: files.jsonl, facts.jsonl, reference.jsonl
    .venv/bin/python $P galaxy-store                       # whole-file tokens + features of the Galaxy sample
    .venv/bin/python $P galaxy --out $D --n 8000 --genres <usb>/v1/probe/galaxy_sample.emb.genre_224k.npz

Everything is read from the USB drive and data/labels: no Hub reads.
aria: files of the old aria_train store (tokens: <usb>/v1/probe/store/aria_train, the Hub file as it is) that have an
  Aria genre or a known composer, prepare.py's rules, minus --exclude. Groups = the Aria genre, 'composer only'
  without one. Group quotas follow the square root of the group's pool, so rare genres get more than their share;
  at most --composer-cap files per composer.
galaxy-store: the kept solo-piano Galaxy files of piano_probe.py galaxy-sample (same files, same order) as whole
  files instead of their first 1,024 notes -> <usb>/v1/probe/store/galaxy_sample_full, features -> --labels-dir.
galaxy: files of that store. Genre = the probe's top class where its probability is >= --conf, written as the file's
  label (source and probability in files.jsonl); --quota files per class from those, the rest of --n from files below
  --conf, which get no genre. Only files whose best match to an earlier file is below --dedup-margin in both
  dedup passes (MinHash and the timing-blind pitch rule), so a later, lower threshold still keeps them; both values
  go to files.jsonl. Rows are appended after the folder's last id.
A captioner started with --follow <out>/prepare.log waits for new rows until that log has an 'exit' line.
"""

import argparse
import json
import math
import random
import subprocess
import sys
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
USB = Path('/media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1')


def kit():
    import musicar.text.captions as C
    import prepare as P
    C.MIDICAPS_FULL = 0.0          # reference templates: always the rendered template
    return C, P


def excluded_files(paths, store, n):
    ex = np.zeros(n, bool)
    for path in paths:
        for row in (json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()):
            if row['store'] == store:
                ex[row['file']] = True
    return ex


def sqrt_quotas(count, n):
    """{group: files}: proportional to sqrt(count), no group above its count, summing to n (or to all files)."""
    quota, free, left = {}, dict(count), min(n, sum(count.values()))
    while free:
        lam = (left - sum(quota.values())) / sum(math.sqrt(c) for c in free.values())
        over = [g for g, c in free.items() if lam * math.sqrt(c) >= c]
        if not over:
            break
        for g in over:
            quota[g] = free.pop(g)
    for g, c in free.items():
        quota[g] = int(lam * math.sqrt(c))
    for g in sorted(free, key=lambda g: -count[g])[:left - sum(quota.values())]:      # rounding remainder
        quota[g] += 1
    return quota


def write(args, caps, store_name, store, rows):
    """rows: [(file index, extra files.jsonl fields)] in run order -> the folder's three files (appended if there)."""
    _, P = kit()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    first = sum(1 for _ in open(out / 'files.jsonl')) if (out / 'files.jsonl').exists() else 0

    def one(job):
        k, (i, extra) = job
        tok, prog = store.read(i)
        fid = f'{first + k:05d}'
        file_row = dict(id=fid, store=store_name, file=i, md5=None)
        file_row.update(extra)
        fact = dict(id=fid, facts=P.facts(caps, i, tok, prog, args.max_sections))
        r = random.Random(f'{args.seed}-{i}')
        ref = dict(id=fid, midicaps=None, template_en=caps.caption(i, r, 'en'), template_uk=caps.caption(i, r, 'uk'))
        return file_row, fact, ref

    done = 0
    with ThreadPoolExecutor(args.workers) as ex, open(out / 'files.jsonl', 'a') as ff, \
            open(out / 'facts.jsonl', 'a') as fa, open(out / 'reference.jsonl', 'a') as fr:
        for file_row, fact, ref in ex.map(one, enumerate(rows)):
            ff.write(json.dumps(file_row) + '\n')
            fa.write(json.dumps(fact, ensure_ascii=False) + '\n')
            fr.write(json.dumps(ref, ensure_ascii=False) + '\n')
            done += 1
            if done % 1000 == 0:
                print(f'  {done:,} / {len(rows):,} files', flush=True)
    print(f'wrote {out}: ids {first:05d}-{first + len(rows) - 1:05d} ({len(rows):,} {store_name} files)', flush=True)


def print_rules(P, caps, report, max_seconds):
    print('dropped by each rule (a file can fail several):')
    for name in P.rules(caps.features, max_seconds):
        print(f'  {name:44s} {report[name]:>8,}')


def aria(args):
    C, P = kit()
    from musicar.text import vocab as V
    if (Path(args.out) / 'facts.jsonl').exists():
        raise SystemExit(f'{args.out} has facts.jsonl: aria starts a new folder')
    caps = C.StoreCaptions('aria_train', labels_dir=ROOT / 'data/labels', captions_dir=ROOT / 'data/captions')
    n = len(caps.features['seconds'])
    store = P.LocalStore(args.aria_store, range(n))
    assert len(store.offsets) - 1 == n, (len(store.offsets) - 1, n)
    group, composer = np.full(n, '', object), {}
    for i, row in caps.labels.items():
        a = row.get('aria') or {}
        if a.get('genre') in V.GENRE:
            group[i] = a['genre']
        elif i in caps.artist:                       # no genre: the composer must be one the captions can name
            group[i] = 'composer only'
        if a.get('composer'):
            composer[i] = a['composer']
    ex = excluded_files(args.exclude, 'aria_train', n)
    report = {}
    pool = np.flatnonzero(P.candidates(caps, (group != '') & ~ex, args.max_seconds, report))
    print(f'aria_train: {n:,} files, {int((group != "").sum()):,} with a genre or a known composer, '
          f'{int(ex.sum()):,} excluded from earlier runs')
    print_rules(P, caps, report, args.max_seconds)
    count = Counter(group[pool])
    quota = sqrt_quotas(count, args.n)
    rng = np.random.default_rng(args.seed)
    left, picked, got, per_comp = [int(i) for i in rng.permutation(pool)], [], Counter(), Counter()
    while len(picked) < args.n:
        rest, before = [], len(picked)
        for i in left:
            g, c = group[i], composer.get(i)
            if len(picked) < args.n and got[g] < quota[g] and (c is None or per_comp[c] < args.composer_cap):
                picked.append(i)
                got[g] += 1
                per_comp[c] += c is not None
            else:
                rest.append(i)
        short = args.n - len(picked)
        full = [g for g in count if got[g] >= quota[g]]            # the others ran out of files under the cap
        if not short or not full or (len(picked) == before and before):
            break
        tot = sum(math.sqrt(count[g]) for g in full)
        for g in full:                                             # their shortfall goes to the groups with files left
            quota[g] += math.ceil(short * math.sqrt(count[g]) / tot)
        left = rest
    for g in sorted(count, key=lambda g: -count[g]):
        print(f'  {g:14s} pool {count[g]:>8,}  picked {got[g]:>6,}')
    print(f'composers: {len(per_comp):,} among the picked, {sum(v >= args.composer_cap for v in per_comp.values())} '
          f'at the cap of {args.composer_cap}')
    rng.shuffle(picked)
    rows = [(i, dict(stratum='aria', group=group[i], composer=composer.get(i))) for i in picked]
    write(args, caps, 'aria_train', store, rows)


def galaxy_store(args):
    import musicar_tok
    sample, out = Path(args.galaxy_sample), Path(args.galaxy_store)
    src = np.load(sample / 'files.npz')
    rows = src['row']
    z = np.load(args.index)
    zoff, zsize = z['off'], z['size']                 # an NpzFile re-reads the array on every z[...] access
    out.mkdir(parents=True, exist_ok=True)
    lens = []
    with open(Path(args.galaxy) / 'sources.zlib', 'rb') as f, open(out / 'tokens.tmp', 'wb') as ft, \
            open(out / 'programs.tmp', 'wb') as fp:
        for a in range(0, len(rows), 2000):
            sel, datas = rows[a:a + 2000], []
            for i in sel:
                f.seek(int(zoff[i]))
                datas.append(zlib.decompress(f.read(int(zsize[i]))))
            for i, r in zip(sel, musicar_tok.tokenize_v0_many(datas, multi=True, fallback=lambda d: None)):
                if r is None or len(r[0]) < 64:
                    raise SystemExit(f'Galaxy row {i}: no tokens now, but the sample store has the file')
                np.asarray(r[0]).astype(np.uint16).tofile(ft)
                np.asarray(r[1]).astype(np.uint8).tofile(fp)
                lens.append(len(r[0]))
            print(f'  {a + len(sel):,} / {len(rows):,} files', flush=True)
    (out / 'tokens.tmp').rename(out / 'tokens.u16')
    (out / 'programs.tmp').rename(out / 'programs.u8')
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    np.save(out / 'offsets.npy', off)
    np.savez(out / 'files.npz', row=rows, md5=src['md5'], notes=src['notes'])
    # the same files as the sample store: its rows are the first notes of these
    so = np.load(sample / 'offsets.npy')
    st = np.memmap(sample / 'tokens.u16', np.uint16, 'r', shape=(int(so[-1]), 4))
    ft = np.memmap(out / 'tokens.u16', np.uint16, 'r', shape=(int(off[-1]), 4))
    for i in range(0, len(rows), 97):
        k = int(so[i + 1] - so[i])
        assert np.array_equal(st[so[i]:so[i + 1]], ft[off[i]:off[i] + k]), f'file {i} differs from the sample store'
    print(f'wrote {out}: {len(rows):,} files, {int(off[-1]):,} notes (index says {int(src["notes"].sum()):,}); '
          f'first notes equal the sample store on every 97th file', flush=True)
    subprocess.run([sys.executable, str(ROOT / 'data_prep/labels/computed/song_features.py'), '--stores', str(out),
                    '--out-dir', args.labels_dir, '--workers', str(args.workers)], check=True, cwd=ROOT)


def galaxy(args):
    C, P = kit()
    gstore, labels_dir = Path(args.galaxy_store), Path(args.labels_dir)
    name = gstore.name
    files = np.load(gstore / 'files.npz')
    n = len(files['row'])
    g = np.load(args.genres)
    classes = [str(c) for c in g['classes']]
    prob = np.zeros((n, len(classes)))
    prob[g['src_file']] = g['prob']
    assert len(set(g['src_file'].tolist())) == n, 'the genre file does not cover every file of the store'
    conf, top = prob.max(1), prob.argmax(1)
    sure = conf >= args.conf
    with open(labels_dir / f'{name}.jsonl', 'w') as f:           # the probe's guess in the Aria label format
        for i in np.flatnonzero(sure):
            f.write(json.dumps({'file': int(i), 'aria': {'genre': classes[top[i]]}}) + '\n')
    caps = C.StoreCaptions(name, labels_dir=labels_dir, captions_dir=ROOT / 'data/captions')
    store = P.LocalStore(gstore, range(n))
    ex = excluded_files(args.exclude, name, n)
    mh = np.load(args.index)['best_est'][files['row']]             # best match to an earlier file, census included
    pt = np.load(Path(args.index).with_name('galaxy_pitch6.npz'))['best_est'][files['row']]
    far = (mh < args.dedup_margin) & (pt < args.dedup_margin)
    report = {}
    ok = P.candidates(caps, ~ex & far, args.max_seconds, report)
    print(f'{name}: {n:,} files, probe genre at >= {args.conf}: {int(sure.sum()):,} ({Path(args.genres).name}); '
          f'no earlier match at >= {args.dedup_margin}: {int(far.sum()):,}')
    print_rules(P, caps, report, args.max_seconds)
    quota = {k: int(v) for k, v in (x.split('=') for x in args.quota.split(','))}
    rng = np.random.default_rng(args.seed)
    picked = []
    for c, cname in enumerate(classes):
        pool = np.flatnonzero(ok & sure & (top == c))
        k = min(quota.get(cname, quota.get('*', 0)), len(pool), args.n - len(picked))
        picked += [int(i) for i in rng.choice(pool, k, replace=False)]
        print(f'  {cname:14s} pool {len(pool):>8,}  picked {k:>6,}')
    pool = np.flatnonzero(ok & ~sure)
    k = min(args.n - len(picked), len(pool))
    picked += [int(i) for i in rng.choice(pool, k, replace=False)]
    print(f'  {"no genre":14s} pool {len(pool):>8,}  picked {k:>6,}')
    rng.shuffle(picked)
    rows = [(i, dict(md5=files['md5'][i].decode(), stratum='galaxy',
                     group=classes[top[i]] if sure[i] else 'no genre', galaxy_row=int(files['row'][i]),
                     genre_source=Path(args.genres).name, genre_top=classes[top[i]], genre_prob=round(float(conf[i]), 3),
                     minhash_est=round(float(mh[i]), 3), pitch_est=round(float(pt[i]), 3)))
            for i in picked]
    write(args, caps, name, store, rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['aria', 'galaxy-store', 'galaxy'])
    p.add_argument('--out', default='results/caption_census3')
    p.add_argument('--n', type=int, default=14000)
    p.add_argument('--seed', type=int, default=20261218)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--max-sections', type=int, default=6)
    p.add_argument('--max-seconds', type=int, default=900, help='rule: longest file kept')
    p.add_argument('--exclude', nargs='*', default=[], help="files.jsonl of earlier runs: their files aren't picked")
    p.add_argument('--composer-cap', type=int, default=40, help='aria: most files per composer')
    p.add_argument('--aria-store', default=str(USB / 'probe/store/aria_train'))
    p.add_argument('--galaxy-sample', default=str(USB / 'probe/store/galaxy_sample'))
    p.add_argument('--galaxy-store', default=str(USB / 'probe/store/galaxy_sample_full'))
    p.add_argument('--galaxy', default=str(USB / 'galaxy_new'))
    p.add_argument('--index', default=str(USB / 'dedup/galaxy_minhash_files.npz'))
    p.add_argument('--labels-dir', default=str(USB / 'probe/labels'), help='galaxy: features + probe genre labels')
    p.add_argument('--genres', default=str(USB / 'probe/galaxy_sample.emb.genre_224k.npz'),
                   help='galaxy: piano_probe.py apply output (prob, classes, src_file)')
    p.add_argument('--conf', type=float, default=0.8, help='galaxy: probability from which the genre is a label')
    p.add_argument('--dedup-margin', type=float, default=0.5,
                   help='galaxy: only files with no earlier match at or above this in either dedup pass')
    p.add_argument('--quota', default='classical=2500,soundtrack=1200,pop=1200,jazz=1000,*=400',
                   help='galaxy: most files per probe genre (* = every other class)')
    args = p.parse_args()
    {'aria': aria, 'galaxy-store': galaxy_store, 'galaxy': galaxy}[args.cmd](args)


if __name__ == '__main__':
    main()
