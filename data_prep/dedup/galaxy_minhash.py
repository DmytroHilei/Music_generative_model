# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Near-duplicate (MinHash) pass for the Galaxy files the census doesn't have, against the census and within Galaxy.

    PYTHONPATH=. .venv/bin/python data_prep/dedup/galaxy_minhash.py \
        --galaxy <usb>/v1/galaxy_new --census-work <usb>/census_work --census-sig ~/minhash_full_work \
        --work <usb>/v1/dedup --out results/dedup/galaxy_minhash_2026-12-17.json [--phase all|index|sign|lsh]

Population: the census loose set first (minhash_full.py's 7.15M files, its order), then the Galaxy candidates in
stream order: manifest rows with status stored / not_stored_disk, then the 33k files of recovered_tail.csv that pass
v1_stream's rules and loose-hash tests (STOPPED.md). Every candidate's MIDI is in sources.zlib.

1. index: candidate list (manifest row or tail row, md5, midi offset / size, v0 notes, loose hash).
2. sign: one sequential read of sources.zlib; per file Rust v0 tokens -> census signature (4-grams per program
   stream, first 4,000 notes, 128 x 32-bit one-permutation MinHash: equal to minhash.py's, checked), shingle count,
   16 note features and the 17-byte instrument mask. Resumable per chunk (done list). Checks: v0 notes and loose
   hash equal the manifest's, stored files' signatures equal signatures.u32.
3. lsh: minhash_full.best_earlier over census + Galaxy (42 bands x 3 rows, 8 lags + group first): per file the best
   signature-estimated Jaccard to an earlier file. Census files only see census files, so their results must equal
   minhash_full_files.npz (checked). Calibration on Galaxy -> Galaxy pairs (exact Jaccard from the MIDI); Galaxy ->
   census pairs stay raw (the census tokens are no longer on disk). Cluster caps (keep the first k files of each tree
   of best-earlier links at J >= t) for the A3 decision.

4. pitch (--phase pitch): timing-blind near-duplicates within Galaxy. Shingles = 6-grams of the pitch sequence
   (notes ordered by 60 ms onset bucket, then pitch; first 4,000 notes), same 128-bin MinHash and LSH. Catches
   tempo-scaled copies and re-transcriptions of one recording, which the census shingles (exact 20 ms gaps) miss:
   on a 1M slice, 7,000 files at J >= 0.8 vs 829 (43% of those pairs tempo-scaled, 33% same length). The census
   has no pitch signatures (its tokens are off disk), so this is Galaxy -> earlier Galaxy only.
   Writes <work>/galaxy_pitch.npz (best_est, best_ref in Galaxy positions, n-gram).

Writes --out (json: counts per threshold, ref source, piano-only / with drums / other segments, caps) and
<work>/galaxy_minhash_files.npz (per Galaxy candidate: manifest row, tail row, offsets, notes, best_est, best_ref
(global position: < n_census = census file), features, instruments).
"""

import argparse
import csv
import json
import queue
import sys
import threading
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root: data_prep.* / musicar.* imports
from data_prep.dedup import minhash as mh  # noqa: E402
from data_prep.dedup.minhash_full import SOURCES, best_earlier  # noqa: E402

import musicar_tok                         # noqa: E402
from musicar_tok import census as mc       # noqa: E402

CAND = ('stored', 'not_stored_disk')
N_CENSUS = 7_147_652
NF = 16


# ---------------------------------------------------------------- 1. index

def build_index(args, work):
    import pandas as pd
    p = work / 'galaxy_index.npz'
    if p.exists():
        return dict(np.load(p))
    t = time.time()
    cols = ['md5', 'status', 'notes_v0', 'loose', 'midi_offset', 'midi_size']
    parts, counts, row0 = [], {}, 0
    for df in pd.read_csv(Path(args.galaxy) / 'manifest.csv', usecols=cols, chunksize=2_000_000,
                          dtype=dict(md5=str, status=str, loose=str), keep_default_na=False):
        vc = df['status'].value_counts()
        for k, v in vc.items():
            counts[k] = counts.get(k, 0) + int(v)
        m = df['status'].isin(CAND).to_numpy()
        sub = df[m]
        parts.append(dict(row=np.flatnonzero(m) + row0, stored=(sub['status'] == 'stored').to_numpy(),
                          md5=sub['md5'].to_numpy().astype('S32'), notes=sub['notes_v0'].astype(np.int64).to_numpy(),
                          loose=np.array([int(x, 16) for x in sub['loose']], np.uint64),
                          off=sub['midi_offset'].astype(np.int64).to_numpy(),
                          size=sub['midi_size'].astype(np.int64).to_numpy()))
        row0 += len(df)
        print(f'  manifest {row0:,} rows, {time.time() - t:.0f} s', flush=True)
    idx = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
    idx['tail'] = np.full(len(idx['row']), -1, np.int64)
    print(f'manifest: {row0:,} rows {counts}; {len(idx["row"]):,} candidates', flush=True)

    # tail: rules + loose tests as v1_stream (they were non-duplicates when kept; rules not yet applied)
    from v1_stream import census_loose, contains, v0_rules
    tail = list(csv.DictReader(open(Path(args.galaxy) / 'recovered_tail.csv')))
    census = census_loose(args.census_work)
    seen = set(idx['loose'].tolist())
    with open(Path(args.galaxy) / 'sources.zlib', 'rb') as f:
        a = int(tail[0]['midi_offset'])
        f.seek(a)
        buf = f.read(int(tail[-1]['midi_offset']) + int(tail[-1]['midi_size']) - a)
    datas = [zlib.decompress(buf[int(r['midi_offset']) - a:int(r['midi_offset']) - a + int(r['midi_size'])]) for r in tail]
    v0 = musicar_tok.tokenize_v0_many(datas, multi=True, fallback=lambda d: None)
    tstat, keep = {}, []
    ok = [i for i, r in enumerate(v0) if r is not None]
    toks, progs = [v0[i][0] for i in ok], [v0[i][1] for i in ok]
    offs = np.concatenate([[0], np.cumsum([len(x) for x in toks])]).astype(np.int64)
    c = mc.store_census((np.concatenate(toks), np.concatenate(progs), offs), features=False)
    for k, i in enumerate(ok):
        loose = int(c['loose'][k])
        if contains(census, np.uint64(loose)):
            s = 'dup_census'
        elif loose in seen:
            s = 'dup_self'
        else:
            s = v0_rules(toks[k], progs[k]) or 'candidate'
        tstat[s] = tstat.get(s, 0) + 1
        if s == 'candidate':
            seen.add(loose)
            keep.append((i, len(toks[k]), loose))
    tstat['broken'] = len(tail) - len(ok)
    print(f'tail: {len(tail):,} files {tstat}', flush=True)
    ti = np.array([k[0] for k in keep], np.int64)
    add = dict(row=np.full(len(ti), -1, np.int64), stored=np.zeros(len(ti), bool),
               md5=np.array([tail[i]['md5'] for i in ti], 'S32'), notes=np.array([k[1] for k in keep], np.int64),
               loose=np.array([k[2] for k in keep], np.uint64),
               off=np.array([int(tail[i]['midi_offset']) for i in ti], np.int64),
               size=np.array([int(tail[i]['midi_size']) for i in ti], np.int64), tail=ti)
    idx = {k: np.concatenate([idx[k], add[k]]) for k in idx}
    o = np.argsort(idx['off'], kind='stable')
    assert (o == np.arange(len(o))).all(), 'candidates not in sources.zlib order'
    idx['manifest_counts'] = np.array(json.dumps(counts))
    idx['tail_counts'] = np.array(json.dumps(tstat))
    np.savez(p, **idx)
    print(f'index: {len(idx["row"]):,} Galaxy candidates, {idx["notes"].sum():,} v0 notes, {time.time() - t:.0f} s',
          flush=True)
    return dict(np.load(p))


# ---------------------------------------------------------------- 2. signatures

def open_arrays(work, N, mode):
    shapes = dict(sig=(np.uint32, (N, mh.NBINS)), cnt=(np.int32, (N,)), notes=(np.int32, (N,)),
                  feat=(np.float32, (N, NF)), instr=(np.uint8, (N, 17)))
    out = {}
    for k, (dt, sh) in shapes.items():
        p = work / f'galaxy_{k}.bin'
        if mode == 'w+' and p.exists():
            mode_k = 'r+'
        else:
            mode_k = mode
        out[k] = np.memmap(p, dtype=dt, mode=mode_k, shape=sh)
    return out


def sign(idx, args, work):
    N = len(idx['row'])
    arr = open_arrays(work, N, 'w+')
    done_path = work / 'galaxy_sign_done.txt'
    done = set(int(x) for x in done_path.read_text().split()) if done_path.exists() else set()
    chunks = [(i, a, min(a + args.chunk, N)) for i, a in enumerate(range(0, N, args.chunk))]
    todo = [c for c in chunks if c[0] not in done]
    print(f'signatures: {N:,} files, {len(chunks)} chunks, {len(todo)} to do', flush=True)
    if not todo:
        return
    stored_sig = np.memmap(Path(args.galaxy) / 'signatures.u32', dtype=np.uint32, mode='r').reshape(-1, mh.NBINS)
    with open(Path(args.galaxy) / 'files.csv') as f:
        store_row = {r['md5'].encode(): i for i, r in enumerate(csv.DictReader(f))}

    q = queue.Queue(maxsize=3)

    def reader():
        with open(Path(args.galaxy) / 'sources.zlib', 'rb') as f:
            for cid, a, b in todo:
                lo, hi = int(idx['off'][a]), int(idx['off'][b - 1] + idx['size'][b - 1])
                f.seek(lo)
                q.put((cid, a, b, lo, f.read(hi - lo)))
        q.put(None)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    t0, nd, nbytes, bad = time.time(), 0, 0, dict(tokenize=0, notes=0, loose=0, stored_sig=0, stored_checked=0)
    with open(done_path, 'a') as df:
        while (item := q.get()) is not None:
            cid, a, b, lo, buf = item
            nbytes += len(buf)
            offs_, sizes = idx['off'][a:b] - lo, idx['size'][a:b]
            datas = [zlib.decompress(buf[o:o + s]) for o, s in zip(offs_, sizes)]
            v0 = musicar_tok.tokenize_v0_many(datas, multi=True, fallback=lambda d: None)
            empty = (np.zeros((0, 4), np.uint16), np.zeros(0, np.uint8))
            bad['tokenize'] += sum(r is None for r in v0)
            toks = [(r or empty)[0] for r in v0]
            progs = [(r or empty)[1] for r in v0]
            offs = np.concatenate([[0], np.cumsum([len(x) for x in toks])]).astype(np.int64)
            c = mc.store_census((np.concatenate(toks), np.concatenate(progs), offs), features=True)
            n = np.diff(offs)
            bad['notes'] += int((n != idx['notes'][a:b]).sum())
            bad['loose'] += int((c['loose'] != idx['loose'][a:b]).sum())
            arr['sig'][a:b] = c['signatures']
            arr['cnt'][a:b] = np.minimum(c['shingles'], 2**31 - 1)
            arr['notes'][a:b] = n
            arr['feat'][a:b] = c['features']
            arr['instr'][a:b] = c['instruments']
            for k in np.flatnonzero(idx['stored'][a:b]):
                j = store_row.get(idx['md5'][a + k])
                if j is not None:
                    bad['stored_checked'] += 1
                    bad['stored_sig'] += int(not np.array_equal(stored_sig[j], c['signatures'][k]))
            for m in arr.values():
                m.flush()
            df.write(f'{cid}\n')
            df.flush()
            nd += 1
            if nd % 50 == 0 or nd == len(todo):
                el = time.time() - t0
                print(f"{time.strftime('%H:%M')} {nd}/{len(todo)} chunks, {nbytes / el / 1e6:.1f} MB/s, "
                      f"{el / 60:.1f} min, ETA {el / nd * (len(todo) - nd) / 60:.1f} min | mismatches {bad}", flush=True)
    th.join()
    (work / 'galaxy_sign_checks.json').write_text(json.dumps(bad))
    if bad['notes'] or bad['loose'] or bad['stored_sig']:
        print(f'WARNING: mismatches {bad}', flush=True)


# ---------------------------------------------------------------- 3. LSH + report

def exact_galaxy(idx, args, pairs):
    """Exact Jaccard of Galaxy position pairs (indices into idx), from the MIDI."""
    out = np.zeros(len(pairs))
    with open(Path(args.galaxy) / 'sources.zlib', 'rb') as f:
        def sset(i):
            f.seek(int(idx['off'][i]))
            t, p = musicar_tok.tokenize_v0(zlib.decompress(f.read(int(idx['size'][i]))), multi=True)
            return mc.shingle_set(t, p)
        for k, (a, b) in enumerate(pairs):
            out[k] = mc.jaccard(sset(a), sset(b))
    return out


def cluster_caps(ref, est, t, caps):
    """Keep flags for 'keep the first k files of each tree of best-earlier links with est >= t'."""
    N = len(ref)
    root = np.arange(N)
    link = (est >= t) & (ref >= 0)
    for i in np.flatnonzero(link):                 # refs are earlier, so one forward pass gives the roots
        root[i] = root[ref[i]]
    o = np.argsort(root, kind='stable')            # stable: inside a tree, file order
    r = root[o]
    start = np.ones(N, bool)
    start[1:] = r[1:] != r[:-1]
    rank = np.arange(N) - np.maximum.accumulate(np.where(start, np.arange(N), 0))
    rk = np.empty(N, np.int64)
    rk[o] = rank
    return {k: rk < k for k in caps}


def lsh(idx, args, work):
    Ng = len(idx['row'])
    cz = np.load(Path(args.census_work) / 'minhash_full_files.npz')
    Nc = len(cz['store'])
    assert Nc == N_CENSUS
    N = Nc + Ng
    tag = f'full_n4_cap4000_N{Nc}_c4000x2000000'
    arr = open_arrays(work, Ng, 'r')
    valid = np.concatenate([np.array(np.memmap(Path(args.census_sig) / f'cnt_{tag}.i32', dtype=np.int32, mode='r',
                                               shape=(Nc,))) > 0, np.array(arr['cnt']) > 0])
    cache = work / 'galaxy_lsh_best.npz'
    if cache.exists():                                   # the LSH result of an earlier run (report crashed after it)
        z = np.load(cache)
        best, ref, pairs, t_lsh = z['best'], z['ref'], int(z['pairs']), float(z['t_lsh'])
        print(f'LSH result loaded from {cache}', flush=True)
    else:
        t = time.time()
        S = np.empty((N, mh.NBINS), np.uint32)
        sig = np.memmap(Path(args.census_sig) / f'sig_{tag}.u32', dtype=np.uint32, mode='r', shape=(mh.NBINS, Nc))
        for a in range(0, Nc, 1_000_000):
            b = min(a + 1_000_000, Nc)
            S[a:b] = np.asarray(sig[:, a:b]).T
        del sig
        for a in range(0, Ng, 1_000_000):
            b = min(a + 1_000_000, Ng)
            S[Nc + a:Nc + b] = arr['sig'][a:b]
        print(f'signatures in RAM ({S.nbytes / 2**30:.1f} GiB) in {time.time() - t:.0f} s; {(~valid).sum():,} '
              f'without shingles', flush=True)
        t = time.time()
        best, ref, pairs = best_earlier(S, valid, args.bands, args.rows, args.lags)
        del S
        t_lsh = time.time() - t
        np.savez(cache, best=best, ref=ref, pairs=pairs, t_lsh=t_lsh)
    same = np.array_equal(best[:Nc], cz['best_est']) and np.array_equal(ref[:Nc], cz['best_ref'])
    print(f'LSH {t_lsh / 60:.1f} min, {pairs:,} pairs; census part equal to minhash_full: {same}', flush=True)

    bg, rg = best[Nc:], ref[Nc:]
    notes = np.array(arr['notes'], np.int64)
    instr = np.array(arr['instr'])
    bits = np.unpackbits(instr, axis=1, bitorder='little')[:, :136]
    has_drums = bits[:, 128] > 0
    piano_only = (bits[:, 8:128].sum(1) == 0) & ~has_drums & (bits[:, :8].sum(1) > 0)
    seg = np.where(piano_only, 0, np.where(has_drums, 1, 2))
    seg_names = ['piano_only', 'with_drums', 'other_no_drums']
    ref_src = np.full(Ng, -1, np.int64)                       # census source index, len(SOURCES) = galaxy, -1 none
    inc = (rg >= 0) & (rg < Nc)
    src_of_store = np.array([SOURCES.index(nm.rsplit('_', 1)[0]) for nm in cz['stores']])
    ref_src[inc] = src_of_store[cz['store'][rg[inc]]]
    ref_src[rg >= Nc] = len(SOURCES)

    # calibration on Galaxy -> Galaxy pairs
    t = time.time()
    rng = np.random.default_rng(args.seed)
    elig = np.flatnonzero((bg >= args.min_est) & (rg >= Nc))
    cal = np.sort(rng.choice(elig, min(args.verify, len(elig)), replace=False))
    exact = exact_galaxy(idx, args, list(zip(cal, rg[cal] - Nc)))
    edges = np.round(np.arange(args.min_est, 1.0001, 0.05), 4)
    edges[-1] = 1.0001
    bin_cal = np.digitize(bg[cal], edges) - 1
    share = {th: [None if not (bin_cal == k).any() else round(float((exact[bin_cal == k] >= th).mean()), 4)
                  for k in range(len(edges) - 1)] for th in mh.THRESHOLDS}
    print(f'verified {len(cal):,} Galaxy pairs in {time.time() - t:.0f} s', flush=True)

    def block(m):
        r = dict(files=int(m.sum()), notes=int(notes[m].sum()), thresholds={})
        for th in mh.THRESHOLDS:
            d = m & (bg >= th)
            by = {('census_' + SOURCES[s] if s < len(SOURCES) else 'galaxy'): int(notes[d & (ref_src == s)].sum())
                  for s in range(len(SOURCES) + 1) if (d & (ref_src == s)).any()}
            r['thresholds'][str(th)] = dict(drop_files=int(d.sum()), drop_notes=int(notes[d].sum()),
                                            keep_files=int((m & ~d).sum()), keep_notes=int(notes[m & ~d].sum()),
                                            drop_notes_by_ref=by)
        return r

    res = {'all': block(np.ones(Ng, bool))}
    for k, nm in enumerate(seg_names):
        res[nm] = block(seg == k)
    res['stored_already'] = block(idx['stored'].astype(bool))

    # cluster caps over census + Galaxy at 0.8 (A3): unique notes per group with cap 1 / 2 / 3
    nn_all = np.concatenate([cz['n_notes'], notes])
    src_all = np.concatenate([src_of_store[cz['store']], np.full(Ng, len(SOURCES))])
    caps = {}
    for th in (0.8,):
        keep = cluster_caps(ref, best, th, (1, 2, 3))
        caps[str(th)] = {f'cap{k}': {('galaxy' if s == len(SOURCES) else SOURCES[s]):
                                     int(nn_all[kp & (src_all == s)].sum()) for s in range(len(SOURCES) + 1)}
                         for k, kp in keep.items()}
        for k, kp in keep.items():
            caps[str(th)][f'cap{k}']['total'] = int(nn_all[kp].sum())
    del best, ref

    out = dict(
        what='MinHash near-duplicates of the Galaxy candidates (not in the census at loose hash) vs census + within '
             'Galaxy',
        method=dict(order='census (minhash_full order) > Galaxy stream order', lsh=f'{args.bands} x {args.rows}, '
                    f'{args.lags} lags + group first', dup_rule='dropped at t if an earlier file has est. J >= t',
                    raw='signature estimate (sd ~0.035 at 0.8)', calibration='Galaxy -> Galaxy pairs only'),
        population=dict(census_files=Nc, galaxy_candidates=Ng, galaxy_notes=int(notes.sum()),
                        galaxy_without_shingles=int((~valid[Nc:]).sum()),
                        manifest_counts=json.loads(str(idx['manifest_counts'])),
                        tail_counts=json.loads(str(idx['tail_counts']))),
        checks=dict(census_part_equal=bool(same), sign=json.loads((work / 'galaxy_sign_checks.json').read_text())),
        lsh=dict(pairs=int(pairs), minutes=round(t_lsh / 60, 1)),
        calibration=dict(n=int(len(cal)), bins=edges[:-1].tolist(),
                         n_per_bin=np.bincount(bin_cal, minlength=len(edges) - 1).tolist(), share_exact_ge_t=share),
        results=res, cluster_caps=caps, params=vars(args))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    np.savez(work / 'galaxy_minhash_files.npz', row=idx['row'], tail=idx['tail'], md5=idx['md5'], off=idx['off'],
             size=idx['size'], stored=idx['stored'], notes=notes, best_est=bg, best_ref=rg, ref_src=ref_src, seg=seg,
             feat=np.array(arr['feat']), instr=instr, cal_pos=cal, cal_exact=exact, n_census=Nc)
    for nm, r in res.items():
        print(nm, r['files'], f"{r['notes'] / 1e9:.2f}B notes",
              {th: f"keep {v['keep_notes'] / 1e9:.2f}B" for th, v in r['thresholds'].items()}, flush=True)
    print('caps', json.dumps(caps), flush=True)
    print(f'wrote {args.out}', flush=True)


def pitch_shingles(toks, ng, cap=4000):
    """(fid, h): pitch-sequence ng-gram hashes per file; notes ordered by (60 ms onset bucket, pitch)."""
    L = np.array([min(len(t), cap) for t in toks])
    if L.sum() == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.uint64)
    T = np.concatenate([t[:cap] for t in toks])
    fid = np.repeat(np.arange(len(toks), dtype=np.int64), L)
    on = np.concatenate([np.cumsum(t[:cap, 3].astype(np.int64)) for t in toks]) // 3
    o = np.lexsort((T[:, 0], on, fid))
    pch, f = T[o, 0].astype(np.uint64), fid[o]
    W = len(pch) - ng + 1
    if W <= 0:
        return np.zeros(0, np.int64), np.zeros(0, np.uint64)
    ok = f[:W] == f[ng - 1:]
    h = mh.mix(pch[:W] + mh.GOLD)
    for k in range(1, ng):
        h = mh.mix(h ^ (pch[k:k + W] + np.uint64((int(mh.GOLD) * (k + 1)) % 2**64)))
    return f[:W][ok], h[ok]


def _pitch_chunk(job):
    path, a, offs, sizes, ng = job
    with open(path, 'rb') as f:
        lo = int(offs[0])
        f.seek(lo)
        buf = f.read(int(offs[-1] + sizes[-1]) - lo)
    datas = [zlib.decompress(buf[int(o) - lo:int(o) - lo + int(s)]) for o, s in zip(offs, sizes)]
    empty = np.zeros((0, 4), np.uint16)
    toks = [(r or (empty,))[0] for r in musicar_tok.tokenize_v0_many(datas, multi=True, fallback=lambda d: None)]
    fid, h = pitch_shingles(toks, ng)
    S, cnt = mh.oph(fid, h, len(toks))
    return a, (S & 0xFFFFFFFF).astype(np.uint32), cnt


def pitch(idx, args, work):
    from multiprocessing import Pool
    N = len(idx['row'])
    sig_path, done_path = work / f'galaxy_sigp{args.ngram_pitch}.bin', work / f'galaxy_sigp{args.ngram_pitch}_done.txt'
    sig = np.memmap(sig_path, dtype=np.uint32, mode='r+' if sig_path.exists() else 'w+', shape=(N, mh.NBINS))
    cnt_path = work / f'galaxy_cntp{args.ngram_pitch}.bin'
    cnt = np.memmap(cnt_path, dtype=np.int32, mode='r+' if cnt_path.exists() else 'w+', shape=(N,))
    done = set(int(x) for x in done_path.read_text().split()) if done_path.exists() else set()
    src = str(Path(args.galaxy) / 'sources.zlib')
    jobs = [(src, a, idx['off'][a:a + args.chunk], idx['size'][a:a + args.chunk], args.ngram_pitch)
            for a in range(0, N, args.chunk) if a not in done]
    print(f'pitch signatures: {len(jobs)} chunks to do, {args.workers} workers', flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool, open(done_path, 'a') as df:
        for k, (a, S, c) in enumerate(pool.imap(_pitch_chunk, jobs)):
            sig[a:a + len(S)] = S
            cnt[a:a + len(S)] = np.minimum(c, 2**31 - 1)
            df.write(f'{a}\n')
            if k % 20 == 19 or k == len(jobs) - 1:
                sig.flush()
                cnt.flush()
                df.flush()
                el = time.time() - t0
                print(f"{time.strftime('%H:%M')} {k + 1}/{len(jobs)} chunks, {el / 60:.1f} min, "
                      f"ETA {el / (k + 1) * (len(jobs) - k - 1) / 60:.1f} min", flush=True)
    sig.flush()
    cnt.flush()
    t = time.time()
    S = np.array(sig)
    valid = np.array(cnt) > 0
    best, ref, pairs = best_earlier(S, valid, args.bands, args.rows, args.lags)
    del S
    notes = idx['notes']
    z = np.load(work / 'galaxy_minhash_files.npz')
    bt = z['best_est']
    rep = {}
    for th in mh.THRESHOLDS:
        d = best >= th
        rep[str(th)] = dict(pitch_drop_files=int(d.sum()), pitch_drop_notes=int(notes[d].sum()),
                            census_rule_drop_notes=int(notes[bt >= th].sum()),
                            either_drop_notes=int(notes[d | (bt >= th)].sum()),
                            keep_notes_either=int(notes[~(d | (bt >= th))].sum()))
    np.savez(work / f'galaxy_pitch{args.ngram_pitch}.npz', best_est=best, best_ref=ref, ngram=args.ngram_pitch,
             valid=valid)
    out = dict(what='timing-blind (pitch-sequence) near-duplicates within Galaxy', ngram=args.ngram_pitch,
               files=int(N), notes=int(notes.sum()), without_shingles=int((~valid).sum()), pairs=int(pairs),
               lsh_minutes=round((time.time() - t) / 60, 1), thresholds=rep)
    p = Path(args.out).with_name(Path(args.out).stem + f'_pitch{args.ngram_pitch}.json')
    p.write_text(json.dumps(out, indent=1))
    for th, v in rep.items():
        print(th, {k: (f'{x / 1e9:.3f}B' if 'notes' in k else x) for k, x in v.items()}, flush=True)
    print(f'wrote {p}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--galaxy', default='/media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1/galaxy_new')
    ap.add_argument('--census-work', default='/media/dmytro-hilei/40B0-A677/musicar/data/datasets/census')
    ap.add_argument('--census-sig', default=str(Path.home() / 'minhash_full_work'))
    ap.add_argument('--work', default='/media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1/dedup')
    ap.add_argument('--out', default='results/dedup/galaxy_minhash_2026-12-17.json')
    ap.add_argument('--phase', default='all', choices=['all', 'index', 'sign', 'lsh', 'pitch'])
    ap.add_argument('--chunk', type=int, default=8192)
    ap.add_argument('--bands', type=int, default=42)
    ap.add_argument('--rows', type=int, default=3)
    ap.add_argument('--lags', type=int, default=8)
    ap.add_argument('--min-est', type=float, default=0.4)
    ap.add_argument('--verify', type=int, default=3000)
    ap.add_argument('--seed', type=int, default=20261217)
    ap.add_argument('--ngram-pitch', type=int, default=6)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    idx = build_index(args, work)
    if args.phase in ('all', 'sign'):
        sign(idx, args, work)
    if args.phase in ('all', 'lsh'):
        lsh(idx, args, work)
    if args.phase == 'pitch':
        pitch(idx, args, work)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
