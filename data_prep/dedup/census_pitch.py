"""
Timing-blind (pitch-sequence) near-duplicates over the WHOLE census plus the Galaxy files, A10 of the retrain plan.
The census tokens are off disk, so `sign` streams each census export tar from the Hub (nothing is saved) and signs
its stores with the same pitch 6-gram MinHash as galaxy_minhash.py's pitch phase (notes by 60 ms onset bucket, then
pitch; first 4,000 notes; 128 x 32-bit one-permutation MinHash).

    PYTHONPATH=. .venv/bin/python data_prep/dedup/census_pitch.py sign [--sources gigamidi,discover,...]
    PYTHONPATH=. .venv/bin/python data_prep/dedup/census_pitch.py lsh [--galaxy-set filtered|all]
    PYTHONPATH=. .venv/bin/python data_prep/dedup/census_pitch.py sign --tar <local stores_X.tar.zst> ...  # no Hub

sign: per source, Hub file stores_<source>.tar.zst -> zstd -dc -> tar stream; each <store>/tokens.u16 member is read
file by file with the offsets of <census-work>/cache/<store>/offsets.npy (the tar's own offsets.npy comes after the
tokens and is checked against them). Positions = minhash_full_files.npz order (census first-copy order). Writes
<work>/census_sigp6.bin (Nc x 128 uint32), census_cntp6.bin (Nc int32, shingle counts), census_sigp6_done.txt
(stores done; a rerun skips them, a source is re-streamed only if one of its stores is missing).

lsh: census signatures, then the Galaxy pitch signatures (galaxy_sigp6.bin) of --galaxy-set (filtered = keep of
galaxy_filter.npz, all = every candidate), in Galaxy order; minhash_full.best_earlier (42 bands x 3 rows, 8 lags +
group first). Writes <work>/pitch_full.npz with best_est / best_ref in final_list.py's combined order (census
positions, then Nc + Galaxy candidate index; ref -1 = none; Galaxy files outside the set: est 0, in_pop False) and
results json: Galaxy files with an earlier census twin (train / held-out), census files with an earlier pitch twin.
"""

import argparse
import io
import json
import subprocess
import sys
import tarfile
import threading
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_prep.dedup import minhash as mh  # noqa: E402
from data_prep.dedup.galaxy_minhash import pitch_shingles  # noqa: E402
from data_prep.dedup.minhash_full import SOURCES, SPLITS, best_earlier  # noqa: E402

USB = '/media/dmytro-hilei/40B0-A677/musicar/data/datasets'
REPO = 'Dimitri-206265/musicar-census-export'
CAP = 4000


def _sign_chunk(job):
    a, toks = job
    fid, h = pitch_shingles(toks, 6, CAP)
    S, cnt = mh.oph(fid, h, len(toks))
    return a, (S & 0xFFFFFFFF).astype(np.uint32), cnt


def bounded(pool, jobs, window):
    """Results of _sign_chunk over jobs in order, at most `window` chunks read ahead (Pool.imap reads all)."""
    from collections import deque
    q = deque()
    for job in jobs:
        q.append(pool.apply_async(_sign_chunk, (job,)))
        if len(q) >= window:
            yield q.popleft().get()
    while q:
        yield q.popleft().get()


def hub_stream(source, tar):
    """zstd -dc process whose stdout is the tar stream of stores_<source>.tar.zst (Hub or a local file)."""
    if tar:
        return subprocess.Popen(['zstd', '-dc', tar], stdout=subprocess.PIPE), None
    import httpx
    from huggingface_hub import get_token, hf_hub_url
    url = hf_hub_url(REPO, f'stores_{source}.tar.zst', repo_type='dataset')
    p = subprocess.Popen(['zstd', '-dc'], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    err = []

    def feed():
        # plain streamed GET (HfFileSystem's range reads ran at ~0.2 MB/s here); a dropped connection resumes with Range
        n, tries = 0, 0
        try:
            while True:
                n0 = n
                head = {'Authorization': f'Bearer {get_token()}'}
                if n:
                    head['Range'] = f'bytes={n}-'
                try:
                    with httpx.stream('GET', url, headers=head, follow_redirects=True, timeout=60) as r:
                        r.raise_for_status()
                        assert not n or r.status_code == 206, f'resume at {n}: status {r.status_code}'
                        total = n + int(r.headers['content-length'])
                        for b in r.iter_bytes(8 << 20):
                            p.stdin.write(b)
                            n += len(b)
                    if n == total:
                        break
                except (httpx.TransportError, httpx.HTTPStatusError) as e:
                    # a slow reader (GPU-bound) gets its connection closed every few tens of MB: only attempts
                    # without progress count towards giving up
                    tries = 1 if n > n0 else tries + 1
                    if tries > 8:
                        raise
                    print(f'  {source}: download error at {n:,} bytes ({e!r}), retry {tries}', flush=True)
                    time.sleep(2 if n > n0 else 10 * tries)
        except Exception as e:  # noqa: BLE001 - reported by the reader
            err.append(e)
        finally:
            p.stdin.close()
    th = threading.Thread(target=feed, daemon=True)
    th.start()
    return p, err


def sign(args):
    work = Path(args.work)
    cz = np.load(Path(args.census_work) / 'minhash_full_files.npz')
    stores = [str(s) for s in cz['stores']]
    Nc = len(cz['store'])
    sig_p, cnt_p, done_p = work / 'census_sigp6.bin', work / 'census_cntp6.bin', work / 'census_sigp6_done.txt'
    sig = np.memmap(sig_p, np.uint32, 'r+' if sig_p.exists() else 'w+', shape=(Nc, mh.NBINS))
    cnt = np.memmap(cnt_p, np.int32, 'r+' if cnt_p.exists() else 'w+', shape=(Nc,))
    done = set(done_p.read_text().split()) if done_p.exists() else set()
    sources = args.sources.split(',') if args.sources else SOURCES
    # workers fork BEFORE any download pipe opens: inherited pipe ends would keep zstd from seeing EOF
    with Pool(args.workers) as pool:
        for source in sources:
            sign_source(args, source, pool, cz, stores, sig, cnt, done, done_p)


def sign_source(args, source, pool, cz, stores, sig, cnt, done, done_p):
    mine = [s for s in stores if s.rsplit('_', 1)[0] == source]
    if all(s in done for s in mine):
        print(f'{source}: done', flush=True)
        return
    t0 = time.time()
    proc, err = hub_stream(source, args.tar.format(source=source) if args.tar else None)
    seen = set()
    with tarfile.open(fileobj=proc.stdout, mode='r|') as tf:
        for m in tf:
            parts = m.name.split('/')
            if len(parts) < 3 or parts[-2] not in mine:
                continue
            store = parts[-2]
            k = stores.index(store)
            local = np.load(Path(args.census_work) / 'cache' / store / 'offsets.npy')
            if parts[-1] == 'offsets.npy':
                theirs = np.load(io.BytesIO(tf.extractfile(m).read()))
                assert np.array_equal(theirs, local), f'{store}: tar offsets differ from the local ones'
                print(f'  {store}: tar offsets.npy = local offsets', flush=True)
                continue
            if parts[-1] != 'tokens.u16' or store in done:
                continue
            pos = np.flatnonzero(cz['store'] == k)
            assert np.array_equal(cz['sidx'][pos], np.arange(len(pos))) and len(pos) == len(local) - 1
            assert m.size == int(local[-1]) * 8, f'{store}: tokens.u16 {m.size} bytes vs offsets {local[-1]} rows'
            f = tf.extractfile(m)
            rows = np.diff(local)

            def jobs():
                for a in range(0, len(rows), args.chunk):
                    toks = []
                    for r in rows[a:a + args.chunk]:
                        buf = f.read(int(r) * 8)
                        assert len(buf) == int(r) * 8, f'{store}: stream ended early'
                        toks.append(np.frombuffer(buf, np.uint16).reshape(-1, 4)[:CAP].copy())
                    yield a, toks
            n_done = 0
            for a, S, c in bounded(pool, jobs(), 2 * args.workers):
                sig[pos[a:a + len(S)]] = S
                cnt[pos[a:a + len(S)]] = np.minimum(c, 2**31 - 1)
                n_done += len(S)
                if (a // args.chunk) % 100 == 0:
                    print(f"  {time.strftime('%H:%M')} {store} {n_done:,}/{len(rows):,} files, "
                          f'{(time.time() - t0) / 60:.1f} min', flush=True)
            sig.flush()
            cnt.flush()
            with open(done_p, 'a') as df:
                df.write(store + '\n')
            done.add(store)
            seen.add(store)
            print(f'  {store}: {len(rows):,} files signed, {(cnt[pos] == 0).sum():,} without shingles', flush=True)
    while proc.stdout.read(1 << 20):                  # tar padding after the end blocks
        pass
    proc.stdout.close()
    rc = proc.wait()
    if err:
        raise RuntimeError(f'{source}: download failed: {err[0]!r}')
    missing = [s for s in mine if s not in done]
    assert rc == 0 and not missing, f'{source}: zstd rc {rc}, stores not signed: {missing}'
    print(f'{source}: {len(seen)} stores in {(time.time() - t0) / 60:.1f} min', flush=True)


def lsh(args):
    work = Path(args.work)
    cz = np.load(Path(args.census_work) / 'minhash_full_files.npz')
    stores = [str(s) for s in cz['stores']]
    Nc = len(cz['store'])
    done = set((work / 'census_sigp6_done.txt').read_text().split())
    assert done >= set(stores), f'census stores not signed: {sorted(set(stores) - done)}'
    gz = np.load(work / 'galaxy_minhash_files.npz')
    gp = np.load(work / 'galaxy_pitch6.npz')
    Ng = len(gz['notes'])
    if args.galaxy_set == 'all':
        gsel = np.arange(Ng)
    else:
        gf = np.load(args.galaxy_filter)
        assert np.array_equal(gf['md5'], gz['md5'])
        gsel = np.flatnonzero(gf['keep'])
    n = Nc + len(gsel)
    print(f'population: {Nc:,} census + {len(gsel):,} Galaxy = {n:,} files, {n * mh.NBINS * 4 / 1e9:.1f} GB', flush=True)
    S = np.empty((n, mh.NBINS), np.uint32)
    cs = np.memmap(work / 'census_sigp6.bin', np.uint32, 'r', shape=(Nc, mh.NBINS))
    for a in range(0, Nc, 1_000_000):
        S[a:min(a + 1_000_000, Nc)] = cs[a:min(a + 1_000_000, Nc)]
    gs = np.memmap(work / 'galaxy_sigp6.bin', np.uint32, 'r', shape=(Ng, mh.NBINS))
    for a in range(0, len(gsel), 1_000_000):
        b = min(a + 1_000_000, len(gsel))
        S[Nc + a:Nc + b] = gs[gsel[a:b]]
    ccnt = np.array(np.memmap(work / 'census_cntp6.bin', np.int32, 'r', shape=(Nc,)))
    valid = np.concatenate([ccnt > 0, gp['valid'][gsel]])
    t = time.time()
    best, ref, pairs = best_earlier(S, valid, 42, 3, 8)
    del S
    # combined order of final_list.py: census positions, then Nc + Galaxy candidate index
    full = np.concatenate([np.arange(Nc), Nc + gsel])
    best_full = np.zeros(Nc + Ng, np.float32)
    ref_full = np.full(Nc + Ng, -1, np.int64)
    in_pop = np.zeros(Nc + Ng, bool)
    best_full[full] = best
    ref_full[full] = np.where(ref >= 0, full[np.maximum(ref, 0)], -1)
    in_pop[full] = True
    np.savez(work / 'pitch_full.npz', best_est=best_full, best_ref=ref_full, in_pop=in_pop, n_census=Nc,
             galaxy_set=args.galaxy_set, ngram=6)

    split = np.concatenate([np.array([SPLITS.index(s.rsplit('_', 1)[1]) for s in stores])[cz['store']],
                            np.zeros(Ng, np.int64)])
    notes = np.concatenate([cz['n_notes'], gz['notes']]).astype(np.int64)
    gal = np.arange(Nc + Ng) >= Nc
    rep = dict(population=dict(census=int(Nc), galaxy=int(len(gsel)), galaxy_set=args.galaxy_set,
                               without_shingles=int((~valid).sum())),
               pairs=int(pairs), lsh_minutes=round((time.time() - t) / 60, 1), thresholds={})
    has_ref = ref_full >= 0
    r0 = np.maximum(ref_full, 0)
    for th in (0.5, 0.8, 0.9):
        hit = in_pop & has_ref & (best_full >= th)
        g_c = hit & gal & (r0 < Nc)
        g_c_held = g_c & (split[r0] > 0)
        c_c = hit & ~gal
        rep['thresholds'][str(th)] = dict(
            galaxy_with_earlier_census_twin=dict(files=int(g_c.sum()), notes=int(notes[g_c].sum())),
            of_which_twin_is_heldout=dict(files=int(g_c_held.sum()), notes=int(notes[g_c_held].sum())),
            galaxy_with_earlier_galaxy_twin=dict(files=int((hit & gal & (r0 >= Nc)).sum()),
                                                 notes=int(notes[hit & gal & (r0 >= Nc)].sum())),
            census_with_earlier_census_twin=dict(files=int(c_c.sum()), notes=int(notes[c_c].sum())),
            census_heldout_with_train_twin=int((c_c & (split > 0) & (split[r0] == 0)).sum()),
            census_train_with_heldout_twin=int((c_c & (split == 0) & (split[r0] > 0)).sum()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('phase', choices=['sign', 'lsh'])
    ap.add_argument('--census-work', default=f'{USB}/census')
    ap.add_argument('--work', default=f'{USB}/v1/dedup')
    ap.add_argument('--sources', default='', help='comma list (default: all census sources)')
    ap.add_argument('--tar', default='', help='local tar path pattern with {source} instead of the Hub')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--chunk', type=int, default=2048)
    ap.add_argument('--galaxy-set', choices=['filtered', 'all'], default='filtered')
    ap.add_argument('--galaxy-filter', default='/home/dmytro-hilei/pythonProjects/MusicAutoregresiveModel/data/'
                                               'datasets/v1/galaxy_filter/galaxy_filter.npz')
    ap.add_argument('--out', default='results/dedup/census_pitch_2026-12-22.json')
    args = ap.parse_args()
    sign(args) if args.phase == 'sign' else lsh(args)


if __name__ == '__main__':
    main()
