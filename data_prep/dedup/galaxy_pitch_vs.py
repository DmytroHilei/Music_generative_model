# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Timing-blind check of the Galaxy candidates against census stores: does a census file have a pitch-sequence twin
among the Galaxy files that the timing-exact MinHash missed (re-transcriptions, tempo-scaled or re-quantised copies)?

    PYTHONPATH=. .venv/bin/python data_prep/dedup/galaxy_pitch_vs.py --stores <dir>/discover_validation,<dir>/aria_train

Per store (v0 tokens): pitch 6-gram signatures as galaxy_minhash.py's pitch phase (notes by 60 ms onset bucket, then
pitch; first 4,000 notes), appended AFTER the Galaxy signatures (galaxy_sigp6.bin), LSH best-earlier match. Reported
per store: share of its files (and notes) whose best earlier match is a Galaxy file at est. J >= 0.5 / 0.8 / 0.9, and
how many of those Galaxy files the final list still keeps. Writes results/dedup/galaxy_pitch_vs_<date>.json.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root: data_prep.* / musicar.* imports
from data_prep.dedup import minhash as mh  # noqa: E402
from data_prep.dedup.galaxy_minhash import pitch_shingles  # noqa: E402
from data_prep.dedup.minhash_full import best_earlier  # noqa: E402


def sign(store, ng, chunk=4096):
    off = np.load(Path(store) / 'offsets.npy')
    tok = np.memmap(Path(store) / 'tokens.u16', dtype=np.uint16, mode='r').reshape(-1, 4)
    n = len(off) - 1
    S, cnt = np.zeros((n, mh.NBINS), np.uint32), np.zeros(n, np.int64)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        toks = [np.asarray(tok[off[i]:min(off[i + 1], off[i] + 4000)]) for i in range(a, b)]
        fid, h = pitch_shingles(toks, ng)
        s, c = mh.oph(fid, h, b - a)
        S[a:b], cnt[a:b] = (s & 0xFFFFFFFF).astype(np.uint32), c
    return S, cnt, np.diff(off)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stores', required=True)
    ap.add_argument('--work', default='/media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1/dedup')
    ap.add_argument('--out', default='results/dedup/galaxy_pitch_vs_2026-12-17.json')
    args = ap.parse_args()
    work = Path(args.work)
    gz = np.load(work / 'galaxy_minhash_files.npz')
    gp = np.load(work / 'galaxy_pitch6.npz')
    Ng = len(gz['notes'])
    kept = (gz['best_est'] < 0.8) & (gp['best_est'] < 0.8)
    gsig = np.memmap(work / 'galaxy_sigp6.bin', dtype=np.uint32, mode='r', shape=(Ng, mh.NBINS))
    out = {}
    for store in args.stores.split(','):
        t = time.time()
        Ss, cnt, notes = sign(store, 6)
        n = len(Ss)
        S = np.empty((Ng + n, mh.NBINS), np.uint32)
        for a in range(0, Ng, 1_000_000):
            S[a:min(a + 1_000_000, Ng)] = gsig[a:min(a + 1_000_000, Ng)]
        S[Ng:] = Ss
        valid = np.concatenate([gp['valid'], cnt > 0])
        best, ref, _ = best_earlier(S, valid, 42, 3, 8)
        del S
        b, r = best[Ng:], ref[Ng:]
        res = dict(files=int(n), notes=int(notes.sum()), minutes=round((time.time() - t) / 60, 1), thresholds={})
        for th in (0.5, 0.8, 0.9):
            g = (b >= th) & (r >= 0) & (r < Ng)
            res['thresholds'][str(th)] = dict(
                files_with_galaxy_twin=int(g.sum()), share_files=float(g.mean()),
                share_notes=float(notes[g].sum() / notes.sum()),
                twin_kept_in_final_list=int(kept[r[g]].sum()),
                twin_is_piano=int((gz['seg'][r[g]] == 0).sum()),
                any_earlier_match=int((b >= th).sum()))
        out[Path(store).name] = res
        print(Path(store).name, json.dumps(res), flush=True)
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
