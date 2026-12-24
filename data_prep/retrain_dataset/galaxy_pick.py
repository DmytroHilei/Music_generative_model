"""
Galaxy part of the v1 list, chosen by genre and by piano share, plus held-out files for the sources that have none.

    PYTHONPATH=. .venv/bin/python data_prep/retrain_dataset/galaxy_pick.py \
        --files <usb>/v1/final_list_<stage1>/files.npz --out <usb>/v1/final_list_<stage1>/pick

Input = a final_list.py run WITHOUT --galaxy-pick (its in_lists = census after every removal + every Galaxy file that
survived the rules). Galaxy files are drawn from the labelled solo-piano pool (galaxy_filter.py) only.

Piano share: a census file is solo piano when >= 95% of its notes use piano programs (0-7) and it has no drums
(census hashes table_<source>.npz, matched by md5). The pick size X solves (P + X) / (T + X) = --piano-cap, where P / T
are the solo-piano / all notes of the census part of the list plus the pinned Galaxy files. --galaxy-notes N sets X
directly instead (the share it gives is reported).

Genre: a Galaxy file's weight is sum_c p_c r_c, r_c = (share of genre c in the census solo-piano notes)^-1/2,
divided by r_classical and capped at --genre-cap, so genres that census piano lacks are drawn more often. Files are
drawn without replacement in proportion to the weight (Efraimidis-Spirakis keys) until X notes.

Held-out (--heldout SRC=N,...): N training files of each listed source become held-out; for Galaxy they are taken
from the same weighted draw (so they look like the trained Galaxy part), before the pick. Only files without any
near-copy are eligible: no earlier match and no later file pointing at them at est >= --heldout-t, in the MinHash and
in the pitch links; pinned files are never taken.

Writes <out>/pick_galaxy.txt (md5 of the picked Galaxy files, pinned ones not included), heldout_extra.txt (md5 of the
new held-out files) and summary.json.
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

USB = '/media/dmytro-hilei/40B0-A677/musicar/data/datasets'
REPO = Path(__file__).resolve().parents[2]


def census_solo_piano(md5, src, notes, names, hashes_dir):
    """Solo-piano flag per census row (md5 S32 -> table_<source>.npz 64-bit md5)."""
    md = np.array([int(x[:16], 16) for x in md5], np.uint64)
    solo = np.zeros(len(md5), bool)
    found = np.zeros(len(md5), bool)
    for k, nm in enumerate(names):
        pos = np.flatnonzero(src == k)
        if not len(pos):
            continue
        t = np.load(Path(hashes_dir) / f'table_{nm}.npz')
        ok = np.flatnonzero(t['parsed'])
        tm = t['md5'][ok]
        o = np.argsort(tm, kind='stable')
        i = np.clip(np.searchsorted(tm[o], md[pos]), 0, len(ok) - 1)
        r = ok[o[i]]
        hit = (tm[o][i] == md[pos]) & (t['n_notes'][r] == notes[pos])
        found[pos] = hit
        solo[pos] = hit & (t['n_piano_notes'][r] >= 0.95 * notes[pos]) & (t['n_drum_notes'][r] == 0)
    return solo, found


def genre_weights(census_piano_mix, classes, cap):
    """r_c = share_c^-1/2 relative to classical, capped (genres absent from census piano get the cap)."""
    share = census_piano_mix / census_piano_mix.sum()
    r = np.where(share > 0, np.maximum(share, 1e-12) ** -0.5, np.inf)
    r = r / r[classes.index('classical')]
    return np.minimum(r, cap)


def piano_target(P, T, cap):
    """Notes X so that (P + X) / (T + X) = cap (0 when the share is already at or above it)."""
    return max(0.0, (cap * T - P) / (1 - cap))


def weighted_order(w, seed):
    """Without-replacement draw in proportion to w: sort by u^(1/w) descending; w = 0 never drawn first."""
    u = np.random.default_rng(seed).random(len(w))
    key = np.where(w > 0, np.log(u) / np.where(w > 0, w, 1), -np.inf)
    return np.argsort(-key, kind='stable')


def singletons(refs_ests, t):
    """Files with no earlier match and no file pointing at them at est >= t, in every (ref, est) link set."""
    n = len(refs_ests[0][0])
    ok = np.ones(n, bool)
    for ref, est in refs_ests:
        link = (est >= t) & (ref >= 0)
        ok &= ~link
        ok[ref[link]] = False
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--files', required=True, help='files.npz of a final_list.py run without --galaxy-pick')
    ap.add_argument('--out', required=True)
    ap.add_argument('--genre-dir', default=str(REPO / 'data/datasets/v1/genre'))
    ap.add_argument('--galaxy-filter', default=str(REPO / 'data/datasets/v1/galaxy_filter/galaxy_filter.npz'))
    ap.add_argument('--pitch-full', default=f'{USB}/v1/dedup/pitch_full.npz')
    ap.add_argument('--hashes', default=f'{USB}/census/census/hashes')
    ap.add_argument('--piano-cap', type=float, default=0.46)
    ap.add_argument('--galaxy-notes', type=float, default=None, help='pick size in notes (replaces --piano-cap)')
    ap.add_argument('--genre-cap', type=float, default=4.0)
    ap.add_argument('--heldout', default='galaxy=5000,irishman=8')
    ap.add_argument('--heldout-t', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=1337)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    f = np.load(args.files)
    names = [str(s) for s in f['source_names']]
    src, notes, md5, inl, pinned, split = f['source'], f['notes'], f['md5'], f['in_lists'], f['pinned'], f['split']
    G = names.index('galaxy')
    Nc = int((src != G).sum())
    assert (src[:Nc] != G).all() and (src[Nc:] == G).all()

    pos, prob = [], []
    for p in sorted(glob.glob(f'{args.genre_dir}/genre_*.npz')):
        z = np.load(p)
        pos.append(z['pos'])
        prob.append(z['prob'].astype(np.float32))
        classes = [str(c) for c in z['classes']]
    P = np.zeros((len(src), len(classes)), np.float32)
    P[np.concatenate(pos)] = np.concatenate(prob)
    labelled = P.sum(1) > 0

    solo_c, found = census_solo_piano(md5[:Nc], src[:Nc], notes[:Nc], names[:-1], args.hashes)
    assert found[inl[:Nc]].all(), 'census files of the list without a hashes-table row'
    nf = notes.astype(np.float64)
    cen = np.flatnonzero(inl[:Nc])
    cen_piano = cen[solo_c[cen]]
    gal_pin = Nc + np.flatnonzero(inl[Nc:] & pinned[Nc:])
    T = nf[cen].sum() + nf[gal_pin].sum()
    Pn = nf[cen_piano].sum() + nf[gal_pin].sum()
    X = args.galaxy_notes if args.galaxy_notes is not None else piano_target(Pn, T, args.piano_cap)

    mix = (P[cen_piano] * nf[cen_piano, None]).sum(0)
    r = genre_weights(mix, classes, args.genre_cap)
    gf = np.load(args.galaxy_filter)
    assert np.array_equal(gf['md5'], md5[Nc:])
    cand = Nc + np.flatnonzero(gf['pool'] & inl[Nc:] & ~pinned[Nc:])
    assert labelled[cand].all(), 'pool files without genre labels'
    w = P[cand] @ r
    order = cand[weighted_order(w, args.seed)]

    pz = np.load(args.pitch_full)
    assert len(pz['best_est']) == len(src)
    single = singletons([(f['best_ref'], f['best_est']), (pz['best_ref'], pz['best_est'])], args.heldout_t)
    eligible = single & inl & ~pinned

    held = np.zeros(len(src), bool)
    want = dict(kv.split('=') for kv in args.heldout.split(',')) if args.heldout else {}
    rng = np.random.default_rng(args.seed + 1)
    heldout_info = {}
    for s, n in want.items():
        n, k = int(n), names.index(s)
        if s == 'galaxy':
            take = order[eligible[order]][:n]
        else:
            el = np.flatnonzero(eligible & (src == k))
            take = rng.permutation(el)[:n]
        held[take] = True
        heldout_info[s] = dict(asked=n, files=int(len(take)), notes=int(nf[take].sum()),
                               eligible=int((eligible & (src == k)).sum()),
                               train_files_of_source=int((inl & (src == k)).sum()))
    rest = order[~held[order]]
    c = np.cumsum(nf[rest])
    k = int(np.searchsorted(c, X)) + (1 if X > 0 else 0)
    pick = rest[:min(k, len(rest))]

    def gmix(idx):
        v = (P[idx] * nf[idx, None]).sum(0)
        v = v / max(v.sum(), 1)
        return {classes[i]: round(float(v[i]), 4) for i in np.argsort(-v)}

    piano_after = np.concatenate([cen_piano, gal_pin, pick])
    summary = dict(
        args=vars(args),
        census=dict(files=len(cen), notes=float(nf[cen].sum()), solo_piano_files=len(cen_piano),
                    solo_piano_notes=float(nf[cen_piano].sum())),
        galaxy_pinned=dict(files=len(gal_pin), notes=float(nf[gal_pin].sum())),
        piano_share_before=Pn / T, target_notes=X,
        genre_weight={classes[i]: round(float(r[i]), 3) for i in range(len(classes))},
        pool_candidates=dict(files=len(cand), notes=float(nf[cand].sum())),
        pick=dict(files=len(pick), notes=float(nf[pick].sum()), genre_mix=gmix(pick)),
        pool_genre_mix=gmix(cand),
        heldout=heldout_info, galaxy_heldout_genre_mix=gmix(np.flatnonzero(held & (src == G))),
        piano_share_after=float(nf[piano_after].sum() / (T + nf[pick].sum())),
        census_piano_genre_mix=gmix(cen_piano), piano_genre_mix_after=gmix(piano_after),
        total_notes_after=float(T + nf[pick].sum()),
        total_genre_mix_after=gmix(np.concatenate([cen, gal_pin, pick])),
    )
    (out / 'pick_galaxy.txt').write_bytes(b''.join(x + b'\n' for x in md5[pick]))
    (out / 'heldout_extra.txt').write_bytes(b''.join(x + b'\n' for x in md5[held]))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != 'args'}, indent=1))


if __name__ == '__main__':
    main()
