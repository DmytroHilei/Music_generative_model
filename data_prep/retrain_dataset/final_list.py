"""
Final file list for the v1 retrain: census (7 sources, loose level) + the new Galaxy files, after MinHash.

    PYTHONPATH=. .venv/bin/python data_prep/retrain_dataset/final_list.py \
        [--census-work <usb>/census_work] [--galaxy-npz <usb>/v1/dedup/galaxy_minhash_files.npz] \
        [--out-dir <usb>/v1/final_list] [--rule t0.8_cap1]

Inputs: minhash_full_files.npz (census files in first-copy order) and galaxy_minhash.py's per-file npz (Galaxy after
the census). Both give per file the best signature-estimated Jaccard to an EARLIER file (best_est) and that file's
position (best_ref) in the combined order: census gigamidi > discover > aria > pianocore > piast > beat > irishman
(train < validation < test inside a source), then Galaxy in stream order.

Rules (all computed, one chosen with --rule for the md5 lists):
- t<J>_cap1: drop a file if an earlier file has est. J >= t (the census report's rule; chains count).
- t<J>_cap<k>: trees of best-earlier links with est >= t; keep the first k files of each tree (A3 of the plan).
Held-out: validation / test files of the census never enter a training list. leak = a held-out file whose best
earlier match is a training file (its twin is in training) or a training file whose best earlier match is held-out.
--heldout-t T (default 0.8, 0 = off): training files in a tree (links with est >= T) that holds a held-out file are
left out of the md5 lists too, so no near-copy of an evaluation file is trained on.
--pitch-t T (default 0.8 when <galaxy dir>/galaxy_pitch6.npz exists, 0 = off): Galaxy files with a timing-blind
(pitch-sequence) match >= T to an earlier Galaxy file are left out too (tempo-scaled copies, re-transcriptions).

--pitch-full NPZ (census_pitch.py lsh: pitch matches over the whole census + the filtered Galaxy files, combined
order): replaces the Galaxy-only pitch file. --pitch-scope galaxy (default) drops Galaxy files with a pitch match
>= --pitch-t to ANY earlier file (census or Galaxy); all = census training files too. Held-out trees are built from
the pitch links as well (training files in a tree with a held-out file at >= --heldout-t leave the lists).
--galaxy-filter NPZ (galaxy_filter.py): Galaxy files outside its keep leave the lists (pinned files stay).

--pin FILE (default <out-dir>/pinned_captioned.txt when it is there, 'none' = off; written by caption_pins.py): md5s
of training files that stay in the lists whatever the rules say (the captioned files). So that no near-copy pair
enters with them, the other side goes instead: in a MinHash tree at the rule's threshold the pinned files count
first (cap1: the tree keeps its pinned files only), and the earlier Galaxy file of a pinned file's pitch match is
left out. A pinned file in a tree with a held-out file: --pin-vs-heldout pin (default) keeps it in training and
lists those held-out files in pinned_heldout_twins.txt (md5), to be left out of evaluation; --pin-vs-heldout heldout
leaves the pinned file out of training instead (its caption stays where it is) and evaluation is untouched.

--heldout-extra FILE (md5 list, e.g. galaxy_pick.py heldout_extra.txt): these training files become held-out
(split validation) before any rule runs, so the held-out tree rules apply to them too.
--galaxy-pick FILE (galaxy_pick.py pick_galaxy.txt): Galaxy training files outside it leave the lists (pinned stay).
--drop-sources a,b: training files of these sources leave the lists (pinned stay).

Writes <out-dir>/files.npz (every file: source, split, md5, notes, best_est, best_ref, keep flag per rule, pinned,
in_lists), summary.json (files / notes per source x split x rule, leak counts at 0.5 / 0.8, pins) and
keep_<source>.txt (md5 of the training files kept under --rule; one line per file; Galaxy md5 = the MIDI file's) and
heldout_<source>_<split>.txt (held-out files kept under --rule, minus pinned_heldout_twins.txt).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root: data_prep.* / musicar.* imports
from data_prep.dedup.galaxy_minhash import cluster_caps  # noqa: E402
from data_prep.dedup.minhash_full import SOURCES  # noqa: E402

SPLITS = ['train', 'validation', 'test']
RULES = [(0.8, 1), (0.8, 2), (0.8, 3), (0.9, 1), (0.5, 1)]


def census_md5(census_work, stores, store, sidx):
    md5 = np.empty(len(store), 'S32')
    for k, name in enumerate(stores):
        with open(Path(census_work) / 'cache' / name / 'files.csv') as f:
            col = np.array([r['md5'] for r in csv.DictReader(f)], 'S32')
        pos = np.flatnonzero(store == k)
        md5[pos] = col[sidx[pos]]
    return md5


def roots(ref, est, t):
    """Tree root of every file under best-earlier links with est >= t (refs are earlier: one forward pass)."""
    root = np.arange(len(ref))
    for i in np.flatnonzero((est >= t) & (ref >= 0)):
        root[i] = root[ref[i]]
    return root


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--census-work', default='/media/dmytro-hilei/40B0-A677/musicar/data/datasets/census')
    ap.add_argument('--galaxy-npz', default='/media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1/dedup/galaxy_minhash_files.npz')
    ap.add_argument('--out-dir', default='/media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1/final_list')
    ap.add_argument('--rule', default='t0.8_cap1')
    ap.add_argument('--heldout-t', type=float, default=0.8)
    ap.add_argument('--galaxy-pitch', default=None, help='default: galaxy_pitch6.npz next to --galaxy-npz')
    ap.add_argument('--pitch-t', type=float, default=0.8)
    ap.add_argument('--pitch-full', default=None, help='census_pitch.py pitch_full.npz (replaces --galaxy-pitch)')
    ap.add_argument('--pitch-scope', choices=['galaxy', 'all'], default='galaxy')
    ap.add_argument('--galaxy-filter', default=None, help='galaxy_filter.py galaxy_filter.npz')
    ap.add_argument('--pin', default=None, help="md5 list of files to keep whatever the rules say; default "
                                                "<out-dir>/pinned_captioned.txt if present, 'none' = off")
    ap.add_argument('--heldout-extra', default=None, help='md5 list of training files to make held-out')
    ap.add_argument('--galaxy-pick', default=None, help='md5 list: the only Galaxy training files to keep')
    ap.add_argument('--drop-sources', default='', help='comma list of sources whose training files leave the lists')
    ap.add_argument('--pin-vs-heldout', choices=['pin', 'heldout'], default='pin',
                    help='a pinned file with a held-out near-copy: keep it and take the held-out files out of '
                         'evaluation (pin), or leave it out of training (heldout)')
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cz = np.load(Path(args.census_work) / 'minhash_full_files.npz')
    gz = np.load(args.galaxy_npz)
    Nc, Ng = len(cz['store']), len(gz['notes'])
    assert int(gz['n_census']) == Nc
    stores = [str(s) for s in cz['stores']]
    names = SOURCES + ['galaxy']
    src = np.concatenate([np.array([SOURCES.index(s.rsplit('_', 1)[0]) for s in stores])[cz['store']],
                          np.full(Ng, len(SOURCES))]).astype(np.int8)
    split = np.concatenate([np.array([SPLITS.index(s.rsplit('_', 1)[1]) for s in stores])[cz['store']],
                            np.zeros(Ng, np.int64)]).astype(np.int8)
    md5 = np.concatenate([census_md5(args.census_work, stores, cz['store'], cz['sidx']), gz['md5']])
    notes = np.concatenate([cz['n_notes'], gz['notes']]).astype(np.int64)
    extra = np.zeros(len(src), bool)
    if args.heldout_extra:
        extra = np.isin(md5, np.array(Path(args.heldout_extra).read_text().split(), 'S32')) & (split == 0)
        split[extra] = 1
    best = np.concatenate([cz['best_est'], gz['best_est']])
    ref = np.concatenate([cz['best_ref'], gz['best_ref']])
    train = split == 0

    keep = {}
    for t, k in RULES:
        keep[f't{t}_cap{k}'] = cluster_caps(ref, best, t, (k,))[k]
    assert args.rule in keep, f'--rule must be one of {list(keep)}'

    def table(m):
        return {names[s]: {SPLITS[p]: dict(files=int((m & (src == s) & (split == p)).sum()),
                                           notes=int(notes[m & (src == s) & (split == p)].sum()))
                           for p in range(3) if ((src == s) & (split == p)).any()}
                for s in range(len(names))}

    summary = dict(population=table(np.ones(len(src), bool)), rules={})
    for r, kp in keep.items():
        tr = kp & train
        summary['rules'][r] = dict(per_source=table(kp), train_files=int(tr.sum()), train_notes=int(notes[tr].sum()),
                                   train_notes_by_source={names[s]: int(notes[tr & (src == s)].sum())
                                                          for s in range(len(names))})
    held = ~train
    leak = {}
    for t in (0.5, 0.8):
        has = (best >= t) & (ref >= 0)
        r = np.where(has, ref, 0)
        h_to_tr = held & has & train[r]
        tr_to_h = train & has & held[r]
        leak[str(t)] = dict(heldout_files=int(held.sum()),
                            heldout_with_train_twin=int(h_to_tr.sum()),
                            train_files_with_heldout_twin=int(tr_to_h.sum()),
                            train_notes_with_heldout_twin=int(notes[tr_to_h].sum()),
                            by_source={names[s]: dict(heldout_with_train_twin=int((h_to_tr & (src == s)).sum()),
                                                      train_with_heldout_twin=int((tr_to_h & (src == s)).sum()))
                                       for s in range(len(names)) if ((h_to_tr | tr_to_h) & (src == s)).any()})
    for t in (0.5, 0.8):
        rt = roots(ref, best, t)
        bad = np.zeros(len(rt), bool)
        bad[rt[held]] = True
        tr_in = train & bad[rt]
        leak[str(t)]['train_in_heldout_trees'] = dict(
            files=int(tr_in.sum()), notes=int(notes[tr_in].sum()),
            kept_under_rule=int((tr_in & keep[args.rule]).sum()),
            kept_notes_under_rule=int(notes[tr_in & keep[args.rule]].sum()),
            by_source={names[s]: int(notes[tr_in & keep[args.rule] & (src == s)].sum()) for s in range(len(names))})
        if t == args.heldout_t:
            leak_free = ~tr_in
    if args.heldout_t == 0:
        leak_free = np.ones(len(src), bool)
    pz = np.load(args.pitch_full) if args.pitch_full else None
    if pz is not None:
        bpf, preff = pz['best_est'], pz['best_ref']             # combined order, like best / ref
        assert len(bpf) == len(src) and int(pz['n_census']) == Nc
        rp = roots(preff, bpf, args.heldout_t or 0.8)
        badp = np.zeros(len(rp), bool)
        badp[rp[held]] = True
        tr_in_p = train & badp[rp]
        leak['pitch_heldout_trees'] = dict(
            t=args.heldout_t or 0.8, files=int(tr_in_p.sum()), notes=int(notes[tr_in_p].sum()),
            new_beyond_timing_trees=int((tr_in_p & leak_free).sum()),
            new_notes_kept_under_rule=int(notes[tr_in_p & leak_free & keep[args.rule]].sum()),
            by_source={names[s]: int(notes[tr_in_p & leak_free & keep[args.rule] & (src == s)].sum())
                       for s in range(len(names))})
        if args.heldout_t > 0:
            leak_free = leak_free & ~tr_in_p
    summary['leak'] = leak
    summary['rule_for_lists'] = args.rule
    pitch_ok = np.ones(len(src), bool)
    gp = Path(args.galaxy_pitch or Path(args.galaxy_npz).with_name('galaxy_pitch6.npz'))
    gal = src == len(SOURCES)
    scope = gal if args.pitch_scope == 'galaxy' else np.ones(len(src), bool)
    if args.pitch_t > 0 and pz is not None:
        pitch_ok = ~(scope & (bpf >= args.pitch_t) & (preff >= 0))
        tr = keep[args.rule] & train & leak_free
        summary['pitch'] = dict(file=args.pitch_full, t=args.pitch_t, scope=args.pitch_scope,
                                dropped_files=int((tr & ~pitch_ok).sum()), dropped_notes=int(notes[tr & ~pitch_ok].sum()),
                                dropped_notes_by_source={names[s]: int(notes[tr & ~pitch_ok & (src == s)].sum())
                                                         for s in range(len(names))})
    elif args.pitch_t > 0 and gp.exists():
        pz = np.load(gp)
        bp, pref = pz['best_est'], pz['best_ref']              # best_ref: position among the Galaxy files
        assert len(bp) == Ng
        pitch_ok[Nc:] = bp < args.pitch_t
        tr = keep[args.rule] & train & leak_free
        summary['pitch'] = dict(file=str(gp), t=args.pitch_t, dropped_files=int((tr & ~pitch_ok).sum()),
                                dropped_notes=int(notes[tr & ~pitch_ok].sum()))
    else:
        args.pitch_t = 0
    if args.galaxy_filter:
        gf = np.load(args.galaxy_filter)
        assert np.array_equal(gf['md5'], md5[Nc:])
        g_ok = np.concatenate([np.ones(Nc, bool), gf['keep']])
        tr = keep[args.rule] & train & leak_free & pitch_ok
        summary['galaxy_filter'] = dict(file=args.galaxy_filter, dropped_files=int((tr & ~g_ok).sum()),
                                        dropped_notes=int(notes[tr & ~g_ok].sum()))
        pitch_ok = pitch_ok & g_ok
    if args.galaxy_pick:
        g_ok = ~gal | np.isin(md5, np.array(Path(args.galaxy_pick).read_text().split(), 'S32'))
        tr = keep[args.rule] & train & leak_free & pitch_ok
        summary['galaxy_pick'] = dict(file=args.galaxy_pick, dropped_files=int((tr & ~g_ok).sum()),
                                      dropped_notes=int(notes[tr & ~g_ok].sum()), kept_files=int((tr & g_ok & gal).sum()),
                                      kept_notes=int(notes[tr & g_ok & gal].sum()))
        pitch_ok = pitch_ok & g_ok
    if args.drop_sources:
        drop = np.isin(src, [names.index(s) for s in args.drop_sources.split(',')])
        tr = keep[args.rule] & train & leak_free & pitch_ok
        summary['drop_sources'] = dict(sources=args.drop_sources, dropped_files=int((tr & drop).sum()),
                                       dropped_notes=int(notes[tr & drop].sum()))
        pitch_ok = pitch_ok & ~drop
    summary['heldout_extra'] = dict(file=args.heldout_extra, files=int(extra.sum()), notes=int(notes[extra].sum()),
                                    by_source={names[s]: int((extra & (src == s)).sum()) for s in range(len(names))
                                               if (extra & (src == s)).any()})
    kp = keep[args.rule] & train & leak_free & pitch_ok

    pinned = np.zeros(len(src), bool)
    pin_path = Path(args.pin) if args.pin else out / 'pinned_captioned.txt'
    if args.pin != 'none' and pin_path.exists():
        want = np.array(pin_path.read_text().split(), 'S32')
        pinned = np.isin(md5, want) & train
        t, k = float(args.rule[1:].split('_cap')[0]), int(args.rule.split('_cap')[1])
        N = len(src)
        rt = roots(ref, best, t)
        o = np.lexsort((np.arange(N), ~pinned, rt))            # tree, its pinned files first, then file order
        start = np.ones(N, bool)
        start[1:] = rt[o][1:] != rt[o][:-1]
        rk = np.empty(N, np.int64)
        rk[o] = np.arange(N) - np.maximum.accumulate(np.where(start, np.arange(N), 0))
        ok_p = pitch_ok.copy()
        if args.pitch_t > 0 and pz is not None:
            hit = np.flatnonzero(pinned & scope & (bpf >= args.pitch_t) & (preff >= 0))
            twin = preff[hit]
            ok_p[twin[~pinned[twin]]] = False                  # the earlier file of the pitch pair goes instead
        elif args.pitch_t > 0:
            hit = np.flatnonzero(pinned[Nc:] & (bp >= args.pitch_t))
            twin = pref[hit]
            ok_p[Nc + twin[~pinned[Nc + twin]]] = False        # the earlier file of the pitch pair goes instead
        if args.pin_vs_heldout == 'pin':
            kp_pin = (((rk < k) & leak_free & ok_p) | pinned) & train
            rh = roots(ref, best, args.heldout_t) if args.heldout_t > 0 else np.arange(N)
            has_pin = np.zeros(N, bool)
            has_pin[rh[pinned]] = True
            twins = held & has_pin[rh] if args.heldout_t > 0 else np.zeros(N, bool)
            if pz is not None and args.heldout_t > 0:
                pin_tree = np.zeros(N, bool)
                pin_tree[rp[pinned]] = True
                twins |= held & pin_tree[rp]
        else:
            kp_pin = (((rk < k) & ok_p) | pinned) & leak_free & train
            twins = np.zeros(N, bool)
        (out / 'pinned_heldout_twins.txt').write_bytes(b''.join(x + b'\n' for x in md5[twins]))
        summary['pins'] = dict(file=str(pin_path), listed=len(want), found_in_training=int(pinned.sum()),
                               kept_by_the_rules_alone=int((pinned & kp).sum()),
                               dropped_by_the_rules_alone=int((pinned & ~kp).sum()),
                               kept_only_by_the_pin=int((pinned & ~kp & kp_pin).sum()),
                               files_left_out_in_their_place=int((kp & ~kp_pin).sum()),
                               notes_left_out_in_their_place=int(notes[kp & ~kp_pin].sum()),
                               pin_vs_heldout=args.pin_vs_heldout,
                               pinned_left_out_for_heldout=int((pinned & ~kp_pin).sum()),
                               heldout_files_in_a_tree_with_a_pin=int(twins.sum()),
                               heldout_twins_by_source={f'{names[s]} {SPLITS[p]}': int((twins & (src == s) & (split == p)).sum())
                                                        for s in range(len(names)) for p in (1, 2)
                                                        if (twins & (src == s) & (split == p)).any()})
        print('pins', json.dumps(summary['pins']))
        kp = kp_pin
    np.savez(out / 'files.npz', source=src, source_names=np.array(names), split=split, md5=md5, notes=notes,
             best_est=best, best_ref=ref, pinned=pinned, in_lists=kp, **{f'keep_{r}': v for r, v in keep.items()})
    summary['lists'] = dict(rule=args.rule, heldout_t=args.heldout_t, pitch_t=args.pitch_t,
                            pitch_full=args.pitch_full, pitch_scope=args.pitch_scope, galaxy_filter=args.galaxy_filter, files=int(kp.sum()), notes=int(notes[kp].sum()),
                            notes_by_source={names[s]: int(notes[kp & (src == s)].sum()) for s in range(len(names))})
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    for s in range(len(names)):
        m = kp & (src == s)
        (out / f'keep_{names[s]}.txt').write_bytes(b''.join(x + b'\n' for x in md5[m]))
    twins_md5 = set((out / 'pinned_heldout_twins.txt').read_bytes().split()) if (out / 'pinned_heldout_twins.txt').exists() else set()
    hk = keep[args.rule] & held & ~np.isin(md5, np.array(sorted(twins_md5), 'S32'))
    summary['heldout_lists'] = {}
    for s in range(len(names)):
        for p in (1, 2):
            m = hk & (src == s) & (split == p)
            if m.any():
                (out / f'heldout_{names[s]}_{SPLITS[p]}.txt').write_bytes(b''.join(x + b'\n' for x in md5[m]))
                summary['heldout_lists'][f'{names[s]}_{SPLITS[p]}'] = dict(files=int(m.sum()), notes=int(notes[m].sum()))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print('heldout', json.dumps(summary['heldout_lists']))
    for r, v in summary['rules'].items():
        print(r, f"train {v['train_files']:,} files, {v['train_notes'] / 1e9:.2f}B notes",
              {k: f'{n / 1e9:.2f}B' for k, n in v['train_notes_by_source'].items()})
    print('leak', json.dumps(leak))
    print('lists', json.dumps(summary['lists']))
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
