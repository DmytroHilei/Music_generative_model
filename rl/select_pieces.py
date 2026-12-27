# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Piece lists for the DPO sweep: real GigaMIDI pieces that musicar-L-caption never trained on, with or without their
MidiCaps caption, and a held-out eval list kept apart from them.

    .venv-cuda/bin/python rl/select_pieces.py [--out /media/dmytro-hilei/40B0-A677/musicar/data/dpo/lists]

Sources (only offsets + metadata are read; no tokens needed, they are used only for an optional md5 check):
- gigamidi_clean_validation (Hub music-stores; GigaMIDI validation split minus loose copies of train): musicar-L's
  validation set (config/pretrain/long_450m.py:8) and F1's 'clean' extra eval (config/f1/f1.py:44), never trained on.
  File i = row i of the census store census/cache/gigamidi_validation/files.csv (md5 per row; same 153,439 files in
  the same order, checked here by per-file note counts).
- gigamidi_heldout_validation (10% of the clean GigaMIDI test split by crc32 of the tokens,
  data_prep/stores/split_store.py): F1's validation set (config/f1/f1.py:40), never trained on. Its other 90%,
  gigamidi_replay_train, is NOT used: the F1 init f1_plain512_long trained on it (config/f1/f1_local.py:6-7,
  context/experiment_log.md 2026-10-25/26 rows 1b, 2, 6''). Held-out file -> md5: the held-out files are an ordered
  subsequence of census/cache/gigamidi_test (the clean test split, 149,534 files); they are aligned by note count,
  pinned at the md5s of data/labels/gigamidi_heldout_validation.jsonl, and a file counts as resolved only where the
  earliest and the latest alignment agree. With the store's tokens on disk the exact note hash
  (data_prep/common/hashes.py) -> md5 of data/gigamidi/gigamidi_hashes.npz -> census row is used instead where it is
  unique (the alignment fills the rest; the two are compared), and the picked files are re-checked by that hash.
- Captions: data/midicaps/train.json (MidiCaps, keyed by the Lakh md5 = GigaMIDI file name). Files whose MidiCaps row
  has test_set = true are left out of every list (those captions are the text-control eval prompts: head-to-head,
  text_eval, the decoding searches).

Filters:
- >= --min-notes notes (640 = 128 opening + 512 continuation).
- Near-copies of trained files, from the census MinHash pass (census/minhash_full_files.npz, census/minhash_full.json:
  order gigamidi_train < validation < test < discover < aria < pianocore < piast < beat < irishman; per file the best
  earlier match best_ref with its estimated Jaccard best_est). A file is dropped at best_est >= --jaccard when
  (a) its best_ref is a gigamidi_train file, (b) a file of a later non-GigaMIDI store (Discover, Aria, ...; trained or
  not: conservative) has it as best_ref, or (c) its best_ref is a file dropped by (a) / (b) (one hop). Only the best
  match per file is stored, so a second, weaker link is not seen.
- Pools: files linked to an eval file (eval file's best_ref, files whose best_ref is an eval file or an eval file's
  best_ref) are dropped; eval files are also not linked to each other.

Outputs in --out (one JSON object per line):
- eval.jsonl         --n-eval-cap held-out files with a MidiCaps caption + --n-eval-nocap without
- pool_cap.jsonl     every clean-validation file left with a caption, shuffled (--seed)
- pool_nocap.jsonl   clean-validation files left without a caption, shuffled, at most --max-nocap
  rows: {"store": abs store dir, "idx": file index in the store, "name": md5, "source": store name, "caption": "..."}
- check_captions.jsonl  {"caption", "name"}: --n-check MidiCaps captions (not test_set) of clean-validation files
  outside pool_cap's first --pool-cap-head rows and outside eval and its links; files outside pool_cap entirely first
  (short / near-copy files: only the text is used), then pool_cap's tail; one row per distinct caption.
Song data stays private: the lists name GigaMIDI files (CC BY-NC 4.0) and MidiCaps captions (CC BY-SA 4.0).
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_prep.common.hashes import note_hashes  # noqa: E402

MAIN = Path('/home/dmytro-hilei/pythonProjects/MusicAutoregresiveModel')
CENSUS = Path('/media/dmytro-hilei/40B0-A677/musicar/data/datasets/census')
TOKENS_BYTES = {'gigamidi_clean_validation': 1525490992, 'gigamidi_heldout_validation': 143390584}


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--stores-dir', default=str(MAIN / 'data/datasets/music-stores'))
    p.add_argument('--census', default=str(CENSUS))
    p.add_argument('--midicaps', default=str(MAIN / 'data/midicaps/train.json'))
    p.add_argument('--heldout-labels', default=str(MAIN / 'data/labels/gigamidi_heldout_validation.jsonl'))
    p.add_argument('--hashes', default=str(MAIN / 'data/gigamidi/gigamidi_hashes.npz'))
    p.add_argument('--out', default='/media/dmytro-hilei/40B0-A677/musicar/data/dpo/lists')
    p.add_argument('--min-notes', type=int, default=640)
    p.add_argument('--jaccard', type=float, default=0.5)
    p.add_argument('--n-eval-cap', type=int, default=100)
    p.add_argument('--n-eval-nocap', type=int, default=100)
    p.add_argument('--max-nocap', type=int, default=20000)
    p.add_argument('--n-check', type=int, default=1500)
    p.add_argument('--pool-cap-head', type=int, default=3000)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def load_midicaps(path):
    """md5 -> (caption, test_set)."""
    caps = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            caps[Path(row['location']).stem] = (row['caption'].strip(), bool(row.get('test_set')))
    return caps


def census_md5(census, store):
    with open(census / 'cache' / store / 'files.csv') as f:
        rows = list(csv.DictReader(f))
    assert all(r['store'] == store for r in rows)
    idx = np.array([int(r['idx']) for r in rows])
    assert (np.diff(idx) > 0).all(), f'{store}: census rows not in store order'
    return [r['md5'] for r in rows], np.diff(np.load(census / 'cache' / store / 'offsets.npy'))


def align_heldout(held_n, test_n, anchors):
    """Held-out file -> census test row (-1 where not unique). held_n / test_n: notes per file; anchors {held file:
    test row}. Earliest and latest order-preserving matches by note count, pinned at the anchors."""
    H, T = len(held_n), len(test_n)
    early, j = np.full(H, -1), 0
    for h in range(H):
        if h in anchors:
            r = anchors[h]
            assert r >= j and test_n[r] == held_n[h], f'anchor {h} -> {r} breaks the order or the note count'
            j = r
        else:
            while j < T and test_n[j] != held_n[h]:
                j += 1
            assert j < T, f'held-out file {h} has no match'
        early[h], j = j, j + 1
    late, j = np.full(H, -1), T - 1
    for h in range(H - 1, -1, -1):
        if h in anchors:
            j = anchors[h]
        else:
            while j >= 0 and test_n[j] != held_n[h]:
                j -= 1
            assert j >= 0, f'held-out file {h} has no match (backward)'
        late[h], j = j, j - 1
    return np.where(early == late, early, -1)


def trained_links(mh, t):
    """Bool mask over the MinHash rows: near-copy (best_est >= t) link to a trained / outside file, see the docstring."""
    names = [str(s) for s in mh['stores']]
    st, be, br = mh['store'], mh['best_est'], mh['best_ref']
    linked = be >= t
    ref = np.where(linked, br, 0)
    giga = [names.index(f'gigamidi_{s}') for s in ('train', 'validation', 'test')]
    bad = linked & (st[ref] == giga[0])                                  # (a) copies a train file
    later = linked & ~np.isin(st, giga)                                  # (b) a later non-GigaMIDI file copies it
    bad[ref[later]] = True
    bad = bad | (linked & bad[ref])                                      # (c) one hop
    return bad


def store_rows(mh, store):
    names = [str(s) for s in mh['stores']]
    rows = np.flatnonzero(mh['store'] == names.index(store))
    assert (mh['sidx'][rows] == np.arange(len(rows))).all(), f'{store}: MinHash rows out of order'
    return rows


def check_md5(store_dir, idxs, md5s, hashes):
    """Exact note hash of the given files vs gigamidi_hashes.npz; None when the tokens are not complete."""
    name = store_dir.name
    tok = store_dir / 'tokens.u16'
    if not tok.exists() or tok.stat().st_size != TOKENS_BYTES.get(name, -1):
        return None
    offsets = np.load(store_dir / 'offsets.npy')
    n = int(offsets[-1])
    tokens = np.memmap(tok, dtype=np.uint16, mode='r', shape=(n, 4))
    programs = np.memmap(store_dir / 'programs.u8', dtype=np.uint8, mode='r', shape=(n,))
    bad = 0
    for i, m in zip(idxs, md5s):
        a, b = offsets[i], offsets[i + 1]
        bad += int(note_hashes(tokens[a:b], programs[a:b])[0]) != hashes.get(m)
    return bad


def load_hashes(path):
    """md5 hex -> exact note hash, validation and test splits (md5 stored as S16: numpy drops trailing zero bytes)."""
    hz = np.load(path)
    sel = hz['split'] >= 1
    return {m.hex().ljust(32, '0'): int(e) for m, e in zip(hz['md5'][sel], hz['exact'][sel])}


def hash_rows(store_dir, hashes, test_row):
    """Held-out file -> census test row by exact note hash (-1 where none or several); None without the tokens."""
    tok = store_dir / 'tokens.u16'
    if not tok.exists() or tok.stat().st_size != TOKENS_BYTES.get(store_dir.name, -1):
        return None
    rows_of = {}
    for m, e in hashes.items():
        if m in test_row:
            rows_of.setdefault(e, []).append(test_row[m])
    offsets = np.load(store_dir / 'offsets.npy')
    n = int(offsets[-1])
    tokens = np.memmap(tok, dtype=np.uint16, mode='r', shape=(n, 4))
    programs = np.memmap(store_dir / 'programs.u8', dtype=np.uint8, mode='r', shape=(n,))
    out = np.full(len(offsets) - 1, -1)
    for i in range(len(out)):
        a, b = offsets[i], offsets[i + 1]
        r = rows_of.get(int(note_hashes(tokens[a:b], programs[a:b])[0]), [])
        if len(r) == 1:
            out[i] = r[0]
    return out


def row(store_dir, idx, md5, caption):
    return dict(store=str(store_dir), idx=int(idx), name=md5, source=store_dir.name, caption=caption)


def describe(name, n_notes, rows):
    q = np.percentile(n_notes, [10, 50, 90]).astype(int) if len(n_notes) else [0, 0, 0]
    caps = [len(r['caption'].split()) for r in rows if r.get('caption')]
    print(f'{name:22s} {len(rows):6,} rows   notes p10 / p50 / p90 {q[0]:,} / {q[1]:,} / {q[2]:,}'
          + (f'   caption words median {int(np.median(caps))}' if caps else ''))


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    stores, census, t = Path(args.stores_dir), Path(args.census), args.jaccard
    val_dir, held_dir = stores / 'gigamidi_clean_validation', stores / 'gigamidi_heldout_validation'
    caps = load_midicaps(args.midicaps)
    mh = np.load(census / 'minhash_full_files.npz')
    mh = {k: mh[k] for k in ('stores', 'store', 'sidx', 'best_est', 'best_ref')}
    bad = trained_links(mh, t)
    be, br = mh['best_est'], mh['best_ref']

    # clean validation: store file i = census validation row i
    val_md5, census_val_n = census_md5(census, 'gigamidi_validation')
    val_n = np.diff(np.load(val_dir / 'offsets.npy'))
    assert len(val_n) == len(census_val_n) and (val_n == census_val_n).all(), 'clean validation != census validation'
    val_mh = store_rows(mh, 'gigamidi_validation')

    # held-out: aligned to the census test rows
    test_md5, test_n = census_md5(census, 'gigamidi_test')
    test_row = {m: r for r, m in enumerate(test_md5)}
    held_n = np.diff(np.load(held_dir / 'offsets.npy'))
    anchors = {}
    for line in open(args.heldout_labels):   # label md5 = some GigaMIDI file with the same exact note hash: not always
        lab = json.loads(line)               # the census row's md5 (another split, a dropped twin); those are skipped
        r = test_row.get(lab['md5'], -1)
        if r >= 0 and test_n[r] == held_n[lab['file']]:
            anchors[lab['file']] = r
    order = sorted(anchors)                  # anchors must keep the order; drop any that does not
    anchors = {h: anchors[h] for k, h in enumerate(order)
               if (k == 0 or anchors[order[k - 1]] < anchors[h]) and (k == len(order) - 1 or anchors[h] < anchors[order[k + 1]])}
    held_row = align_heldout(held_n, test_n, anchors)
    hashes = load_hashes(args.hashes)
    by_hash = hash_rows(held_dir, hashes, test_row)
    if by_hash is not None:           # tokens on disk: exact note hash -> md5 -> census row, alignment as fallback
        both = (held_row >= 0) & (by_hash >= 0)
        print(f'held-out: exact hash resolves {(by_hash >= 0).sum():,}, alignment {(held_row >= 0).sum():,}, '
              f'disagree on {(held_row[both] != by_hash[both]).sum()} of {both.sum():,}')
        held_row = np.where(by_hash >= 0, by_hash, np.where(both, -1, held_row))
    test_mh = store_rows(mh, 'gigamidi_test')
    print(f'held-out: {len(held_n):,} files, {len(anchors):,} anchors, {(held_row >= 0).sum():,} resolved')

    # eval
    cand = {'cap': [], 'nocap': []}
    for i in range(len(held_n)):
        r = held_row[i]
        if r < 0 or held_n[i] < args.min_notes or bad[test_mh[r]]:
            continue
        md5 = test_md5[r]
        cap, test_set = caps.get(md5, ('', False))
        if test_set:
            continue
        cand['cap' if cap else 'nocap'].append((i, md5, cap))
    print(f"held-out candidates: {len(cand['cap']):,} with caption, {len(cand['nocap']):,} without")
    eval_rows, eval_mh, linked = [], set(), set()   # linked: MinHash rows an eval file is tied to
    for kind, n in (('cap', args.n_eval_cap), ('nocap', args.n_eval_nocap)):
        rng.shuffle(cand[kind])
        k = 0
        for i, md5, cap in cand[kind]:
            if k == n:
                break
            g = int(test_mh[held_row[i]])
            ref = int(br[g]) if be[g] >= t else -1
            if g in linked or ref in linked:
                continue
            eval_rows.append(row(held_dir, i, md5, cap))
            eval_mh.add(g)
            linked.update({g} | ({ref} if ref >= 0 else set()))
            k += 1
        assert k == n, f'only {k} eval files {kind}'

    # pools from clean validation
    pool_cap, pool_nocap, rest_caps = [], [], []
    dropped_eval = 0
    for i in range(len(val_n)):
        g = int(val_mh[i])
        md5 = val_md5[i]
        cap, test_set = caps.get(md5, ('', False))
        if test_set:
            continue
        tied = g in linked or (be[g] >= t and int(br[g]) in linked)
        if tied:
            dropped_eval += 1
            continue
        if val_n[i] < args.min_notes or bad[g]:
            if cap:
                rest_caps.append((cap, md5))
            continue
        (pool_cap if cap else pool_nocap).append(row(val_dir, i, md5, cap))
    rng.shuffle(pool_cap)
    rng.shuffle(pool_nocap)
    print(f'clean validation left: {len(pool_cap):,} with caption, {len(pool_nocap):,} without '
          f'(kept {min(len(pool_nocap), args.max_nocap):,})')
    pool_nocap = pool_nocap[:args.max_nocap]
    rng.shuffle(rest_caps)
    check, seen = [], set()
    for cap, md5 in rest_caps + [(r['caption'], r['name']) for r in pool_cap[args.pool_cap_head:]]:
        if len(check) == args.n_check:
            break
        if cap not in seen:
            seen.add(cap)
            check.append(dict(caption=cap, name=md5))

    # optional md5 check (tokens complete only)
    for d, rows_ in ((held_dir, eval_rows), (val_dir, pool_cap[:100] + pool_nocap[:100])):
        res = check_md5(d, [r['idx'] for r in rows_], [r['name'] for r in rows_], hashes)
        print(f'md5 check {d.name}: ' + ('skipped (tokens not complete)' if res is None
                                         else f'{len(rows_) - res}/{len(rows_)} exact-hash matches'))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows_ in (('eval', eval_rows), ('pool_cap', pool_cap), ('pool_nocap', pool_nocap),
                        ('check_captions', check)):
        with open(out / f'{name}.jsonl', 'w', encoding='utf-8') as f:
            for r in rows_:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'clean validation files dropped as tied to eval: {dropped_eval}')
    n_of = {val_dir.name: val_n, held_dir.name: held_n}
    for name, rows_ in (('eval (cap)', eval_rows[:args.n_eval_cap]), ('eval (nocap)', eval_rows[args.n_eval_cap:]),
                        ('pool_cap', pool_cap), ('pool_nocap', pool_nocap)):
        describe(name, np.array([n_of[r['source']][r['idx']] for r in rows_]), rows_)
    print(f'{"check_captions":22s} {len(check):6,} rows   (from {len(rest_caps):,} captions outside pool_cap '
          f'+ pool_cap rows from {args.pool_cap_head:,})')
    print(f'-> {out}')


if __name__ == '__main__':
    main()
