# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Caption pilot, step 1: pick files of the old stores that have features and labels, and write what the captioners see.

    .venv/bin/python tools/caption_pilot/prepare.py --out results/caption_pilot [--n 5000 --pilot 1000]

Files: train splits only, no MidiCaps test rows, one file per md5, minus --exclude (earlier runs), and the rules():
15 s to --max-seconds, >= 64 notes, not drum-only, no runaway (> 150 notes/s or > 40 onsets/s; real dense
arrangements reach 40-90 notes/s with ~10 onsets/s), >= 0.3 onsets/s, not one stuck pitch. Drop counts are printed.
MidiCaps files also get MidiCaps' own time signature, tempo (BPM + word), chord summary, and its key when ours is
unsure. Strata (share of every run):
  midicaps   GigaMIDI files with a MidiCaps caption (Lakh): the reference caption for the review     20%
  styles     GigaMIDI files with GigaMIDI v2 styles or a known artist, no MidiCaps                   20%
  other      the rest of GigaMIDI (XMIDI labels or none)                                              25%
  aria       Aria-MIDI (solo piano transcriptions, genre / composer metadata)                         35%
Run order: the first --pilot rows keep the strata shares, so the 1K pilot is a prefix of the 5K run.

Tokens come from the store repo on the Hub by HTTP range reads (data/cache is not on this laptop): ~20 MB for 1K files.
Sections: 256-note chunks (the model's section size) described like the section captions (captions.section_attributes
v2), neighbours with the same description merged, then the most similar neighbours merged down to --max-sections.

Writes to --out:
  files.jsonl      id, store, file, md5, stratum (run order)
  facts.jsonl      id + facts: the only input the captioners get
  reference.jsonl  id + MidiCaps caption (EN, midicaps stratum) + template captions EN / UK of the current recipe
"""

import argparse
import csv
import json
import random
import threading
import time
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import musicar.text.captions as C  # noqa: E402
from musicar.text import artists as A  # noqa: E402
from musicar.text import vocab as V  # noqa: E402
from musicar.text.captions import (DRUM_ONLY, DT, KEY_CONF_MEDIAN, NOTE_NAMES, OPS_Q, PITCH_Q, VEL_Q,  # noqa: E402
                                   SECTION_Q_V2, StoreCaptions, _level, section_attributes, section_change)

REPO = 'datasets/Dimitri-206265/music-stores'
STRATA = dict(midicaps=0.20, styles=0.20, other=0.25, aria=0.35)
STORE_OF = dict(midicaps='gigamidi_train', styles='gigamidi_train', other='gigamidi_train', aria='aria_train')
SECTION = 256
LEVEL_WORD = dict(
    pace=dict(low='sparse', mid='moderate', high='busy'),
    rhythm=dict(low='sparse', mid='moderate', high='busy'),
    dynamics=dict(low='soft', mid='medium', high='loud'),
    register=dict(low='low', mid='middle', high='high'),
    texture=dict(low='thin (mostly single notes)', mid='medium', high='thick (stacked chords)'),
)


def note_name(p):
    p = int(round(p))
    return f'{NOTE_NAMES[p % 12]}{p // 12 - 1}'


def minutes(s):
    s = int(round(s))
    return f'{s // 60}:{s % 60:02d}'


def inst_uk(vid):
    return V.INSTRUMENT[vid][1][0][0] if V.INSTRUMENT[vid][1] else None


def instruments(prog):
    """[(vocab id, share)] of the programs with >= 2% and >= 8 notes (as the features), largest first; GM programs with
    one vocab name merged."""
    n = len(prog)
    counts = np.bincount(prog, minlength=129)
    share = {}
    for p in np.flatnonzero((counts >= 8) & (counts >= 0.02 * n)):
        vid = V.GM_TO_ID[int(p)]
        share[vid] = share.get(vid, 0) + counts[p] / n
    return sorted(share.items(), key=lambda kv: -kv[1])


def sections(tok, prog, max_sections):
    """[(start note, end note, section_attributes v2)] of the file, or [] for one section."""
    n = len(tok)
    if n <= SECTION:
        return []
    segs = [(s, min(s + SECTION, n)) for s in range(0, n, SECTION)]
    if segs[-1][1] - segs[-1][0] < SECTION // 4:          # short tail joins the chunk before it
        segs[-2:] = [(segs[-2][0], n)]
    attrs = [section_attributes(tok[a:b], prog[a:b], 'v2') for a, b in segs]
    merged = []
    for seg, at in zip(segs, attrs):
        if merged and merged[-1][2] == at:
            merged[-1] = (merged[-1][0], seg[1], at)
        else:
            merged.append((seg[0], seg[1], at))
    while len(merged) > max_sections:
        k = min(range(len(merged) - 1),
                key=lambda j: (section_change(merged[j][2], merged[j + 1][2]),
                               merged[j + 1][1] - merged[j][0]))
        a, b = merged[k][0], merged[k + 1][1]
        merged[k:k + 2] = [(a, b, section_attributes(tok[a:b], prog[a:b], 'v2'))]
    return merged if len(merged) > 1 else []


def section_fact(at, t0, t1, tok, prog):
    drums = 'only drums' if at.get('drums') else 'without drums' if at.get('no_drums') or at.get('solo') else 'with drums'
    d = {'from': minutes(t0), 'to': minutes(t1),
         'instruments': [vid for vid, _ in instruments(prog)] if not at.get('drums') else ['drums'],
         'drums': drums}
    for k in ('rhythm', 'dynamics', 'register', 'texture'):
        if k == 'register' and at.get('drums') or k == 'texture' and (prog != 128).sum() < 8:
            continue
        d[k] = LEVEL_WORD[k][at.get(k, 'mid')]
    return d


def facts(caps, i, tok, prog, max_sections):
    out = _facts(caps, i, tok, prog, max_sections)
    mc = (caps.labels.get(int(i)) or {}).get('midicaps') or {}
    if mc and not mc.get('test_set'):        # Lakh files: MidiCaps' fields read from the MIDI file itself
        key = str(mc.get('key') or '').split()
        if out.get('key') is None and len(key) == 2 and key[0] in V.KEY_UK and key[1] in V.MODE_UK:
            out['key'] = f'{key[0]} {key[1]}'
            out['key_uk'] = f'{V.KEY_UK[key[0]]} {V.MODE_UK[key[1]][0]}'
        if mc.get('time_signature'):
            out['time_signature'] = mc['time_signature']
        if mc.get('tempo'):
            out['tempo_bpm'] = int(round(float(mc['tempo'])))
            if mc.get('tempo_word'):
                out['tempo_word'] = mc['tempo_word']
        if mc.get('chord_summary'):
            out['chords'] = list(mc['chord_summary'])
    return out


def _facts(caps, i, tok, prog, max_sections):
    f = caps.features
    i = int(i)
    seconds = float(f['seconds'][i])
    out = {'length': minutes(seconds), 'seconds': round(seconds)}
    drum_only = f['drums'][i] >= DRUM_ONLY
    inst = instruments(prog)
    out['instruments'] = [{'name': vid, 'uk': inst_uk(vid), 'share': f'{share:.0%}'} for vid, share in inst]
    pitched = [vid for vid, _ in inst if vid != 'drums']
    out['ensemble'] = ('drums only' if drum_only else f'solo {pitched[0]}' if len(pitched) == 1 and
                       not any(v == 'drums' for v, _ in inst) else f'{len(pitched)} pitched instruments' +
                       (' + drums' if any(v == 'drums' for v, _ in inst) else ', no drums'))
    key = int(f['key'][i])
    if key >= 0 and f['key_conf'][i] >= KEY_CONF_MEDIAN and not drum_only:
        tonic, mode = NOTE_NAMES[key % 12], 'minor' if key >= 12 else 'major'
        out['key'] = f'{tonic} {mode}'
        out['key_uk'] = f'{V.KEY_UK[tonic]} {V.MODE_UK[mode][0]}'
    else:
        out['key'] = None
    out['pace'] = f"{LEVEL_WORD['pace'][_level(f['ops'][i], OPS_Q) or 'mid']} ({f['ops'][i]:.1f} onsets/s)"
    out['dynamics'] = LEVEL_WORD['dynamics'][_level(f['vel_mean'][i], VEL_Q) or 'mid']
    if not drum_only:
        out['register'] = (f"{LEVEL_WORD['register'][_level(f['pitch_mean'][i], PITCH_Q) or 'mid']} "
                           f"(mostly {note_name(f['pitch_lo'][i])}-{note_name(f['pitch_hi'][i])})")
        out['texture'] = LEVEL_WORD['texture'][_level(f['notes_per_onset'][i], SECTION_Q_V2['texture']) or 'mid']
    genres, moods = caps.genre_mood(i)
    out['genre'] = sorted(V.GENRE[g]['en'][0] for g in genres if V.GENRE[g].get('en'))
    out['mood'] = sorted(V.MOOD[m]['en'][0] for m in moods if V.MOOD[m].get('en'))
    if i in caps.artist:
        a = A.ARTISTS[caps.artist[i]]
        out['composer_or_artist'] = a['en'][0]
        out['composer_or_artist_uk'] = a['uk'][0][0] if a['uk'] else (a['en'][0] if a['band'] else None)
    secs = sections(tok, prog, max_sections)
    if secs:
        onset = np.cumsum(tok[:, 3].astype(np.int64)) * DT
        onset -= onset[0]
        out['sections'] = [section_fact(at, onset[a], onset[b] if b < len(tok) else seconds, tok[a:b], prog[a:b])
                           for a, b, at in secs]
    return out


class HubStore:
    """Ranged reads of one file's notes from a store on the Hub."""

    def __init__(self, fs, name):
        self.fs, self.name = fs, name
        with fs.open(f'{REPO}/{name}/offsets.npy', 'rb') as fh:
            self.offsets = np.load(fh).astype(np.int64)
        self.has_programs = fs.exists(f'{REPO}/{name}/programs.u8')
        self.local = threading.local()           # one open handle per thread and file: no re-resolve per read

    def _handle(self, part):
        h = getattr(self.local, part, None)
        if h is None:
            h = self.fs.open(f'{REPO}/{self.name}/{part}', 'rb', block_size=2 ** 16)
            setattr(self.local, part, h)
        return h

    def read(self, i):
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        for attempt in range(5):
            try:
                fh = self._handle('tokens.u16')
                fh.seek(a * 8)
                tok = np.frombuffer(fh.read((b - a) * 8), np.uint16).reshape(-1, 4).copy()
                if self.has_programs:
                    fh = self._handle('programs.u8')
                    fh.seek(a)
                    prog = np.frombuffer(fh.read(b - a), np.uint8).astype(np.int64)
                else:
                    prog = np.zeros(len(tok), np.int64)      # Aria: solo piano
                return tok, prog
            except Exception:  # noqa: BLE001 -- network hiccup: fresh handles, back off, retry
                self.local.__dict__.clear()
                time.sleep(2 ** attempt)
        raise RuntimeError(f'{self.name} file {i}: Hub read failed 5 times')


def rules(f, max_seconds):
    """Cleaning rules decidable from the feature table: {rule: bool array of files that pass it}."""
    pitched = f['drums'] < DRUM_ONLY
    return {
        f'length 15-{max_seconds} s': (f['seconds'] >= 15) & (f['seconds'] <= max_seconds),
        '>= 64 notes': f['n_notes'] >= 64,
        'not drum-only': pitched,
        'no runaway (<= 150 notes/s, <= 40 onsets/s)': (f['nps'] <= 150) & (f['ops'] <= 40),
        '>= 0.3 onsets/s': f['ops'] >= 0.3,
        'not one stuck pitch (pitch sd >= 1)': ~pitched | (f['pitch_std'] >= 1.0),
    }


def census_kept(census_dir, sizes):
    """{store: old idx -> census row} and {store: bool mask over the old store's files}: the file is in the census
    store of the same name (kept at the census 'loose' level) and has no earlier near-copy at MinHash J >= 0.8
    (best_est of minhash_full.py, raw signature estimate)."""
    z = np.load(Path(census_dir) / 'minhash_full_files.npz')
    names = [str(x) for x in z['stores']]
    rows, kept = {}, {}
    for store, n in sizes.items():
        old_idx = []
        with open(Path(census_dir) / 'cache' / store / 'files.csv') as f:
            for r in csv.DictReader(f):
                old_idx.append(int(r['idx']) if r['store'] == store else -1)
        old_idx = np.array(old_idx, np.int64)
        sel = z['store'] == names.index(store)
        best = np.zeros(len(old_idx), np.float32)
        best[z['sidx'][sel]] = z['best_est'][sel]
        ok = (old_idx >= 0) & ~(best >= 0.8)
        if old_idx.max() >= n:
            raise SystemExit(f'census {store}/files.csv points past the local {store} ({old_idx.max()} >= {n} files): '
                             f'built from another version of that store, its rows cannot be mapped')
        rows[store] = {int(i): r for r, i in enumerate(old_idx) if i >= 0}
        kept[store] = np.zeros(n, bool)
        kept[store][old_idx[ok]] = True
    return rows, kept


class LocalStore:
    """Reads of old-store files from a local census store (same token layout), by census row."""

    def __init__(self, path, rows):
        self.offsets = np.load(Path(path) / 'offsets.npy').astype(np.int64)
        n = int(self.offsets[-1])
        self.tok = np.memmap(Path(path) / 'tokens.u16', np.uint16, 'r', shape=(n, 4))
        prog = Path(path) / 'programs.u8'
        self.prog = np.memmap(prog, np.uint8, 'r', shape=(n,)) if prog.exists() else None
        self.rows = rows

    def read(self, i):
        r = self.rows[i]
        a, b = int(self.offsets[r]), int(self.offsets[r + 1])
        tok = np.array(self.tok[a:b])
        prog = np.array(self.prog[a:b]).astype(np.int64) if self.prog is not None else np.zeros(len(tok), np.int64)
        return tok, prog


def candidates(caps, rows_ok, max_seconds, report=None):
    """Files passing every rule and rows_ok; report: dict name -> per-rule drop counts among rows_ok."""
    r = rules(caps.features, max_seconds)
    ok = rows_ok.copy()
    for name, passed in r.items():
        if report is not None:
            report[name] = int((rows_ok & ~passed).sum())
        ok &= passed
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default='results/caption_pilot')
    p.add_argument('--n', type=int, default=5000)
    p.add_argument('--pilot', type=int, default=1000)
    p.add_argument('--max-sections', type=int, default=6)
    p.add_argument('--seed', type=int, default=20261216)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--max-seconds', type=int, default=600, help='rule: longest file kept')
    p.add_argument('--exclude', nargs='*', default=[], help="files.jsonl of earlier runs: their files aren't picked")
    p.add_argument('--strata', default=None,
                   help="shares per stratum, e.g. 'midicaps=0.4,styles=0.4,other=0.2' (default: the pilot's)")
    p.add_argument('--census', default=None,
                   help='census work dir (census_work on the USB drive): only files the census keeps at MinHash '
                        'J < 0.8 (first copies), tokens read from its local stores (no Hub reads)')
    args = p.parse_args()
    strata = ({k: float(v) for k, v in (x.split('=') for x in args.strata.split(','))} if args.strata
              else dict(STRATA))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    C.MIDICAPS_FULL = 0.0          # reference templates: always the rendered template, the MidiCaps text is its own field

    caps = {s: StoreCaptions(s, labels_dir=ROOT / 'data/labels', captions_dir=ROOT / 'data/captions')
            for s in ('gigamidi_train', 'aria_train')}
    g = caps['gigamidi_train']
    n_g = len(g.features['seconds'])
    is_mc, is_test, is_style, dup = (np.zeros(n_g, bool) for _ in range(4))
    seen_md5 = set()
    for i in sorted(g.labels):
        row = g.labels[i]
        mc = row.get('midicaps')
        if mc:
            is_mc[i] = True
            is_test[i] = bool(mc.get('test_set'))
        if i in g.gm_ids or i in g.artist:
            is_style[i] = True
        if row.get('md5'):
            dup[i] = row['md5'] in seen_md5
            seen_md5.add(row['md5'])
    n_a = len(caps['aria_train'].features['seconds'])
    excluded = {'gigamidi_train': np.zeros(n_g, bool), 'aria_train': np.zeros(n_a, bool)}
    for path in args.exclude:
        for row in (json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()):
            if row['store'] in excluded:             # rows of other stores (the Galaxy sample) are not candidates here
                excluded[row['store']][row['file']] = True
    print(f"excluded from earlier runs: {sum(int(e.sum()) for e in excluded.values()):,}; MidiCaps test rows: "
          f"{int(is_test.sum()):,}; repeated md5: {int(dup.sum()):,}")
    keep_g = ~is_test & ~dup & ~excluded['gigamidi_train']
    keep_a = ~excluded['aria_train']
    census_rows = {}
    if args.census:
        sizes = {st: n for st, n in (('gigamidi_train', n_g), ('aria_train', n_a))
                 if any(STORE_OF[s] == st and share > 0 for s, share in strata.items())}
        census_rows, kept = census_kept(args.census, sizes)
        print('census: kept at J < 0.8 of the old stores: '
              + ', '.join(f'{st} {int(kept[st].sum()):,} / {n:,}' for st, n in sizes.items()))
        keep_g &= kept.get('gigamidi_train', np.ones(n_g, bool))
        keep_a &= kept.get('aria_train', np.ones(n_a, bool))
    reports = {s: {} for s in strata}
    masks = {
        'midicaps': (g, is_mc & keep_g), 'styles': (g, is_style & ~is_mc & keep_g),
        'other': (g, ~is_style & ~is_mc & keep_g), 'aria': (caps['aria_train'], keep_a),
    }
    pools = {s: np.flatnonzero(candidates(masks[s][0], masks[s][1], args.max_seconds, reports[s])) for s in strata}
    print('dropped by each rule (a file can fail several):')
    for name in rules(g.features, args.max_seconds):
        print(f'  {name:38s} ' + '  '.join(f'{s} {reports[s][name]:>8,}' for s in strata))
    picked = {}
    for s, share in strata.items():
        k = round(share * args.n)
        picked[s] = rng.choice(pools[s], size=k, replace=False)
        print(f'{s:9s} pool {len(pools[s]):>9,}  picked {k:,}')
    order = []
    for s in strata:                                  # pilot prefix: each stratum's first share * pilot files
        k = round(strata[s] * args.pilot)
        order += [(s, int(i)) for i in picked[s][:k]]
    rng.shuffle(order)
    rest = [(s, int(i)) for s in strata for i in picked[s][round(strata[s] * args.pilot):]]
    rng.shuffle(rest)
    order += rest

    if args.census and all((Path(args.census) / 'cache' / name / 'tokens.u16').exists() for name in census_rows):
        stores = {name: LocalStore(Path(args.census) / 'cache' / name, census_rows[name]) for name in census_rows}
    else:                                             # no census tokens on the drive: same files from the Hub stores
        from huggingface_hub import HfFileSystem
        fs = HfFileSystem()
        stores = {name: HubStore(fs, name) for name in ('gigamidi_train', 'aria_train')}

    def one(job):
        n, (stratum, i) = job
        store = STORE_OF[stratum]
        tok, prog = stores[store].read(i)
        c = caps[store]
        row = c.labels.get(i, {})
        fid = f'{n:05d}'
        file_row = dict(id=fid, store=store, file=i, md5=row.get('md5'), stratum=stratum)
        if census_rows:
            file_row['census_row'] = int(census_rows[store][i])    # row in the census store of the same name
        fact = dict(id=fid, facts=facts(c, i, tok, prog, args.max_sections))
        r = random.Random(f'{args.seed}-{i}')
        ref = dict(id=fid, midicaps=(row.get('midicaps') or {}).get('caption'),
                   template_en=c.caption(i, r, 'en'), template_uk=c.caption(i, r, 'uk'))
        return file_row, fact, ref

    jobs = list(enumerate(order))
    done = 0
    with ThreadPoolExecutor(args.workers) as ex, open(out / 'files.jsonl', 'w') as ff, \
            open(out / 'facts.jsonl', 'w') as fa, open(out / 'reference.jsonl', 'w') as fr:
        for file_row, fact, ref in ex.map(one, jobs):
            ff.write(json.dumps(file_row) + '\n')
            fa.write(json.dumps(fact, ensure_ascii=False) + '\n')
            fr.write(json.dumps(ref, ensure_ascii=False) + '\n')
            done += 1
            if done % 250 == 0:
                print(f'  {done:,} / {len(jobs):,} files', flush=True)
    print(f'wrote {out}/files.jsonl, facts.jsonl, reference.jsonl ({len(jobs):,} files, first {args.pilot} = pilot)')


if __name__ == '__main__':
    main()
