# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Grader check, step 1a (CPU): the human-made and synthetic tiers as 30 s clips, rendered with every soundfont.

    PYTHONPATH=. .venv-cuda/bin/python eval/grader_check/build_tiers.py --out /media/.../grader_check/run1

Tiers (expected order A > B > E > F; C / D, musicar's own, come from gen_musicar.py):
  A_pop     Lakh clean_midi: one song from each of the 40 artists with the most files (most-covered = best known)
  A_piano   MAESTRO v3 performances of famous composers (30, at most 3 per composer)
  A_pdmx    PDMX scores rated >= 4.5 by >= 10 users, all_valid subset (30, one per artist)
  B_xmidi   random XMIDI files: ordinary scraped MIDI (40)
  E_<kind>  a corrupted copy of an A clip (40; pair_of = the original's id): shuffled 2 s segments, random
            velocities, one track a tritone off, 60 ms onset jitter, 30% wrong notes (+-1-2 semitones)
  F_random  random notes, 2-4 instruments (20)
Every clip goes through musicar's tokenizer (20 ms grid, 32 velocity bins), starts at its first note and is cut at
30 s. Manifest: <out>/manifest.csv. Lakh / PDMX / XMIDI MIDI stay private (no public song data).
"""

import argparse
import csv
import random
import re
import sys
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import DRUM_PROGRAM, WINDOW, midi_notes, stats, window, write_and_render  # noqa: E402

DATA = Path('/home/dmytro-hilei/pythonProjects/MusicAutoregresiveModel/data')
LAKH = Path('/media/dmytro-hilei/40B0-A677/musicar/grader_check/lakh/clean_midi.tar.gz')
COMPOSERS = ('Frédéric Chopin', 'Johann Sebastian Bach', 'Ludwig van Beethoven', 'Wolfgang Amadeus Mozart',
             'Claude Debussy', 'Franz Liszt', 'Franz Schubert', 'Robert Schumann', 'Sergei Rachmaninoff',
             'Johannes Brahms', 'Pyotr Ilyich Tchaikovsky', 'Maurice Ravel', 'Joseph Haydn', 'Felix Mendelssohn')
MIN_NOTES = 40


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n-pop', type=int, default=40)
    p.add_argument('--n-piano', type=int, default=30)
    p.add_argument('--n-pdmx', type=int, default=30)
    p.add_argument('--n-xmidi', type=int, default=40)
    p.add_argument('--n-corrupt', type=int, default=40)
    p.add_argument('--n-random', type=int, default=20)
    return p.parse_args()


def usable(notes):
    """A clip worth scoring: enough notes and at least 20 s of music in the window."""
    return notes and len(notes) >= MIN_NOTES and max(n[0] for n in notes) >= 20.0


def pick_lakh(n, rng):
    """{name: bytes} of one song per top-n artist (by file count) in clean_midi; names 'Artist/Song.mid'."""
    with tarfile.open(LAKH) as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.lower().endswith('.mid')]
        by_artist = defaultdict(list)
        for m in members:
            parts = m.name.split('/')
            if len(parts) >= 3 and not re.search(r'\.\d+\.mid$', m.name, re.I):  # skip 'Song.1.mid' alternates
                by_artist[parts[-2]].append(m)
        top = [a for a, _ in Counter({a: len(v) for a, v in by_artist.items()}).most_common(n * 2)]
        out = {}
        for artist in top:
            for m in rng.sample(by_artist[artist], min(4, len(by_artist[artist]))):
                notes = window(midi_notes(tar.extractfile(m).read()) or [])
                if usable(notes):
                    out[f'{artist}/{Path(m.name).stem}'] = notes
                    break
            if len(out) == n:
                break
    return out


def pick_maestro(n, rng):
    rows = list(csv.DictReader(open(DATA / 'datasets' / 'maestro-v3.0.0' / 'maestro-v3.0.0.csv', encoding='utf-8')))
    rows = [r for r in rows if r['canonical_composer'] in COMPOSERS]
    rng.shuffle(rows)
    out, per = {}, Counter()
    for r in rows:
        if per[r['canonical_composer']] >= 3:
            continue
        notes = window(midi_notes(str(DATA / 'maestro-v3.0.0' / r['midi_filename'])) or [])
        if usable(notes):
            out[f"{r['canonical_composer']}: {r['canonical_title']}"] = notes
            per[r['canonical_composer']] += 1
        if len(out) == n:
            break
    return out


def pick_pdmx(n, rng):
    csv.field_size_limit(10 ** 8)
    rows = []
    with open(DATA / 'pdmx' / 'PDMX.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            try:
                ok = (float(r['rating']) >= 4.5 and int(r['n_ratings']) >= 10 and r['subset:all_valid'] == 'True'
                      and float(r['song_length.seconds']) >= 40)
            except ValueError:
                continue
            if ok:
                rows.append(r)
    rng.shuffle(rows)
    want, seen = {}, set()
    for r in rows:
        artist = r['artist_name'] if r['artist_name'] != 'NA' else r['composer_name']
        if artist in seen and artist != 'NA':
            continue
        seen.add(artist)
        want[r['mid'].lstrip('./')] = f"{artist}: {r['title']} (rating {r['rating']}, n {r['n_ratings']})"
        if len(want) >= n * 2:
            break
    out = {}
    with tarfile.open(DATA / 'pdmx' / 'mid.tar.gz', 'r|gz') as tar:  # one streaming pass
        for m in tar:
            name = m.name.lstrip('./')
            if name in want and len(out) < n:
                notes = window(midi_notes(tar.extractfile(m).read()) or [])
                if usable(notes):
                    out[want[name]] = notes
    return out


def pick_xmidi(n, rng):
    z = zipfile.ZipFile(DATA / 'xmidi' / 'XMIDI.zip')
    names = [x for x in z.namelist() if x.lower().endswith(('.mid', '.midi'))]
    out = {}
    for name in rng.sample(names, n * 3):
        notes = window(midi_notes(z.read(name)) or [])
        if usable(notes):
            out[Path(name).stem] = notes
        if len(out) == n:
            break
    return out


def corrupt(notes, kind, rng):
    if kind == 'shuffle':
        seg = 2.0
        parts = defaultdict(list)
        for nt in notes:
            parts[int(nt[0] // seg)].append(nt)
        order = list(parts)
        rng.shuffle(order)
        return sorted((new * seg + (nt[0] - old * seg),) + nt[1:] for new, old in enumerate(order) for nt in parts[old])
    if kind == 'velocity':
        return [nt[:4] + (rng.randint(20, 127),) for nt in notes]
    if kind == 'tritone':
        progs = [p for p in {nt[1] for nt in notes} if p != DRUM_PROGRAM]
        target = rng.choice(progs) if progs else None
        return [(nt[0], nt[1], min(127, nt[2] + 6) if nt[1] == target else nt[2], nt[3], nt[4]) for nt in notes]
    if kind == 'jitter':
        return sorted((max(0.0, nt[0] + rng.gauss(0, 0.06)),) + nt[1:] for nt in notes)
    if kind == 'wrong':
        return [(nt[0], nt[1], max(0, min(127, nt[2] + rng.choice((-2, -1, 1, 2))))
                 if nt[1] != DRUM_PROGRAM and rng.random() < 0.3 else nt[2], nt[3], nt[4]) for nt in notes]
    raise ValueError(kind)


def random_notes(rng):
    progs = rng.sample([0, 4, 24, 25, 32, 33, 40, 48, 56, 65, 73, 80, 88], rng.randint(2, 4))
    notes, t = [], 0.0
    while t < WINDOW:
        t += rng.expovariate(6.0)
        notes.append((t, rng.choice(progs), rng.randint(36, 96), rng.uniform(0.08, 1.5), rng.randint(30, 120)))
    return window(notes, start=0.0)


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    rows = []

    def add(tier, label, notes, pair_of=''):
        clip_id = f'{tier}_{sum(r["tier"] == tier for r in rows):03d}'
        write_and_render(notes, clip_id, out)
        rows.append(dict(id=clip_id, tier=tier, label=label, pair_of=pair_of, **stats(notes)))
        print(clip_id, label[:70], flush=True)
        return clip_id

    tiers = {}
    for tier, fn, n in (('A_pop', pick_lakh, args.n_pop), ('A_piano', pick_maestro, args.n_piano),
                        ('A_pdmx', pick_pdmx, args.n_pdmx), ('B_xmidi', pick_xmidi, args.n_xmidi)):
        picked = fn(n, rng)
        tiers[tier] = [(add(tier, label, notes), notes) for label, notes in picked.items()]
    sources = [x for t in ('A_pop', 'A_pdmx', 'A_piano') for x in tiers[t]]
    rng.shuffle(sources)
    kinds = ('shuffle', 'velocity', 'tritone', 'jitter', 'wrong')
    for i, (orig_id, notes) in enumerate(sources[:args.n_corrupt]):
        kind = kinds[i % len(kinds)]
        add(f'E_{kind}', f'{kind} of {orig_id}', corrupt(notes, kind, rng), pair_of=orig_id)
    for i in range(args.n_random):
        add('F_random', f'random {i}', random_notes(rng))

    with open(out / 'manifest.csv', 'a' if (out / 'manifest.csv').exists() else 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if f.tell() == 0:
            w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} clips -> {out / "manifest.csv"}')


if __name__ == '__main__':
    main()
