# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Grader check, step 1b (GPU): musicar's own tiers as 30 s clips, rendered with every soundfont.

    PYTHONPATH=.:logs/gen_search/textpkgs .venv-cuda/bin/python eval/grader_check/gen_musicar.py --out <run dir>

  C_caption   musicar-L-caption v2, Space defaults (preset caption_v2), MidiCaps captions of held-out GigaMIDI files
  C_showcase  the user's picked musicar-L-caption pieces in Showcase_songs/ (not generated here)
  D_weak      musicar-S version 1, no caption, temperature 1.25
Appends to <out>/manifest.csv (same columns as build_tiers.py; label = the caption / settings + seed).
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import musicar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import midi_notes, stats, window, write_and_render  # noqa: E402

REPO = Path('/home/dmytro-hilei/pythonProjects/MusicAutoregresiveModel')
LABELS = REPO / 'data/labels/gigamidi_heldout_validation.jsonl'


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--n-caption', type=int, default=40)
    p.add_argument('--n-weak', type=int, default=40)
    p.add_argument('--weak-temperature', type=float, default=1.25)
    return p.parse_args()


def captions(n, rng):
    rows = [json.loads(line) for line in open(LABELS, encoding='utf-8')]
    caps = [r['midicaps']['caption'] for r in rows if 'midicaps' in r]
    return rng.sample(caps, n)


def midi_bytes(midi):
    import io
    buf = io.BytesIO()
    midi.write(buf)
    return buf.getvalue()


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    rows = []

    def add(tier, label, notes):
        clip_id = f'{tier}_{sum(r["tier"] == tier for r in rows):03d}'
        if not notes:
            print(clip_id, 'EMPTY, skipped', flush=True)
            return
        write_and_render(notes, clip_id, out)
        rows.append(dict(id=clip_id, tier=tier, label=label, pair_of='', **stats(notes)))
        print(clip_id, label[:70], flush=True)

    for d in sorted((REPO / 'Showcase_songs').iterdir()):
        for mid in d.glob('*.mid'):
            add('C_showcase', f'{d.name}/{mid.name}', window(midi_notes(str(mid)) or []))

    model = musicar.from_pretrained('musicar-L-caption')
    for caption in captions(args.n_caption, rng):
        seed = rng.randrange(2 ** 31)
        midi = musicar.generate(model, text=caption, preset='caption_v2', length_seconds=40, seed=seed)
        add('C_caption', f'{caption} [seed {seed}]', window(midi_notes(midi_bytes(midi)) or []))
    del model

    model = musicar.from_pretrained('musicar-S', revision='v1')
    for _ in range(args.n_weak):
        seed = rng.randrange(2 ** 31)
        midi = musicar.generate(model, n_notes=700, temperature=args.weak_temperature, seed=seed)
        add('D_weak', f'musicar-S T {args.weak_temperature} [seed {seed}]', window(midi_notes(midi_bytes(midi)) or []))

    with open(out / 'manifest.csv', 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if f.tell() == 0:
            w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} clips appended -> {out / "manifest.csv"}')


if __name__ == '__main__':
    main()
