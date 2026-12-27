# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Grader check, step 1c (GPU): can a grader pick the better of two musicar-L-caption pieces for the same caption?
For every C_caption clip (caption_v2 preset = the Space defaults) the same caption and seed with worse settings:

  P_raw10   no preset (no guidance schedule, no DRY, no runaway guard / tempo lock), temperature 1.0
  P_raw13   no preset, temperature 1.3

    PYTHONPATH=.:logs/gen_search/textpkgs .venv-cuda/bin/python eval/grader_check/gen_pairs.py --out <run dir>

pair_of = the C_caption clip; analyze.py reports how often each grader scores the caption_v2 piece higher.
"""

import argparse
import csv
import re
import sys
from pathlib import Path

import musicar

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clips import midi_notes, stats, window, write_and_render  # noqa: E402
from gen_musicar import midi_bytes  # noqa: E402

VARIANTS = {'P_raw10': 1.0, 'P_raw13': 1.3}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    out = Path(p.parse_args().out)
    clips = [r for r in csv.DictReader(open(out / 'manifest.csv')) if r['tier'] == 'C_caption']
    model = musicar.from_pretrained('musicar-L-caption')
    rows = []
    for c in clips:
        caption, seed = re.fullmatch(r'(.*) \[seed (\d+)\]', c['label'], re.S).groups()
        for tier, temperature in VARIANTS.items():
            clip_id = f"{tier}_{c['id'].split('_')[-1]}"
            midi = musicar.generate(model, text=caption, temperature=temperature, length_seconds=40, seed=int(seed))
            notes = window(midi_notes(midi_bytes(midi)) or [])
            if not notes:
                print(clip_id, 'EMPTY, skipped', flush=True)
                continue
            write_and_render(notes, clip_id, out)
            rows.append(dict(id=clip_id, tier=tier, label=f'{caption} [seed {seed}, T {temperature}, no preset]',
                             pair_of=c['id'], **stats(notes)))
            print(clip_id, flush=True)
    with open(out / 'manifest.csv', 'a', newline='') as f:
        csv.DictWriter(f, fieldnames=list(rows[0])).writerows(rows)
    print(f'{len(rows)} clips appended')


if __name__ == '__main__':
    main()
