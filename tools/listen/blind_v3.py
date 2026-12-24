"""Blind test of V3's decoding settings: V3 (r0_pfinh) with caption_v2 as shipped ("previous") against caption_v2 +
caption_v3 ("tuned", the V3 search's winner f1). One take per caption and setting, the same seed for both, nothing picked.

    python tools/listen/blind_v3.py make [--only N]   # MIDI + MP3 of both settings -> samples/blind_v3_tuned/{previous,tuned}/
    python tools/listen/blind_v3.py page              # web/public/blind/: index.html + loudness-matched clips, A / B shuffled

The page is git-ignored (V3 output, and the key would give the test away); the private V3 server serves it at /blind/.
"""

import argparse
import base64
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'samples' / 'blind_v3_tuned'
PAGE = ROOT / 'web' / 'public' / 'blind'
TEMPLATE = Path(__file__).with_name('blind_page.html')
CHECKPOINT = '/data/musicar_checkpoints/r0_pfinh'
SOUNDFONT = '/usr/share/sounds/sf2/FluidR3_GM.sf2'
SECONDS = 45
SETTINGS = {'previous': ['caption_v2'], 'tuned': ['caption_v2', 'caption_v3']}
# the ten captions of the earlier blind tests (samples/blind_v2_vs_pc), then short ones: on those V2's DRY 16 looped
CAPS = [
    'A slow sad piano solo in A minor',
    'A fast energetic rock song in E minor with electric guitar, bass and drums at 150 bpm',
    'A calm classical piece for string quartet in D major',
    'An upbeat jazz tune in F major with piano, double bass, saxophone and drums',
    'A dreamy ambient soundtrack with synth pads and choir at 70 bpm',
    'A cheerful folk dance in G major for violin, accordion and acoustic guitar',
    'An epic orchestral piece in C minor with brass, strings and timpani',
    'A quiet lullaby in C major for harp and flute at 60 bpm',
    'Повільна сумна балада у ре мінорі для фортепіано та віолончелі',
    'Швидкий веселий поп-трек у соль мажорі з гітарою, басом та ударними',
    'Sad piano',
    'Funky bass groove',
    'Lo-fi hip hop beat',
    'Romantic waltz',
    'Тривожна музика для фільму',
    'Весела музика для дітей',
]


def make(only=None):
    sys.path.insert(0, str(ROOT))
    from musicar.data.midi_io import render_mp3
    from musicar.generation import piece as P
    gen = P.Generator(CHECKPOINT)
    for name, presets in SETTINGS.items():
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        info = []
        for i, text in enumerate(CAPS[:only]):
            s = P.settings(presets, text=text, num_samples=1, seed=100 + i, length_seconds=SECONDS, checkpoint=CHECKPOINT,
                           no_mp3=True)
            p = gen.run(s)[0]
            f = out / f'{i:02d}.mid'
            p.midi(s.max_polyphony, s.max_delta).write(str(f))
            render_mp3(f, SOUNDFONT)
            info.append(dict(i=i, text=text, notes=p.new_notes, seconds=round(p.seconds, 1), eos=bool(p.eos),
                             match=p.score and p.score['match'], checks=p.score and p.score['checks']))
            print(name, info[-1], flush=True)
        (out / 'info.json').write_text(json.dumps(info, ensure_ascii=False, indent=1))


def clip(src, dst):
    """Loudness-matched MP3 without metadata (so the file can't tell which setting made it)."""
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(src), '-map_metadata', '-1', '-af', 'loudnorm=I=-18:TP=-2:LRA=11',
                    '-ar', '44100', '-b:a', '128k', str(dst)], check=True)


def page():
    info = json.loads((OUT / 'previous' / 'info.json').read_text())
    rng = random.Random(20261224)
    (PAGE / 'clips').mkdir(parents=True, exist_ok=True)
    for old in (PAGE / 'clips').glob('*.mp3'):
        old.unlink()
    items, key = [], []
    for x in info:
        a = rng.choice(['previous', 'tuned'])
        b = 'tuned' if a == 'previous' else 'previous'
        tag = ''.join(rng.choice('abcdefghijkmnpqrstuvwxyz23456789') for _ in range(8))  # names say nothing
        for side, name in (('a', a), ('b', b)):
            clip(OUT / name / f"{x['i']:02d}.mp3", PAGE / 'clips' / f'{tag}_{side}.mp3')
        items.append(dict(text=x['text'], a=f'clips/{tag}_a.mp3', b=f'clips/{tag}_b.mp3'))
        key.append(a)
    data = dict(test='v3_tuned_1', names=dict(previous='V3 + previous preset (caption_v2)', tuned='V3 tuned (search winner f1)'),
                items=items, key=base64.b64encode(json.dumps(key).encode()).decode())
    html = TEMPLATE.read_text().replace('__DATA__', json.dumps(data, ensure_ascii=False))
    (PAGE / 'index.html').write_text(html)
    (OUT / 'key.json').write_text(json.dumps(key))
    print(f'{PAGE / "index.html"}: {len(items)} pairs; key in {OUT / "key.json"}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('what', choices=['make', 'page'])
    ap.add_argument('--only', type=int, help='make: the first N captions only (a quick check)')
    a = ap.parse_args()
    make(a.only) if a.what == 'make' else page()
