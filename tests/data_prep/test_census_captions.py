"""census_captions.py: whose captions end up in the training files."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def merge(tmp, *extra):
    d = tmp / 'caption_census'
    d.mkdir(exist_ok=True)
    write = lambda name, rows: (d / name).write_text(''.join(json.dumps(r) + '\n' for r in rows))  # noqa: E731
    write('files.jsonl', [dict(id=str(i), store='gigamidi_train', file=i, md5=f'm{i}') for i in range(4)])
    caps = lambda who: {g: {n: f'{who} {g} {n}' for n in ('short', 'medium', 'long')} for g in ('en', 'uk')}  # noqa: E731
    write('haiku.jsonl', [dict(id=str(i), **caps('haiku')) for i in (0, 1)])
    write('qwen.jsonl', [dict(id=str(i), **caps('qwen')) for i in (1, 2, 3)])
    held = tmp / 'held.json'
    held.write_text(json.dumps(dict(prompts=[dict(set='caption_census', set_id='3')])))
    subprocess.run([sys.executable, str(ROOT / 'data_prep/labels/census_captions.py'), '--sets', str(d), '--out', str(tmp / 'out'),
                    '--eligible', '', '--exclude', str(held), *extra], check=True, capture_output=True, cwd=ROOT)
    return {r['file']: r['by'] for r in map(json.loads, (tmp / 'out/gigamidi_train.free.jsonl').read_text().splitlines())}


def test_haiku_first_and_held_out_songs_left_out(tmp_path):
    assert merge(tmp_path) == {0: 'haiku', 1: 'haiku', 2: 'qwen'}


def test_one_captioner_only(tmp_path):
    assert merge(tmp_path, '--captioners', 'qwen') == {1: 'qwen', 2: 'qwen'}
