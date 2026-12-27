# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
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
    write('gemma_uk.jsonl', [dict(id=str(i), **caps('gemma')) for i in (0, 2)])
    held = tmp / 'held.json'
    held.write_text(json.dumps(dict(prompts=[dict(set='caption_census', set_id='3')])))
    subprocess.run([sys.executable, str(ROOT / 'data_prep/labels/census_captions.py'), '--sets', str(d), '--out', str(tmp / 'out'),
                    '--eligible', '', '--exclude', str(held), *extra], check=True, capture_output=True, cwd=ROOT)
    return {r['file']: r['by'] for r in map(json.loads, (tmp / 'out/gigamidi_train.free.jsonl').read_text().splitlines())}


def test_haiku_first_and_held_out_songs_left_out(tmp_path):
    assert merge(tmp_path) == {0: 'haiku', 1: 'haiku', 2: 'qwen'}


def test_one_captioner_only(tmp_path):
    assert merge(tmp_path, '--captioners', 'qwen') == {1: 'qwen', 2: 'qwen'}


def test_held_out_song_in_a_second_set(tmp_path):
    d = tmp_path / 'caption_census2'
    d.mkdir()
    (d / 'files.jsonl').write_text(json.dumps(dict(id='0', store='gigamidi_train', file=3, md5='m3')) + '\n')   # file 3 again
    (d / 'qwen.jsonl').write_text(json.dumps(dict(id='0', **{g: {n: 'x' for n in ('short', 'medium', 'long')} for g in ('en', 'uk')})) + '\n')
    held = tmp_path / 'held.json'
    held.write_text(json.dumps(dict(prompts=[dict(set='caption_census', set_id='3')])))
    merge(tmp_path)
    subprocess.run([sys.executable, str(ROOT / 'data_prep/labels/census_captions.py'), '--sets', str(tmp_path / 'caption_census'), str(d),
                    '--out', str(tmp_path / 'out2'), '--eligible', '', '--exclude', str(held)], check=True, capture_output=True, cwd=ROOT)
    assert 3 not in {r['file'] for r in map(json.loads, (tmp_path / 'out2/gigamidi_train.free.jsonl').read_text().splitlines())}


def test_without_haiku(tmp_path):
    assert merge(tmp_path, '--captioners', 'qwen', 'gemma_uk') == {0: 'gemma_uk', 1: 'qwen', 2: 'qwen'}
