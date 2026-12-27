# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Data tools of the table sweep (cloud/campaigns/table_sweep): the 18 classifier genres read from caption words,
build_tables.py --genre-npz / --named, tools/table_sweep/labels.py (labels and captions moved to a store by md5, held-out
songs and Haiku captions refused), fetch_gigamidi.py on a local parquet, and the caption head with the classifier genres.
Run: python tests/tools/test_table_sweep.py (or pytest tests/)."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import ROOT, make_store, notes, run  # noqa: E402
from musicar.text.table_head import ARIA_GENRES, CLASSIFIER_GENRES, NAMED, parse_genres  # noqa: E402

PY = sys.executable
MD5 = [f'{i:032x}' for i in range(1, 7)]


def py(*args, check=True):
    r = subprocess.run([PY, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if check:
        assert r.returncode == 0, r.stdout + r.stderr
    return r


def v1ish_store(d, name='sweep_train', n=6):
    """A store with files.csv md5s (as v1_stream writes them) and programs."""
    files = [notes(100 + 10 * i, seed=i) for i in range(n)]
    progs = [np.full(len(f), (0, 24, 33, 128, 0, 40)[i % 6], np.uint8) for i, f in enumerate(files)]
    make_store(d / name, files, progs)
    with open(d / name / 'files.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['source', 'md5', 'notes'])
        for i, x in enumerate(files):
            w.writerow([MD5[i], MD5[i], len(x)])
    return d / name


def test_classifier_genre_words():
    c = CLASSIFIER_GENRES
    assert len(c) == 18 and len(set(c)) == 18
    assert parse_genres('heavy metal riffs', c) == ['metal'] and parse_genres('heavy metal riffs') == ['rock']
    assert parse_genres('a punk rock anthem', c) == ['rock', 'punk']
    assert parse_genres('Happy electronic pop piece', c) == ['pop', 'electronic']
    assert parse_genres('video game music', c) == ['game'] and parse_genres('chiptune loop', c) == ['game']
    assert parse_genres('salsa with brass', c) == ['latin'] and parse_genres('bossa nova guitar', c) == ['latin']
    assert parse_genres('rhythm and blues groove', c) == ['rnb']  # not blues
    assert parse_genres('хіп-хоп біт', c) == ['hiphop'] and parse_genres('кантрі пісня', c) == ['country']
    assert parse_genres('реггі', c) == ['reggae'] and parse_genres('класична музика', c) == ['classical']
    for t in ('metallic sound', 'a soulful piano', 'a scale exercise', 'a rapid run', 'popular tune', 'skating waltz'):
        assert parse_genres(t, c) == [], t
    assert parse_genres('calm ambient pads', ARIA_GENRES) == ['ambient']  # the Aria list keeps its own words


def test_build_tables_genre_npz_and_named():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        store = v1ish_store(d)
        lab = d / 'labels'
        lab.mkdir()
        # the classifier table: files 0-3 listed (file 2 not known), 4-5 missing; one md5 that no store has
        g_md5 = np.array([MD5[3], 'f' * 32, MD5[0], MD5[2], MD5[1]], dtype='S32')
        prob = np.zeros((5, 18), np.float16)
        for r, cls in enumerate((7, 0, 3, 5, 12)):
            prob[r, cls] = 0.8
            prob[r, (cls + 1) % 18] = 0.2
        np.savez(d / 'genre_table.npz', md5=g_md5, prob=prob, known=np.array([1, 1, 1, 0, 1], bool),
                 classes=np.array(CLASSIFIER_GENRES))
        py('data_prep/labels/computed/song_features.py', '--stores', store, '--out-dir', lab, '--workers', 2)
        from musicar.data.paths import label_file
        assert label_file(store.name, '.features.npz', lab).exists()
        py('tools/pilots/build_tables.py', '--store', store, '--labels', lab, '--genre-npz', d / 'genre_table.npz',
           '--named', '--tempo')
        z = np.load(lab / f'{store.name}.tables.npz')  # build_tables writes flat into --labels
        info = json.loads((lab / f'{store.name}.tables.json').read_text())
        assert info['genre'] == list(CLASSIFIER_GENRES)
        g = z['genre'].astype(np.float32)
        assert g.shape == (6, 18)
        assert g[0, 3] == pytest.approx(0.8, abs=1e-3) and g[0, 4] == pytest.approx(0.2, abs=1e-3)  # md5 order != store order
        assert g[1, 12] == pytest.approx(0.8, abs=1e-3)
        assert not g[2].any()            # listed, not known
        assert g[3, 7] == pytest.approx(0.8, abs=1e-3)
        assert not g[4:].any()           # not listed
        assert z['named'].shape == (6, NAMED)
        for i, p in enumerate((0, 24, 33, 128, 0, 40)):
            assert np.flatnonzero(z['named'][i]).tolist() == [p], (i, np.flatnonzero(z['named'][i]))
        assert z['key'].shape == (6, 24) and z['tempo'].shape[0] == 6


def write_caption_set(d, rows):
    p = d / 'results' / 'caption_census_x'
    p.mkdir(parents=True)
    (p / 'files.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return str(d / 'results' / 'caption_census*' / 'files.jsonl')


def test_labels_moved_by_md5():
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        store = v1ish_store(d)
        src = d / 'src_labels.jsonl'   # another store's label rows, in its own file order, with md5
        src.write_text(''.join(json.dumps(r) + '\n' for r in [
            dict(file=10, md5=MD5[4], gigamidi={'styles': 'jazz'}), dict(file=11, md5='e' * 32, gigamidi={}),
            dict(file=12, md5=MD5[1], midicaps={'caption': 'a pop song'})]))
        sets = write_caption_set(d, [dict(store='gm', file=7, md5=MD5[2]), dict(store='gm', file=8, md5=MD5[5]),
                                     dict(store='gm', file=9), dict(store='gal', file=7, md5=MD5[0])])
        free = d / 'gm.free.jsonl'
        free.write_text(''.join(json.dumps(r) + '\n' for r in [
            dict(file=7, by='gemma', en={'short': 'gm seven'}, uk={'short': 'гм сім'}),
            dict(file=8, by='gemma', en={'short': 'gm eight'}, uk={'short': 'гм вісім'}),
            dict(file=9, by='gemma', en={'short': 'no md5'}, uk={'short': '-'})]))
        gal = d / 'gal.free.jsonl'
        gal.write_text(json.dumps(dict(file=7, by='gemma', en={'short': 'galaxy seven'}, uk={'short': 'ґ'})) + '\n')
        args = ['tools/table_sweep/labels.py', '--store', store, '--labels-out', d / 'lab', '--captions-out', d / 'cap',
                '--source-labels', src, '--free', f'gm={free}', '--free', f'gal={gal}', '--caption-sets', sets]
        py(*args)
        lab = [json.loads(x) for x in (d / 'lab' / f'{store.name}.jsonl').read_text().splitlines()]
        assert [(r['file'], r['md5']) for r in lab] == [(1, MD5[1]), (4, MD5[4])]
        cap = {r['file']: r for r in map(json.loads, (d / 'cap' / f'{store.name}.free.jsonl').read_text().splitlines())}
        assert {i: r['en']['short'] for i, r in cap.items()} == {0: 'galaxy seven', 2: 'gm seven', 5: 'gm eight'}

        from musicar.text.captions import StoreCaptions  # the loader's reader finds them
        sc = StoreCaptions(store.name, labels_dir=str(d / 'lab'), captions_dir=str(d / 'cap'), free_share=1.0)
        assert set(sc.free) == {0, 2, 5} and set(sc.labels) == {1, 4}

        held = d / 'held.txt'
        held.write_text(MD5[3] + '\n')
        r = py(*args, '--exclude', held, check=False)
        assert r.returncode == 1 and 'held-out' in r.stderr
        prompts = d / 'prompts.json'
        prompts.write_text(json.dumps({'prompts': [{'id': 'n0', 'md5': MD5[5]}]}))
        assert py(*args, '--exclude', prompts, check=False).returncode == 1
        free.write_text(json.dumps(dict(file=7, by='haiku-4.5', en={}, uk={})) + '\n')
        r = py(*args, check=False)
        assert r.returncode == 1 and 'Haiku' in r.stderr


def test_fetch_from_local_parquet():
    pa = pytest.importorskip('pyarrow')
    import pyarrow.parquet as pq
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        (d / 'pq' / 'part').mkdir(parents=True)
        rows = [(f'{i:032x}', bytes([77, 84, 104, 100, i])) for i in range(40)]
        tab = pa.table({'md5': [m for m, _ in rows], 'music': [b for _, b in rows], 'is_drums': [False] * 40})
        pq.write_table(tab, d / 'pq' / 'part' / 'train.parquet', row_group_size=8)
        want = [rows[i][0] for i in (3, 17, 39)] + ['a' * 32]
        (d / 'want.txt').write_text('\n'.join(want) + '\n')
        args = ['tools/table_sweep/fetch_gigamidi.py', '--md5', d / 'want.txt', '--out', d / 'out', '--local', d / 'pq',
                '--parquets', 'part/train.parquet']
        r = py(*args)
        got = sorted(p.stem for p in (d / 'out').glob('*.mid'))
        assert got == sorted(want[:3]), r.stdout
        assert (d / 'out' / f'{rows[17][0]}.mid').read_bytes() == rows[17][1]
        assert (d / 'out' / 'missing.txt').read_text().split() == ['a' * 32]
        assert len((d / 'out' / '.done').read_text().split()) == 5
        r = py(*args)  # resumed: nothing read again
        assert '3 already in' in r.stdout and 'done: 3 of 4' in r.stdout, r.stdout
        assert sorted(p.stem for p in (d / 'out').glob('*.mid')) == sorted(want[:3])


def test_caption_head_with_classifier_genres():
    import torch
    from musicar.text.table_head import CaptionTableHead
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        texts = ['heavy metal song in E minor', 'a jazz ballad', 'video game music in C major', 'calm piece',
                 'salsa in A minor', 'хіп-хоп біт']
        rows = [dict(text=x, lang='en', kind='short', split='train' if i % 3 else 'eval', key=-1, genres=[])
                for i, x in enumerate(texts * 20)]
        (d / 'texts.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
        rng = np.random.default_rng(0)
        np.save(d / 'emb.npy', rng.normal(size=(len(rows), 16)).astype(np.float16))
        (d / 'emb.json').write_text(json.dumps({'encoder': 'clamp3'}))
        np.savez(d / 'key.npz', key=np.eye(24, dtype=np.float16).repeat(2, 0))
        r = py('tools/caption_head/train.py', '--dir', d, '--key-table', d / 'key.npz', '--epochs', 1, '--batch', 64,
               '--no-prompts', '--genres', 'classifier', '--out', d / 'head18.pt')
        assert 'game' in r.stdout and '100 of 120 texts name one' in r.stdout, r.stdout
        head = CaptionTableHead.load(d / 'head18.pt')
        assert head.genres == CLASSIFIER_GENRES
        b = head.blocks(torch.zeros(2, 16))
        assert b['genre'].shape == (2, 18) and b['key'].shape == (2, 24)
        assert (d / 'head18_eval.md').exists()


def test_hub_data_round_trip(monkeypatch):
    """upload compresses the store files over 1 MB, download decompresses them: the files come back byte for byte and pass
    the sha256 check; small files and the other folders travel as they are; progress files stay home."""
    import shutil
    import types
    sys.path.insert(0, str(ROOT / 'tools' / 'table_sweep'))
    import hub_data
    if not shutil.which('zstd'):
        pytest.skip('no zstd')
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        src, remote, dst = d / 'sweep', d / 'remote', d / 'dst' / 'sweep'
        rng = np.random.default_rng(0)
        (src / 'stores' / 's_train').mkdir(parents=True)
        (src / 'labels').mkdir()
        np.repeat(rng.integers(0, 30, 400_000), 3).astype(np.uint16).tofile(src / 'stores' / 's_train' / 'tokens.u16')
        np.zeros(1_500_000, np.uint16).tofile(src / 'stores' / 's_train' / 'meter.u16')
        (src / 'stores' / 's_train' / 'meta.json').write_text('{"n_files": 3}')
        (src / 'stores' / 's_train' / 'done.txt').write_text('x')
        (src / 'labels' / 's_train.tables.npz').write_bytes(rng.bytes(3_000_000))
        calls = []

        class FakeHub:
            def create_repo(self, *a, **k): pass
            def repo_info(self, *a, **k): return types.SimpleNamespace(private=True)
            def list_repo_tree(self, *a, **k):
                return [types.SimpleNamespace(path=str(p.relative_to(remote)), size=p.stat().st_size)
                        for p in remote.rglob('*') if p.is_file()]
            def upload_folder(self, folder_path, path_in_repo, **k):
                calls.append(path_in_repo)
                shutil.copytree(folder_path, remote / path_in_repo, dirs_exist_ok=True, symlinks=False)
            def upload_file(self, path_or_fileobj, path_in_repo, **k):
                (remote / path_in_repo).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(path_or_fileobj, remote / path_in_repo)

        monkeypatch.setattr(hub_data.hub, 'api', lambda: FakeHub())
        monkeypatch.setattr(hub_data.hub, 'hf_user', lambda hf: 'me')
        hub_data.main(['upload', '--dir', str(src), '--workers', '2'])
        sent = {str(p.relative_to(remote)) for p in remote.rglob('*') if p.is_file()}
        assert sent == {'stores/s_train/tokens.u16.zst', 'stores/s_train/meter.u16.zst', 'stores/s_train/meta.json',
                        'labels/s_train.tables.npz', 'manifest.json'}, sent
        assert (remote / 'stores/s_train/meter.u16.zst').stat().st_size < 10_000
        assert not (d / 'sweep_upload').exists()  # the staging folder is removed
        hub_data.main(['upload', '--dir', str(src), '--workers', '2'])  # a second run sends nothing again
        assert sorted(calls) == ['labels', 'stores/s_train'], calls

        hub_data_sd = types.ModuleType('huggingface_hub')
        hub_data_sd.snapshot_download = lambda repo, local_dir, **k: shutil.copytree(remote, local_dir, dirs_exist_ok=True)
        monkeypatch.setitem(sys.modules, 'huggingface_hub', hub_data_sd)
        with pytest.raises(SystemExit) as e:
            hub_data.main(['download', '--dir', str(dst), '--workers', '2'])
        assert e.value.code == 0
        for rel in ('stores/s_train/tokens.u16', 'stores/s_train/meter.u16', 'labels/s_train.tables.npz'):
            assert (dst / rel).read_bytes() == (src / rel).read_bytes(), rel
        assert not list(dst.rglob('*.zst')) and not (dst / 'stores/s_train/done.txt').exists()
        (dst / 'stores/s_train/tokens.u16').write_bytes(b'broken')
        with pytest.raises(SystemExit) as e:
            hub_data.main(['verify', '--dir', str(dst)])
        assert e.value.code == 1


if __name__ == '__main__':
    run(globals())
