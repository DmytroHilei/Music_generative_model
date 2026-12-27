# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""The GigaMIDI files of an md5 list, read from the Hub's parquet files in place (HTTP range reads per row group: the md5
column first, the MIDI column only for row groups with a match), written as <out>/<md5>.mid. For the table sweep's v1 stores
(cloud/campaigns/table_sweep): the captioned training files of the final list, and held-out validation files.
Resumable: files already in --out are skipped, finished row groups are listed in <out>/.done.

    uv run --no-project --with pyarrow --with huggingface_hub python tools/table_sweep/fetch_gigamidi.py \
        --md5 <list.txt> --out <dir> [--parquets all-instruments-with-drums/train.parquet,no-drums/train.parquet]
"""
import argparse
import time
from pathlib import Path

REPO = 'datasets/Metacreation/GigaMIDI'
PARQUETS = ('all-instruments-with-drums/train.parquet', 'no-drums/train.parquet', 'drums-only/train.parquet')


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument('--md5', required=True, help='text file, one md5 per line')
    ap.add_argument('--out', required=True)
    ap.add_argument('--parquets', default=','.join(PARQUETS))
    ap.add_argument('--limit-groups', type=int, default=0, help='stop after this many row groups per parquet (tests)')
    ap.add_argument('--local', default=None, help='a folder with the parquet files already downloaded (same relative paths)')
    a = ap.parse_args()
    if not a.local:
        from huggingface_hub import HfFileSystem
    want = set(Path(a.md5).read_text().split())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    have = {p.stem for p in out.glob('*.mid')}
    done_path = out / '.done'
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    print(f'{len(want):,} md5 wanted, {len(have & want):,} already in {out}', flush=True)
    fs, t0, n_new = None if a.local else HfFileSystem(), time.time(), 0
    for name in a.parquets.split(','):
        f = pq.ParquetFile(Path(a.local) / name) if a.local else \
            pq.ParquetFile(fs.open(f'{REPO}/{name}', 'rb', block_size=4 << 20))
        groups = range(f.num_row_groups if not a.limit_groups else min(a.limit_groups, f.num_row_groups))
        for g in groups:
            key = f'{name}:{g}'
            if key in done:
                continue
            md5 = f.read_row_group(g, columns=['md5']).column('md5').to_pylist()
            hit = [i for i, m in enumerate(md5) if m in want and m not in have]
            if hit:
                music = f.read_row_group(g, columns=['music']).column('music')
                for i in hit:
                    data = music[i].as_py()
                    tmp = out / f'{md5[i]}.mid.part'
                    tmp.write_bytes(data)
                    tmp.rename(out / f'{md5[i]}.mid')
                    have.add(md5[i])
                    n_new += 1
            with done_path.open('a') as d:
                d.write(key + '\n')
            if g % 50 == 0:
                print(f'{name} group {g}/{f.num_row_groups}: {len(have & want):,} of {len(want):,} files '
                      f'({n_new:,} new, {(time.time() - t0) / 60:.1f} min)', flush=True)
    print(f'done: {len(have & want):,} of {len(want):,} files in {out} ({(time.time() - t0) / 60:.1f} min)', flush=True)
    missing = sorted(want - have)
    (out / 'missing.txt').write_text(''.join(m + '\n' for m in missing))
    print(f'{len(missing):,} not found: {out}/missing.txt', flush=True)


if __name__ == '__main__':
    main()
