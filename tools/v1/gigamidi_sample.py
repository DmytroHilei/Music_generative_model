# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Random multi-instrument GigaMIDI files for the B pair stores, read from the Hub's parquet files in place (random row
groups, HTTP range reads: no full download), written as <out>/<md5>.mid until --mb megabytes of MIDI (the parquets
have no note count; tools/v1/pair_stores.py stops at its own --notes).
Needs pyarrow + huggingface_hub (not in .venv), e.g.
    uv run --no-project --with pyarrow --with huggingface_hub python tools/v1/gigamidi_sample.py --out <dir>
then tools/v1/pair_stores.py --dir <dir>.
"""
import argparse
import random
from pathlib import Path

FILES = {'all-instruments-with-drums/train.parquet': 2, 'no-drums/train.parquet': 1}  # weights ~ their sizes
REPO = 'datasets/Metacreation/GigaMIDI'


def main():
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--mb', type=float, default=3000, help='stop at this much MIDI (MB)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fs, rng = HfFileSystem(), random.Random(a.seed)
    files = {name: pq.ParquetFile(fs.open(f'{REPO}/{name}', 'rb', block_size=8 << 20)) for name in FILES}
    groups = [(name, g) for name, f in files.items() for g in range(f.num_row_groups)
              for _ in range(FILES[name])]
    for name, f in files.items():
        print(f'{name}: {f.metadata.num_rows:,} rows in {f.num_row_groups} row groups', flush=True)
    rng.shuffle(groups)
    seen, size, n = set(), 0, 0
    for name, g in groups:
        if (name, g) in seen:
            continue
        seen.add((name, g))
        t = files[name].read_row_group(g, columns=['music', 'md5']).to_pydict()
        for data, md5 in zip(t['music'], t['md5']):
            p = out / f'{md5}.mid'
            if not p.exists():
                p.write_bytes(data)
                size += len(data)
                n += 1
        print(f'{name} group {g}: {n:,} files, {size / 1e6:.0f} MB', flush=True)
        if size >= a.mb * 1e6:
            break


if __name__ == '__main__':
    main()
