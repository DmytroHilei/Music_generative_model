# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Reading exported token stores straight out of a .tar.zst (the census export: <source>/<source>_<part>/<file>), without
unpacking it to disk.
"""

import io
import json
import subprocess
import tarfile

import numpy as np

CHUNK = 1 << 26  # pipe buffer of the zstd process


def tar_stream(tar):
    """(zstd process, streaming tarfile) of a .tar.zst; stop(proc) when done early."""
    proc = subprocess.Popen(['zstd', '-dc', str(tar)], stdout=subprocess.PIPE, bufsize=CHUNK)
    return proc, tarfile.open(fileobj=proc.stdout, mode='r|')


def stop(proc):
    proc.kill()
    proc.wait()
    proc.stdout.close()


def member(name, source):
    """'gigamidi/gigamidi_train/tokens.u16', 'gigamidi' -> ('train', 'tokens.u16'); other names -> (None, None)."""
    parts = name.split('/')
    return (parts[-2].removeprefix(f'{source}_'), parts[-1]) if len(parts) >= 3 else (None, None)


def read_small(tar, source, parts):
    """First pass over the archive: offsets.npy, files.csv and meta.json of each part (they follow the part's tokens
    and programs). -> {part: dict(offsets, files (csv bytes), meta)}, offsets checked against meta."""
    proc, tf = tar_stream(tar)
    small = {p: {} for p in parts}
    for m in tf:
        part, fname = member(m.name, source)
        if part in small and fname in ('offsets.npy', 'files.csv', 'meta.json'):
            small[part][fname] = tf.extractfile(m).read()
        if all(len(v) == 3 for v in small.values()):
            break
    stop(proc)
    out = {}
    for p, v in small.items():
        off = np.load(io.BytesIO(v['offsets.npy'])).astype(np.int64)
        meta = json.loads(v['meta.json'])
        assert meta['n_notes'] == int(off[-1]), f'{tar} {p}: offsets and meta.json disagree'
        out[p] = dict(offsets=off, files=v['files.csv'], meta=meta)
    return out
