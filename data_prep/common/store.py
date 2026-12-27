# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Token stores of token format v0 (the layout musicar/data/loader.py reads): tokens.u16 (n_notes, 4), programs.u8
(n_notes,; multi-instrument stores only), offsets.npy (n_files + 1), meta.json, optionally a per-file table
(files.csv / files.jsonl). meta.json is written last, so a store without it is incomplete.

    Store(path)                           read-only view (memmap), store.file(i) -> (tokens, programs)
    StoreWriter(path, programs, resume)   streaming writer: add() per file, checkpoint(), close()
    write_store(path, tokens, programs, counts, meta)   one-shot writer from whole arrays, atomic
(Token format v1 stores have their own writer: data_prep/retrain_dataset/v1_stream.py.)
"""

import json
import shutil
from pathlib import Path

import numpy as np


class Store:
    """Read-only view of a token store dir (tokens.u16, offsets.npy, optional programs.u8, meta.json)."""

    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / 'meta.json').read_text())
        self.offsets = np.load(self.path / 'offsets.npy')
        n = int(self.offsets[-1])
        assert n == self.meta['n_notes'] and len(self.offsets) - 1 == self.meta['n_files'], f'{path}: meta mismatch'
        self.tokens = np.memmap(self.path / 'tokens.u16', dtype=np.uint16, mode='r', shape=(n, 4))
        p = self.path / 'programs.u8'
        self.programs = np.memmap(p, dtype=np.uint8, mode='r', shape=(n,)) if p.exists() else None

    def __len__(self):
        return len(self.offsets) - 1

    def file(self, i):
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        prog = self.programs[a:b] if self.programs is not None else np.zeros(b - a, np.uint8)
        return self.tokens[a:b], prog


class StoreWriter:
    """Appends files to a store. programs=False writes a piano store (no programs.u8). resume=True continues from
    the last checkpoint (offsets.npy): anything written after it is truncated away, so a crash loses one checkpoint
    interval at most. meta.json appears only at close()."""

    def __init__(self, path, programs=True, resume=False):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / 'meta.json').unlink(missing_ok=True)  # incomplete until close()
        self.offsets = np.load(self.path / 'offsets.npy').tolist() if resume else [0]
        n = self.offsets[-1]
        self.tokens = open(self.path / 'tokens.u16', 'a+b')
        self.tokens.truncate(n * 4 * 2)
        self.programs = None
        if programs:
            self.programs = open(self.path / 'programs.u8', 'a+b')
            self.programs.truncate(n)

    def add(self, tokens, programs=None):
        self.tokens.write(np.ascontiguousarray(tokens, np.uint16).tobytes())
        if self.programs is not None:
            self.programs.write(np.ascontiguousarray(programs, np.uint8).tobytes())
        self.offsets.append(self.offsets[-1] + len(tokens))

    def checkpoint(self):
        self.tokens.flush()
        if self.programs is not None:
            self.programs.flush()
        np.save(self.path / 'offsets.npy', np.array(self.offsets, dtype=np.int64))

    def close(self, n_failed=0, **extra):
        self.checkpoint()
        self.tokens.close()
        if self.programs is not None:
            self.programs.close()
        meta = dict(n_files=len(self.offsets) - 1, n_notes=self.offsets[-1], n_empty_or_failed=n_failed, **extra)
        if self.programs is not None:
            meta['programs'] = True
        (self.path / 'meta.json').write_text(json.dumps(meta))
        return meta


def write_store(path, tokens, programs, counts, meta=None, files_csv=None, files_jsonl=None):
    """A whole store at once: tokens (n_notes, 4), programs (n_notes,) or None, counts = notes per file. Written to
    <path>.tmp and renamed, so the directory is always complete. files_csv: (header, rows) lines; files_jsonl: dicts.
    Returns meta.json's dict (n_files, n_notes, programs + meta)."""
    path = Path(path)
    counts = np.asarray(counts, dtype=np.int64)
    assert len(tokens) == int(counts.sum()) and (programs is None or len(programs) == len(tokens))
    tmp = path.with_name(path.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    np.ascontiguousarray(tokens, np.uint16).tofile(tmp / 'tokens.u16')
    if programs is not None:
        np.ascontiguousarray(programs, np.uint8).tofile(tmp / 'programs.u8')
    np.save(tmp / 'offsets.npy', np.concatenate([[0], np.cumsum(counts)]).astype(np.int64))
    if files_csv is not None:
        header, rows = files_csv
        (tmp / 'files.csv').write_text('\n'.join([header] + list(rows)) + '\n')
    if files_jsonl is not None:
        (tmp / 'files.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in files_jsonl))
    out = dict(n_files=len(counts), n_notes=int(counts.sum()), **({'programs': True} if programs is not None else {}),
               **(meta or {}))
    (tmp / 'meta.json').write_text(json.dumps(out, indent=1))
    shutil.rmtree(path, ignore_errors=True)
    tmp.rename(path)
    return out
