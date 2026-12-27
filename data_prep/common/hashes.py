# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Note hashes of one file of a token store, used for deduplication everywhere in data_prep (dataset preparation, the
census, label tables).

Levels (first copy wins when deduplicating):
    exact    tokens + programs
    loose    sorted (onset, pitch), drums kept apart
    loose_t  loose after moving the lowest pitched (non-drum) note to 0: the same piece in another key
Piano stores (no programs.u8) are hashed with programs = 0.
"""

import hashlib

import numpy as np

DRUMS = 128  # programs.u8 value of drum notes
LEVELS = ['md5', 'exact', 'loose', 'loose_t']


def h64(b):
    return int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), 'little')


def note_hashes(tokens, programs):
    """(exact, loose) 64-bit hashes of one file's notes. tokens (n, 4) pitch/velocity/duration/delta_time."""
    tokens = np.ascontiguousarray(tokens, dtype=np.uint16)
    programs = np.ascontiguousarray(programs, dtype=np.uint8)
    exact = h64(tokens.tobytes() + programs.tobytes())
    onset = np.cumsum(tokens[:, 3], dtype=np.int64)
    pitch = tokens[:, 0].astype(np.int64) + DRUMS * (programs == DRUMS)
    order = np.lexsort((pitch, onset))
    loose = h64(np.stack([onset[order], pitch[order]]).tobytes())
    return exact, loose


def loose_t_hash(tokens, programs):
    """loose hash after transposing the pitched notes so the lowest is 0 (drums untouched, kept apart)."""
    tokens = np.ascontiguousarray(tokens, dtype=np.uint16)
    programs = np.ascontiguousarray(programs, dtype=np.uint8)
    onset = np.cumsum(tokens[:, 3], dtype=np.int64)
    pitch = tokens[:, 0].astype(np.int64)
    drums = programs == DRUMS
    if (~drums).any():
        pitch = np.where(drums, pitch, pitch - pitch[~drums].min())
    pitch = pitch + DRUMS * drums
    order = np.lexsort((pitch, onset))
    return h64(np.stack([onset[order], pitch[order]]).tobytes())


def all_hashes(tokens, programs):
    """(exact, loose, loose_t) of one file."""
    exact, loose = note_hashes(tokens, programs)
    return exact, loose, loose_t_hash(tokens, programs)
