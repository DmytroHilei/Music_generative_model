# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Where the per-store label and caption tables live (data/README.md).

Sorted layout (the laptop since 2026-12-21):
    data/labels/source/<store>.jsonl                  labels that came with a dataset (MidiCaps, XMIDI, GigaMIDI meta, Aria)
    data/labels/computed/<store>.features.npz         computed from the notes; also .emb.npz, .retrieval.npz
    data/labels/pseudo/<store>.pseudo.{npz,json}      predicted by a model
    data/captions/<split>/<store>.<kind>.jsonl        caption text: uk / uk.fixed / free; split = train / validation / test

Flat layout (the Hub data repo and rented instances): every table directly in labels_dir / captions_dir. Readers
take whichever exists (sorted first), writers use the sorted one, so both layouts keep working.
"""

import re
from pathlib import Path

LABELS = Path('data/labels')
CAPTIONS = Path('data/captions')

# suffix -> folder under labels/
LABEL_KINDS = {
    '.jsonl': 'source',
    '.features.npz': 'computed',
    '.emb.npz': 'computed',
    '.retrieval.npz': 'computed',
    '.pseudo.npz': 'pseudo',
    '.pseudo.json': 'pseudo',
    '.tables.npz': 'computed',  # per-file attribute tables (train.py --tables)
    '.tables.json': 'computed',
}
SPLITS = ('train', 'validation', 'test')
_SPLIT = re.compile(r'_(train|validation|test)$')


def split_of(store):
    """'gigamidi_replay_train' -> 'train'; a store name without a split suffix -> None."""
    m = _SPLIT.search(Path(str(store)).name)
    return m.group(1) if m else None


def _pick(sorted_path, flat_path, write):
    if write:
        sorted_path.parent.mkdir(parents=True, exist_ok=True)
        return sorted_path
    if sorted_path.exists() or not flat_path.exists():
        return sorted_path
    return flat_path


def label_file(store, suffix, labels_dir=LABELS, write=False):
    """The label table <store><suffix> (suffix one of LABEL_KINDS) in labels_dir: the sorted path if it exists or
    when writing, else the flat one if that exists, else the sorted one (for error messages)."""
    d, name = Path(labels_dir), Path(str(store)).name
    return _pick(d / LABEL_KINDS[suffix] / f'{name}{suffix}', d / f'{name}{suffix}', write)


def caption_file(store, kind, captions_dir=CAPTIONS, write=False):
    """The caption table <store>.<kind>.jsonl (kind: 'uk', 'uk.fixed', 'free') in captions_dir/<split>/, or flat."""
    d, name = Path(captions_dir), Path(str(store)).name
    split = split_of(name)
    flat = d / f'{name}.{kind}.jsonl'
    return _pick(d / split / flat.name if split else flat, flat, write)
