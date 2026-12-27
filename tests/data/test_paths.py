# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""musicar/data/paths.py: label / caption tables in the sorted layout, the flat one, or neither."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from musicar.data.paths import caption_file, label_file, split_of  # noqa: E402


def test_split_of():
    assert split_of('gigamidi_replay_train') == 'train'
    assert split_of('data/cache/aria_validation') == 'validation'
    assert split_of('gigamidi_test') == 'test'
    assert split_of('aria_poprock') is None


def test_label_file_sorted_flat_missing():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # missing: the sorted path (what a writer would create)
        assert label_file('s_train', '.features.npz', d) == d / 'computed' / 's_train.features.npz'
        # flat only (Hub data repo, instances): found
        (d / 's_train.jsonl').write_text('{}\n')
        assert label_file('s_train', '.jsonl', d) == d / 's_train.jsonl'
        # sorted wins over flat
        (d / 'source').mkdir()
        (d / 'source' / 's_train.jsonl').write_text('{}\n')
        assert label_file('s_train', '.jsonl', d) == d / 'source' / 's_train.jsonl'
        # write: always sorted, parent made
        p = label_file('s_train', '.pseudo.npz', d, write=True)
        assert p == d / 'pseudo' / 's_train.pseudo.npz' and p.parent.is_dir()


def test_caption_file_by_split():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        assert caption_file('g_train', 'uk.fixed', d) == d / 'train' / 'g_train.uk.fixed.jsonl'
        (d / 'g_validation.free.jsonl').write_text('')
        assert caption_file('g_validation', 'free', d) == d / 'g_validation.free.jsonl'
        # a store without a split suffix stays flat
        assert caption_file('extra', 'uk', d, write=True) == d / 'extra.uk.jsonl'


def test_store_captions_reads_both_layouts():
    import json

    import numpy as np

    from musicar.text.captions import StoreCaptions
    with tempfile.TemporaryDirectory() as d:
        labels, caps = Path(d) / 'labels', Path(d) / 'captions'
        (labels / 'source').mkdir(parents=True)
        (labels / 'source' / 'x_train.jsonl').write_text(json.dumps({'file': 0, 'midicaps': {'caption': 'a calm song'}}) + '\n')
        (caps / 'train').mkdir(parents=True)
        (caps / 'train' / 'x_train.uk.fixed.jsonl').write_text(json.dumps({'file': 0, 'uk': 'спокійна пісня'}) + '\n')
        np.savez(labels / 'x_train.features.npz', seconds=np.array([30.0]),  # flat next to sorted
                 programs=np.packbits(np.zeros((1, 136), bool), axis=1, bitorder='little'))
        c = StoreCaptions('x_train', labels_dir=labels, captions_dir=caps)
        assert 0 in c.labels and c.uk_full[0] == 'спокійна пісня'
        assert c.features is not None and float(c.features['seconds'][0]) == 30.0


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
