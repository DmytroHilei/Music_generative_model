"""Caption -> table head (musicar/text/table_head.py): the key / genre parsers on EN / UK spellings, the key templates,
the table layout (unknown blocks zero), save / load. Run: python tests/text/test_table_head.py (or pytest tests/)."""

import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from helpers import run  # noqa: E402
from musicar.text.table_head import (ARIA_GENRES, KEY_NAMES, CaptionTableHead, key_templates, noisy,  # noqa: E402
                                     parse_genres, parse_keys)


def names(text):
    return [KEY_NAMES[k] for k in parse_keys(text)]


def test_keys_en():
    assert names('A slow piece in G minor, 40 BPM') == ['G minor']
    assert names('Bb major waltz') == names('in B flat major') == names('E♭ major'.replace('E', 'B')) == ['A# major']
    assert names('Eb major') == names('E-flat major') == ['D# major']
    assert names('F# minor, then C-sharp minor') == ['F# minor', 'C# minor']
    assert names('The song is in the key of A minor.') == ['A minor']
    assert names('A minor key gives it a sad tone.') == []          # article, not a key
    assert names('a gentle piece with strings') == []
    assert names('Cb major') == ['B major'] and names('E# minor') == ['F minor']


def test_keys_uk():
    assert names('Повільний твір у соль мінорі') == ['G minor']
    assert names('сі-бемоль мажор') == ['A# major']
    assert names('фа дієз мінор') == names('фа-дієз мінор') == ['F# minor']
    assert names('до мажор') == ['C major']
    assert names('музика до вечора') == []


def test_genres():
    assert parse_genres('a jazz trio') == ['jazz']
    assert parse_genres('Rhythm and blues groove') == []
    assert parse_genres('a baroque piece') == ['classical']
    assert parse_genres('поп-рок балада') == ['pop', 'rock']
    assert parse_genres('popular tune') == []                       # 'pop' as a word only
    assert parse_genres('electronic dance track') == []             # not one of the classes


def test_noisy_seeded():
    t = 'A gentle classical piece in D major'
    assert noisy(t, 0.1, random.Random(3)) == noisy(t, 0.1, random.Random(3))
    assert noisy(t, 0.0) == t


def test_key_templates_rotate():
    rng = np.random.default_rng(0)
    table = rng.dirichlet(np.ones(24) * 0.3, size=2000).astype(np.float32)
    tpl = key_templates(table)
    assert tpl.shape == (24, 24) and np.allclose(tpl.sum(1), tpl[0].sum())
    for k in range(24):
        assert tpl[k].argmax() == k
    assert np.allclose(tpl[2], np.concatenate([np.roll(tpl[0][:12], 2), np.roll(tpl[0][12:], 2)]))
    assert np.allclose(tpl[14], np.concatenate([np.roll(tpl[12][:12], 2), np.roll(tpl[12][12:], 2)]))


def test_table_layout_and_unknown():
    torch.manual_seed(0)
    head = CaptionTableHead(dim=16, hidden=8).eval()
    vec = torch.randn(3, 16)
    with torch.no_grad():
        head.key_present.bias.fill_(10.0)       # key: always present
        head.genre_present.bias.fill_(-10.0)    # genre: never
    t = head.table(vec, ['genre', 'key', 'quality'], [len(ARIA_GENRES), 24, 3])
    assert t.shape == (3, len(ARIA_GENRES) + 27)
    assert not t[:, :len(ARIA_GENRES)].any() and not t[:, -3:].any()
    assert torch.allclose(t[:, len(ARIA_GENRES):-3].sum(1), torch.ones(3), atol=1e-5)
    try:
        head.table(vec, ['key'], [12])
    except AssertionError:
        pass
    else:
        raise AssertionError('a block width the head does not give must be refused')


def test_save_load():
    head = CaptionTableHead(dim=16, hidden=8, templates=np.eye(24) * 2).eval()
    vec = torch.randn(2, 16)
    with tempfile.TemporaryDirectory() as d:
        head.save(f'{d}/h.pt', note='x')
        back = CaptionTableHead.load(f'{d}/h.pt')
    assert back.genres == head.genres and back.encoder_name == head.encoder_name
    a, b = head.blocks(vec), back.blocks(vec)
    assert all(torch.equal(a[k], b[k]) for k in a)


if __name__ == '__main__':
    run(globals())
