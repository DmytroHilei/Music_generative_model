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
from musicar.text.table_head import (ARIA_GENRES, KEY_NAMES, CaptionTableHead, describe, key_templates, noisy,  # noqa: E402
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


class FakeEncoder:
    """encode(texts) -> fixed unit vectors per text (no transformers download in the unit tests)."""
    dim = 16

    def encode(self, texts, tokens=False, max_length=None):
        out = []
        for t in texts:
            g = torch.Generator().manual_seed(sum(map(ord, t)))
            v = torch.randn(self.dim, generator=g)
            out.append(v / v.norm())
        return torch.stack(out)


def test_generation_fills_tables_from_the_caption():
    """A checkpoint with tables + the head next to it: generate.py's engine turns --text into the table vector by
    itself (no option), passes it to generate(); without --text the tables stay unknown (None)."""
    import musicar.text.encoder as encoder_module
    from musicar.data.loader import BOS_PITCH
    from musicar.generation import piece
    from musicar.text.table_head import attach
    from helpers import tiny
    n_genre = len(ARIA_GENRES)
    with tempfile.TemporaryDirectory() as d:
        m = tiny(pitch_size=BOS_PITCH + 2, n_tab=n_genre + 24)
        args = {k: v for k, v in vars(m.config).items() if k != 'dropout'}
        torch.save(dict(model=m.state_dict(), model_args=args, iter_num=0), Path(d) / 'ckpt.pt')
        head = CaptionTableHead(dim=16, hidden=8).eval()
        with torch.no_grad():
            head.key_present.bias.fill_(10.0)
            head.genre_present.bias.fill_(-10.0)
        attach(head, d, ['genre', 'key'], [n_genre, 24])
        seen, original, original_enc = [], piece.generate, encoder_module.get_encoder
        piece.generate = lambda *a, **kw: seen.append(kw.get('tab')) or original(*a, **kw)
        encoder_module.get_encoder = lambda *a, **kw: FakeEncoder()
        try:
            gen = piece.Generator(str(Path(d) / 'ckpt.pt'), device='cpu')
            assert gen.table_head is not None
            gen.run(piece.settings(text='a jazz piece in D major', max_new_tokens=8, num_samples=2, seed=1))
            gen.run(piece.settings(max_new_tokens=8, num_samples=2, seed=1))
        finally:
            piece.generate, encoder_module.get_encoder = original, original_enc
        tab, none = seen
        assert tab.shape == (1, n_genre + 24) and none is None
        assert not tab[0, :n_genre].any() and torch.isclose(tab[0, n_genre:].sum(), torch.tensor(1.0))


def test_named_table_and_typos():
    """fix_instrument_typos: misspelt instrument words EN / UK, ordinary words left alone; named_table: weight 1 per named instrument,
    typos only at generation; table_from_captions fills the block."""
    from musicar.generation.caption_match import fix_instrument_typos, parse_caption
    from musicar.text.table_head import NAMED, named_table, table_from_captions
    names = lambda t: {n for n, _ in parse_caption(fix_instrument_typos(t))['instruments']}  # noqa: E731
    assert names('a calm song with flutte, orgn and celo') == {'flute', 'organ', 'cello'}
    assert names('повільна пісня з флетою, органом та вілончеллю') == {'flute', 'organ', 'cello'}
    for t in ('a piece for lute with strong harmonic sections', 'an orchestral song with sharp hits', 'гармонія та музичний настрій'):
        assert not names(t) and fix_instrument_typos(t) == t.lower(), t
    x = named_table(['flute, guitar and drums', '', 'a sad song', 'jazz without piano', 'flutte'])
    assert x.shape == (5, NAMED) and np.allclose(x.sum(1), [3, 0, 0, 0, 1]) and x[0, 73] == 1 and x[0, 128] == 1 and x[0, 24] == 1 / 8
    assert not named_table(['flutte'], typos=False).any()

    class Encoder:
        def encode(self, texts):
            return torch.zeros(len(texts), 16)
    head, tables, widths = CaptionTableHead(dim=16, hidden=8), ['genre', 'key', 'named'], [len(ARIA_GENRES), 24, NAMED]
    got = table_from_captions(head, Encoder(), ['flutte solo', 'a sad song'], tables, widths)
    assert got[0, -NAMED + 73] == 1 and not got[1, -NAMED:].any() and '1 instruments named' in describe(got[0], tables, widths, ARIA_GENRES)


def test_tempo_table():
    """tempo_table: weights on the two nearest log-spaced centres, back to the tempo; captions fill it from their own words, the
    other blocks stay the head's."""
    from musicar.text.table_head import TEMPO_BINS, table_from_captions, table_tempo, tempo_table
    bpm = np.array([40, 61.5, 96, 120, 200, 240, 0, np.nan, 300])
    rows = tempo_table(bpm)
    assert rows.shape == (9, TEMPO_BINS) and np.allclose(rows.sum(1), [1] * 6 + [0, 0, 1]) and ((rows > 0).sum(1) <= 2).all()
    assert np.allclose([table_tempo(r) for r in rows[:6]], bpm[:6], rtol=5e-3) and table_tempo(rows[6]) is None
    assert abs(table_tempo(rows[8]) - 240) < 1

    class Encoder:
        def encode(self, texts):
            return torch.zeros(len(texts), 16)
    head, names, widths = CaptionTableHead(dim=16, hidden=8), ['genre', 'key', 'tempo'], [len(ARIA_GENRES), 24, TEMPO_BINS]
    caps = ['A jazz piece at 96 bpm.', 'Allegro for strings', 'a sad song', 'повільна балада']
    got = table_from_captions(head, Encoder(), caps, names, widths)
    tempo = [table_tempo(r) for r in got[:, -TEMPO_BINS:]]
    assert abs(tempo[0] - 96) < 1 and abs(tempo[1] - 120) < 1 and tempo[2] is None and 60 < tempo[3] < 80, tempo
    assert torch.equal(got[:, :-TEMPO_BINS], table_from_captions(head, Encoder(), caps, names[:2], widths[:2]))
    assert 'tempo 96 bpm' in describe(got[0], names, widths, ARIA_GENRES)


if __name__ == '__main__':
    run(globals())
