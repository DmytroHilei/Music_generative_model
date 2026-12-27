# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
from musicar.generation.negative import opposite_caption


def test_text_eval_pairs():
    """The flip gives the hand-written opposite of text_eval's pairs where they say the same thing."""
    for a, b in [('a fast, busy piece', 'a slow, sparse piece'), ('a piece in a minor key', 'a piece in a major key'),
                 ('швидка енергійна музика', 'повільна спокійна музика'), ('твір у мінорі', 'твір у мажорі'),
                 ("гучна потужна музика", "тиха м'яка музика"),
                 ('твір у високому регістрі', 'твір у низькому регістрі')]:
        assert opposite_caption(a) == b and opposite_caption(b) == a, (a, b)


def test_flips_and_case():
    assert opposite_caption('A sad slow piano ballad') == 'A happy fast piano ballad'
    assert opposite_caption('a fast-paced piece in E major, Allegro') == 'a slow-paced piece in E minor, Adagio'
    assert opposite_caption('LOUD drums') == 'QUIET drums'
    assert opposite_caption('a piece without drums') == 'a piece with drums'
    assert opposite_caption('музика без ударних') == 'музика з ударними'
    assert opposite_caption('Тиха музика') == 'Гучна музика'
    assert opposite_caption('тиха мʼяка музика') == 'гучна потужна музика'  # the other apostrophe


def test_nothing_to_flip():
    for text in ('', None, 'solo piano', 'a drum beat', 'фортепіано соло', 'a rock song with electric guitar'):
        assert opposite_caption(text) is None, text
    assert opposite_caption('a lowly fastidious tune') is None  # whole words only
