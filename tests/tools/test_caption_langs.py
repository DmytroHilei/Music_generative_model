# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""caption.py --langs en: the request asks for English only and a row without Ukrainian is complete."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools' / 'caption_pilot')]
import caption as C  # noqa: E402

SCHEMA = json.loads((ROOT / 'tools/caption_pilot/schema.json').read_text())
FACTS = dict(key='D minor', key_uk='ре мінор', instruments=[dict(name='piano', uk='фортепіано', share='100%')])
BATCH = [dict(id='7', facts=FACTS)]
EN = dict(short='Sad piano piece', medium='A sad piano piece in D minor.', long='A sad piano piece. It ends softly.')


def test_schema_without_ukrainian():
    item = C.qwen_schema(SCHEMA, BATCH, langs=['en'])['properties']['captions']['items']
    assert item['required'] == ['id', 'en'] and set(item['properties']) == {'id', 'en'}
    both = C.qwen_schema(SCHEMA, BATCH)['properties']['captions']['items']
    assert both['required'] == ['id', 'en', 'uk'] and SCHEMA['properties']['captions']['items']['required'] == ['id', 'en', 'uk']


def test_valid_looks_at_the_asked_languages():
    assert C.valid(dict(en=EN), ['en']) and not C.valid(dict(en=EN)) and not C.valid(dict(uk=EN), ['en'])


def test_facts_without_ukrainian_names():
    assert C.english_facts(FACTS) == dict(key='D minor', instruments=[dict(name='piano', share='100%')])
    assert FACTS['key_uk'] and FACTS['instruments'][0]['uk']


def test_plain_answer_is_three_labelled_lines():
    out = C.parse_lines('short: Calm piano\nmedium: A calm piano piece.\n**long:** It opens softly. It ends: quietly.', '7')
    assert out == {'captions': [dict(id='7', en=dict(short='Calm piano', medium='A calm piano piece.',
                                                     long='It opens softly. It ends: quietly.'))]}
    with pytest.raises(ValueError):
        C.parse_lines('short: Calm piano\nmedium: cut off', '7')
