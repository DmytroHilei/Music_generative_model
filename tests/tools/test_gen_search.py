# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""gen_search's pick, grid and cost logic (CPU, no model): python tests/tools/test_gen_search.py  (or pytest tests/)."""

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'eval/compare'))
sys.path.insert(0, str(ROOT / 'tools/sweeps'))

import gen_search as gs  # noqa: E402
import text_eval as te  # noqa: E402


def _b(name, J, gated=False):
    return dict(setting=name, spec='', rows=16, F=J, F_late=None, D=0.0, runaway=0.0, copies=0.0, Q=0.0, J=J,
                gated=gated)


def test_pick_needs_more_than_the_noise():
    board = [_b('cfg2', 0.60), _b('base', 0.50), _b('base_s2', 0.45), _b('best8', 0.90, gated=True)]
    name, noise, _ = gs.pick(board)
    assert (name, round(noise, 6)) == ('cfg2', 0.05)
    board[0]['J'] = 0.54  # within the noise floor
    assert gs.pick(board)[0] == 'base'
    assert gs.pick([_b('base', 0.5), _b('x', 0.9, gated=True)])[0] == 'base'
    assert gs.pick([_b('x', 0.9), _b('base', None)])[0] == 'x'


def test_stage_a_specs_parse():
    for name, spec in gs.STAGE_A:
        spec = spec.format(store='some_store')
        s = te.parse_setting(f'{name}:{spec}' if spec else name, temperature=0.9, top_p=0.9, seed=1234)
        assert s.name == name
    names = [n for n, _ in gs.STAGE_A]
    assert len(set(names)) == len(names)


def test_sample_settings():
    rng = random.Random(1)
    pool = gs.sample_settings('cfg=3,cfg_notes=64,dry=3,dry_key=pitch_class', 20, rng)
    assert len(pool) == 20 and len({s for _, s in pool}) == 20
    for name, spec in pool:
        s = te.parse_setting(f'{name}:{spec}' if spec else name, temperature=0.9, top_p=0.9, seed=1234)
        if s.cfg == 1.0:
            assert s.cfg_notes == 0 and s.neg == 'none', spec
        if s.dry:
            assert s.dry_key == 'pitch_class'
        if s.min_p:
            assert s.top_p != s.top_p, 'min_p replaces top_p'  # nan
    assert sum('cfg_notes=64' in s for _, s in pool) >= 5, 'the pool centres on the pick'
    base_pool = gs.sample_settings('', 5, random.Random(2), best_of_ok=True, retrieve='st')
    assert all('best_of' not in s and 'retrieve' not in s for _, s in base_pool)


def test_cost_and_toml():
    units = gs.cost_units([('base', ''), ('cfg2', 'cfg=2'), ('b4', 'best_of=4')], 16, 512)
    assert units == 16 + 32 + 64
    assert gs.cost_units([('w', 'cfg=1,cfg_notes=250,cfg_end=3,cfg_linear=1')], 8, 1024) == 32
    toml = gs.toml_snippet('checkpoints/f1_cap', 'cfg=3,cfg_notes=64,dry=3,dry_key=pitch_class,top_p=none,min_p=0.035')
    text = '\n'.join(toml)
    assert 'cfg-scale = 3' in text and 'cfg-notes = 64' in text and 'dry-key = "pitch_class"' in text
    assert 'min-p = 0.035' in text and 'top-p' not in text


def test_stage_a_v2():
    for name, spec in gs.STAGE_A_V2:
        s = te.parse_setting(f'{name}:{spec}' if spec else name, temperature=0.9, top_p=0.9, seed=1234)
        assert s.name == name
    names = [n for n, _ in gs.STAGE_A_V2]
    assert len(set(names)) == len(names) and names[:2] == ['preset', 'preset_s2']
    assert 4.0 in gs.GRID_V2['cfg'] and 4.0 not in gs.GRID['cfg']
    board = [_b('cfg3', 0.60), _b('preset', 0.50), _b('preset_s2', 0.45), _b('base', 0.70, gated=True)]
    assert gs.pick(board, 'preset', ('preset', 'preset_s2'))[0] == 'cfg3'
    board[0]['J'] = 0.52
    assert gs.pick(board, 'preset', ('preset', 'preset_s2'))[0] == 'preset'


def test_v2_finalists_and_genset():
    import contextlib
    import io
    import json
    import tempfile
    import gen_search_v2 as v2
    with tempfile.TemporaryDirectory() as d:
        _v2_finalists_and_genset(v2, json, Path(d))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert v2.genset('cfg=2.5,temperature=1.1,dry=3,dry_key=pitch_class,top_p=none') == 0
        lines = dict(line.split('=', 1) for line in buf.getvalue().split())
        assert lines['cfg_scale'] == '2.5' and lines['top_p'] == 'null' and lines['dry_key'] == '"pitch_class"'
        assert lines['instrument_temperature'] == 'null' and lines['cfg_linear'] == 'false'
        assert v2.genset('cfg=2.5,neg=pair') == 2


def _v2_finalists_and_genset(v2, json, tmp_path):  # the finalists half (a temporary folder)

    def b(name, J, spec, gated=False):
        return dict(_b(name, J, gated), spec=spec)
    state = dict(stage_a=[b('preset', 0.5, 'P'), b('preset_s2', 0.9, 'P,seed=4321'), b('cfg4', 0.6, 'C4'),
                          b('neg_pair', 0.4, 'P,neg=pair')],
                 stage_b_r0=[b('b00', 0.1, 'X')],
                 stage_b_r1=[b('preset', 0.5, 'P'), b('b01', 0.7, 'B1'), b('b02', 0.8, 'B2', gated=True),
                             b('b03', 0.65, 'B3')])
    (tmp_path / 'search.json').write_text(json.dumps(state))
    clamp = dict(caption=dict(en=dict(first=dict(contrast=dict(rows=dict(cfg4=dict(mean=0.01), neg_pair=dict(mean=0.05),
                                                                         b03=dict(mean=0.09)))))))
    (tmp_path / 'stageA' / v2.CK).mkdir(parents=True)
    (tmp_path / 'stageA' / v2.CK / 'clamp3.json').write_text(json.dumps(clamp))

    class A:
        out, n_top = str(tmp_path), 2
    assert v2.finalists(A) == 0
    fin = json.loads((tmp_path / 'finalists.json').read_text())
    # preset, the top 2 of the last rung by J (b02 gated), the wildcard by CLaMP 3 outside them (b03 is in already)
    assert [r['name'] for r in fin['finalists']] == ['preset', 'b01', 'b03', 'neg_pair']
    assert fin['finalists'][-1]['role'] == 'wildcard' and fin['finalists'][-1]['neg']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
