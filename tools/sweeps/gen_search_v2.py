# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Helpers of the v2 decoding-settings night (logs/gen_search/v2_night.sh, context/text/decoding_search.md):
the parts of the panel that are not a run of an existing tool.

    python tools/sweeps/gen_search_v2.py genset "cfg=2.5,temperature=1.1"   # head2head --set lines of a setting
    python tools/sweeps/gen_search_v2.py finalists --out results/gen_search/v2 [--n-top 3]
    python tools/sweeps/gen_search_v2.py mp3 results/gen_search/v2/late/caption_v2
    python tools/sweeps/gen_search_v2.py panel --out results/gen_search/v2

genset     a text_eval setting spec, resolved with text_eval's defaults (T 0.9, top-p 0.9, ...), as one `key=value` per
           line for head2head.py ours --set (Generator option names). Every knob is written, so the f1 preset's own
           values (guidance 2.5, T 1.1, DRY 3, no top-p) never leak into a setting that differs. Exit 2 for settings the
           Generator cannot run (neg: text_eval's pair / neutral branch has no Generator option; retrieve; best_of).
finalists  <out>/finalists.json + `name<TAB>spec` lines: `preset` (the control), the best --n-top non-gated settings of
           the last stage B rung by J, and the wildcard = the best non-gated setting by CLaMP 3 text-side contrast (first
           segment, mean of EN and UK) over stage A + the last rung if not already in, else the best F outside them.
           preset_s2 (a second seed of preset) never enters.
mp3        every .mid under the folders -> .mp3 next to it (FluidR3), skipping those done.
panel      <out>/panel.md: every finalist's metrics (text_eval board, F_late, MidiCaps, CLaMP 3 text side and MidiCaps,
           length) and its rank under the objectives fixed in the plan: O1 = J; O2 = mean(CK, CKD, instrument recall,
           caption match); O3 = mean(CLaMP 3 text contrast, MidiCaps contrast) (Frechet shown, not in O3: its pool is
           the MidiCaps test files, so it runs only with FRECHET_POOL=1 in the night script); O4 = mean rank over F,
           F_late, O2, CLaMP 3 contrast, Q (low) and Frechet (low, when present). Gated settings rank last everywhere.
"""

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOUNDFONT = '/usr/share/sounds/sf2/FluidR3_GM.sf2'
H2H = ROOT / 'results' / 'head2head' / 'midicaps_spare'
CK = 'caption_v2'  # text_eval's folder name of checkpoints/caption_v2
GEN_KEYS = dict(temperature='temperature', top_p='top_p', top_k='top_k', min_p='min_p', cfg='cfg_scale',
                cfg_notes='cfg_notes', cfg_end='cfg_end', cfg_linear='cfg_linear', dry='dry_multiplier',
                dry_key='dry_key', dry_allowed='dry_allowed', dry_base='dry_base', inst_t='instrument_temperature')
OFF_IF_ZERO = ('top_k', 'min_p', 'inst_t')  # text_eval's 0 = off; the Generator's off = None


def load_json(path):
    path = Path(path)
    return json.loads(path.read_text().replace('NaN', 'null')) if path.exists() else None


def num(v):
    return v if isinstance(v, (int, float)) and v is not None and math.isfinite(v) else None


def genset(spec):
    sys.path.insert(0, str(ROOT / 'eval' / 'compare'))
    sys.argv = sys.argv[:1]
    from text_eval import parse_setting
    st = parse_setting(f'x:{spec}', temperature=0.9, top_p=0.9)
    if st.neg != 'none' or st.retrieve or st.best_of > 1:
        print(f'genset: {spec!r} has no Generator equivalent (neg / retrieve / best_of)', file=sys.stderr)
        return 2
    for k, g in GEN_KEYS.items():
        v = getattr(st, k)
        if (k == 'top_p' and math.isnan(v)) or (k in OFF_IF_ZERO and not v):
            v = None
        print(f'{g}={json.dumps(v)}')
    return 0


def last_rung(state):
    keys = sorted((k for k in state if k.startswith('stage_b_r')), key=lambda k: int(k[len('stage_b_r'):]))
    return (keys[-1], state[keys[-1]]) if keys else (None, [])


def text_contrast(path):
    """setting -> CLaMP 3 contrast (first segment), mean over the caption languages present."""
    res = load_json(path)
    if not res:
        return {}
    by = {}
    for lang in res.get('caption', {}).values():
        for name, s in lang['first']['contrast']['rows'].items():
            by.setdefault(name, []).append(s['mean'])
    return {k: sum(v) / len(v) for k, v in by.items()}


def finalists(args):
    out = Path(args.out)
    state = load_json(out / 'search.json') or {}
    rung_key, rung = last_rung(state)
    stage_a = state.get('stage_a', [])
    specs = {b['setting']: b['spec'] for b in stage_a + rung}
    ok = lambda b: not b['gated'] and num(b['J']) is not None  # noqa: E731
    chosen = ['preset'] if 'preset' in specs else []
    for b in sorted((b for b in rung if ok(b)), key=lambda b: -b['J']):
        if len(chosen) >= args.n_top + 1:
            break
        if b['setting'] not in chosen and b['setting'] != 'preset_s2':
            chosen.append(b['setting'])
    contrast = text_contrast(out / 'stageA' / CK / 'clamp3.json')
    if rung_key:
        contrast.update(text_contrast(out / f'stageB_r{rung_key[len("stage_b_r"):]}' / CK / 'clamp3.json'))
    pool = [b for b in stage_a + rung if ok(b) and b['setting'] not in chosen and b['setting'] != 'preset_s2']
    wild, why = None, ''
    scored = [b for b in pool if b['setting'] in contrast]
    if scored:
        best = max(scored, key=lambda b: contrast[b['setting']])
        wild, why = best['setting'], f"CLaMP 3 text contrast {contrast[best['setting']]:.4f}"
    elif pool:
        best = max((b for b in pool if num(b['F']) is not None), key=lambda b: b['F'], default=None)
        if best:
            wild, why = best['setting'], f"no CLaMP 3 scores: best F {best['F']:.3f}"
    if wild:
        chosen.append(wild)
    rows = [dict(name=n, spec=specs[n], role='control' if n == 'preset' else 'wildcard' if n == wild else 'top',
                 neg='neg=' in specs[n] and 'neg=none' not in specs[n]) for n in chosen]
    (out / 'finalists.json').write_text(json.dumps(dict(rung=rung_key, wildcard_reason=why, finalists=rows), indent=1))
    for r in rows:
        print(f"{r['name']}\t{r['spec']}")
    return 0


def mp3(args):
    sys.path.insert(0, str(ROOT))
    from musicar.data.midi_io import render_mp3
    n = 0
    for d in args.dirs:
        for m in sorted(Path(d).rglob('*.mid')):
            if not m.with_suffix('.mp3').exists():
                render_mp3(m, SOUNDFONT)
                n += 1
    print(f'mp3: {n} files rendered')
    return 0


def rank(values, high=True):
    """name -> rank (1 = best) over the names with a value; None for the others."""
    have = sorted((k for k, v in values.items() if v is not None), key=lambda k: -values[k] if high else values[k])
    return {k: (have.index(k) + 1 if k in have else None) for k in values}


def panel(args):
    out = Path(args.out)
    fin = load_json(out / 'finalists.json')
    if not fin:
        print('panel: no finalists.json', file=sys.stderr)
        return 1
    names = [r['name'] for r in fin['finalists']]
    state = load_json(out / 'search.json') or {}
    _, rung = last_rung(state)
    board = {b['setting']: b for b in state.get('stage_a', [])}
    board.update({b['setting']: b for b in rung})  # the last rung has the most rows
    late = {b['setting']: b for b in (load_json(out / 'late' / 'scores.json') or [])}
    mc = load_json(H2H / 'scores.json') or {}
    mcs = mc.get('scores', {})
    clamp_mc = load_json(H2H / 'clamp3.json') or {}
    text_c = text_contrast(out / 'stageA' / CK / 'clamp3.json')
    rk, _ = last_rung(state)
    if rk:
        text_c.update(text_contrast(out / f'stageB_r{rk[len("stage_b_r"):]}' / CK / 'clamp3.json'))
    mc_c = {}
    for lang in clamp_mc.get('caption', {}).values():
        for n, s in lang['first']['contrast']['rows'].items():
            mc_c[n] = s['mean']
    frechet = {n: s['mean'] for n, s in clamp_mc.get('frechet', {}).get('first', {}).get('rows', {}).items()}

    def mcv(metric, name):
        r = mcs.get(metric, {}).get('rows', {}).get(f'{args.tag}_{name}')
        return r['mean'] if r else None

    rows = {}
    for n in names:
        b, lb = board.get(n, {}), late.get(n, {})
        o2_parts = [mcv(m, n) for m in ('ck', 'ckd', 'recall', 'match')]
        c_parts = [v for v in (text_c.get(n), mc_c.get(f'{args.tag}_{n}')) if v is not None]
        rows[n] = dict(F=num(b.get('F')), Q=num(b.get('Q')), J=num(b.get('J')), gated=bool(b.get('gated')),
                       F_late=num(lb.get('F_late')), late_gated=bool(lb.get('gated')),
                       tb=mcv('tb', n), tbt=mcv('tbt', n), ck=mcv('ck', n), ckd=mcv('ckd', n), recall=mcv('recall', n),
                       match=mcv('match', n),
                       O2=sum(o2_parts) / 4 if all(v is not None for v in o2_parts) else None,
                       text_c=text_c.get(n), mc_c=mc_c.get(f'{args.tag}_{n}'),
                       O3=sum(c_parts) / len(c_parts) if c_parts else None, frechet=frechet.get(f'{args.tag}_{n}'))
    gated = {n for n, r in rows.items() if r['gated'] or r['late_gated']}
    open_ = [n for n in names if n not in gated]
    o4_metrics = [('F', True), ('F_late', True), ('O2', True), ('O3', True), ('Q', False), ('frechet', False)]
    ranks = {m: rank({n: rows[n][m] for n in open_}, high) for m, high in o4_metrics}
    for n in open_:
        rs = [ranks[m][n] for m, _ in o4_metrics if ranks[m][n] is not None]
        rows[n]['O4'] = sum(rs) / len(rs) if rs else None
    for n in gated:
        rows[n]['O4'] = None
    f = lambda v, p=3: '-' if v is None else f'{v:.{p}f}'  # noqa: E731
    noise = state.get('noise')
    lines = ['# v2 decoding settings: the finalists', '',
             f"Finalists from {fin.get('rung')} (top by J) + the wildcard ({fin.get('wildcard_reason') or 'none'}). "
             f"text_eval seed noise floor |J(preset) - J(preset_s2)| = {f(num(noise))}. Gates: runaway <= 0.20, "
             'copies <= 0.25 (stage B board or the late run).', '',
             '| setting | role | spec | F | Q | J | F_late | TB | TBT | CK | CKD | recall | match | O2 | CLaMP 3 text | '
             'CLaMP 3 MidiCaps | O3 | Frechet | O4 | gate |', '|' + '---|' * 20]
    role = {r['name']: r['role'] for r in fin['finalists']}
    spec = {r['name']: r['spec'] for r in fin['finalists']}
    for n in names:
        r = rows[n]
        lines.append(f"| {n} | {role[n]} | {spec[n] or 'defaults'} | {f(r['F'])} | {f(r['Q'], 2)} | {f(r['J'])} | "
                     f"{f(r['F_late'])} | {f(r['tb'], 2)} | {f(r['tbt'], 2)} | {f(r['ck'], 2)} | {f(r['ckd'], 2)} | "
                     f"{f(r['recall'], 2)} | {f(r['match'], 2)} | {f(r['O2'])} | {f(r['text_c'], 4)} | "
                     f"{f(r['mc_c'], 4)} | {f(r['O3'], 4)} | {f(r['frechet'], 1)} | {f(r['O4'], 2)} | "
                     f"{'OUT' if n in gated else 'ok'} |")
    ref = [(k, mcs.get('ck', {}).get('rows', {}).get(k)) for k in ('f1', f'{args.tag}_shipped', 'real', 'real_shuffled')]
    lines += ['', 'MidiCaps references (CK): ' + ', '.join(f"{k} {v['mean']:.2f}" for k, v in ref if v) +
              ' (f1 = v1 with the shipped preset, no top-p; v2_shipped = v2 with the shipped preset, no top-p; the '
              'finalists carry text_eval\'s top-p 0.9 unless their spec says otherwise). Paired bootstraps: '
              'results/head2head/midicaps_spare/scores.md and clamp3.md.', '', '## Rankings', '']
    for o, high, label in [('J', True, 'O1: J'), ('O2', True, 'O2: MidiCaps composite'), ('O3', True, 'O3: CLaMP 3'),
                           ('O4', False, 'O4: mean rank')]:
        order = sorted((n for n in open_ if rows[n][o] is not None), key=lambda n: -rows[n][o] if high else rows[n][o])
        lines.append(f"- **{label}**: " + (' > '.join(f'{n} ({f(rows[n][o])})' for n in order) or 'no scores') +
                     (f" | gated: {', '.join(sorted(gated))}" if gated else ''))
    for d in sorted(out.glob('length_ramp*')):
        if (d / 'summary.md').exists():
            lines += ['', f'## Length, {d.name}', '', (d / 'summary.md').read_text()]
    (out / 'panel.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    g = sub.add_parser('genset')
    g.add_argument('spec')
    f = sub.add_parser('finalists')
    f.add_argument('--out', required=True)
    f.add_argument('--n-top', type=int, default=3)
    m = sub.add_parser('mp3')
    m.add_argument('dirs', nargs='+')
    q = sub.add_parser('panel')
    q.add_argument('--out', required=True)
    q.add_argument('--tag', default='v2', help='prefix of the MidiCaps folders (<tag>_<setting>)')
    args = p.parse_args()
    return dict(genset=lambda: genset(args.spec), finalists=lambda: finalists(args), mp3=lambda: mp3(args),
                panel=lambda: panel(args))[args.cmd]()


if __name__ == '__main__':
    sys.exit(main())
