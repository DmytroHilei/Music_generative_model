# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Does a caption model play as loud, busy, high, thick and expressive as its caption asks? For models with and without the note
tables (musicar/text/note_tables.py): 174 captions (English and Ukrainian, three ensembles) ask for
  levels   very low .. very high of one table ('a very soft piece for solo piano'); expression: mechanical / expressive
  combos   two or three tables at once, against their usual pairing ('soft but busy')
  changes  a level that moves ('starts soft and ends loud'); no table can say that, only the caption's text
and the notes are measured with the tables' own measure. Scores:
  order    share of caption pairs (same ensemble and language, asked levels >= 1 apart) that come out in the asked order (chance 0.5)
  side     combos: share of pieces with every asked table on the asked side of the medium value (chance 0.25 for two, 0.125 for three)
  moved    changes: share of pieces whose last third differs from the first third in the asked direction (chance 0.5)

    .venv-cuda/bin/python eval/compare/note_follow.py --checkpoint /data/musicar_checkpoints/r0_pfinh --out results/note_follow/v3
    .venv/bin/python eval/compare/note_follow.py --report results/note_follow/v3 [more folders]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval' / 'compare'), str(ROOT / 'tools' / 'sweeps')]

from musicar.text.note_tables import LEVEL_VALUES, NOTE_TABLES, measure  # noqa: E402

FOR = dict(en=('for solo piano', 'for electric guitar, bass and drums', 'for strings and flute'),
           uk=('для фортепіано соло', "для електрогітари, бас-гітари та ударних", 'для струнних і флейти'))
LEVELS = dict(
    en=dict(loudness=('a very soft piece {}', 'a soft piece {}', 'a piece {} with medium dynamics', 'a loud piece {}', 'a very loud piece {}'),
            pace=('a very sparse piece {}', 'a sparse piece {}', 'a moderately busy piece {}', 'a busy piece {}', 'a very busy piece {}'),
            register=('a piece {} in a very low register', 'a piece {} in a low register', 'a piece {} in a middle register',
                      'a piece {} in a high register', 'a piece {} in a very high register'),
            texture=('a piece {} with a very thin texture', 'a piece {} with a thin texture', 'a piece {} with a medium texture',
                     'a piece {} with a thick texture', 'a piece {} with a very thick texture'),
            expression=(None, 'a mechanical piece {}', None, 'an expressive piece {}', None)),
    uk=dict(loudness=('дуже тихий твір {}', 'тихий твір {}', 'твір {} середньої гучності', 'гучний твір {}', 'дуже гучний твір {}'),
            pace=('дуже розріджений твір {}', 'розріджений твір {}', 'твір {} з помірним ритмом', 'насичений твір {}', 'дуже насичений твір {}'),
            register=('твір {} у дуже низькому регістрі', 'твір {} у низькому регістрі', 'твір {} у середньому регістрі',
                      'твір {} у високому регістрі', 'твір {} у дуже високому регістрі'),
            texture=('твір {} з дуже тонкою фактурою', 'твір {} з тонкою фактурою', 'твір {} із середньою фактурою',
                     'твір {} зі щільною фактурою', 'твір {} з дуже щільною фактурою'),
            expression=(None, 'механічний твір {}', None, 'виразний твір {}', None)))
COMBOS = [
    (dict(loudness=-1, pace=1), 'a soft but busy piece {}', 'тихий, але насичений твір {}'),
    (dict(loudness=1, pace=-1), 'a loud, sparse piece {}', 'гучний розріджений твір {}'),
    (dict(loudness=-1, texture=1), 'a soft piece {} with thick chords', 'тихий твір {} зі щільною фактурою'),
    (dict(loudness=1, texture=-1, register=1), 'a loud piece {} with a thin texture in a high register',
     'гучний твір {} з тонкою фактурою у високому регістрі')]
CHANGES = [('loudness', 1, 'a piece {} that starts soft and ends loud', 'твір {}, що починається тихо й завершується гучно'),
           ('loudness', -1, 'a piece {} that starts loud and ends soft', 'твір {}, що починається гучно й завершується тихо'),
           ('pace', 1, 'a piece {} that starts sparse and ends busy', 'твір {}, що починається розріджено й завершується насичено')]
SETTING = dict(top_p=0.96, dry_multiplier=1.0, dry_allowed=16, tempo_lock=4.0, program_push=5.0, keep_style=False, eos_ramp=1.0)  # V3's


def prompts():
    """[dict(id, caption, kind, ask {table: level}, group)], group = the ensemble and language."""
    out = []

    def add(kind, ask, text, lang, e):
        out.append(dict(id=f'n{len(out):03d}', caption=text.format(FOR[lang][e]), kind=kind, ask=ask, group=f'{lang}{e}'))
    for li, lang in enumerate(('en', 'uk')):
        for e in range(3):
            for table, texts in LEVELS[lang].items():
                for lv, text in zip((-2, -1, 0, 1, 2), texts):
                    if text:
                        add('level', {table: lv}, text, lang, e)
            for ask, *text in COMBOS:
                add('combo', ask, text[li], lang, e)
            for table, sign, *text in CHANGES:
                add('change', {table: sign}, text[li], lang, e)
    return out


def values(folder, rows):
    """{id: (values of the piece, of its first third, of its last third)} of the pieces with notes."""
    import h2h_midicaps as H
    out = {}
    for p in rows:
        f = Path(folder) / f"{p['id']}_0.mid"
        res = H.read_midi(str(f)) if f.exists() else None
        if res is None or len(res[0]) < 24:
            continue
        tok, prog = (np.asarray(x) for x in res)
        n = len(tok) // 3
        out[p['id']] = tuple(measure(t[:, 0], t[:, 1], t[:, 3], g) for t, g in ((tok, prog), (tok[:n], prog[:n]), (tok[-n:], prog[-n:])))
    return out


def ordered(rows, v, table):
    """Share of the pairs in the asked order (a tie = half); nan without pairs."""
    r = [(p['group'], p['ask'][table], v[p['id']][0][table]) for p in rows
         if p['kind'] == 'level' and table in p['ask'] and p['id'] in v and v[p['id']][0][table] is not None]
    hits = [0.5 if a[2] == b[2] else float(b[2] > a[2]) for a in r for b in r if a[0] == b[0] and b[1] - a[1] >= 1]
    return float(np.mean(hits)) if hits else float('nan')


def scores(rows, v):
    out = {}
    for lang in ('en', 'uk'):
        mine = [p for p in rows if p['group'].startswith(lang)]
        for t in NOTE_TABLES:
            out[f'{t} {lang}'] = ordered(mine, v, t)
        side = [all(v[p['id']][0][t] is not None and (v[p['id']][0][t] - LEVEL_VALUES[t][2]) * s > 0 for t, s in p['ask'].items())
                for p in mine if p['kind'] == 'combo' and p['id'] in v]
        moved = [(v[p['id']][2][t] - v[p['id']][1][t]) * s > 0 for p in mine if p['kind'] == 'change' and p['id'] in v
                 for t, s in p['ask'].items()]
        out[f'combos {lang}'] = float(np.mean(side)) if side else float('nan')
        out[f'changes {lang}'] = float(np.mean(moved)) if moved else float('nan')
    out['pieces'] = len(v)
    return out


def report(folders):
    rows, res, levels = prompts(), {}, {}
    for f in folders:
        v = values(f, rows)
        res[Path(f).name] = scores(rows, v)
        levels[Path(f).name] = {t: [np.median([v[p['id']][0][t] for p in rows if p['kind'] == 'level' and p['ask'].get(t) == lv and p['id'] in v
                                               and v[p['id']][0][t] is not None] or [np.nan]) for lv in (-2, -1, 0, 1, 2)] for t in NOTE_TABLES}
    keys = list(next(iter(res.values())))
    lines = ['| score | ' + ' | '.join(res) + ' |', '|---' * (len(res) + 1) + '|']
    lines += [f'| {k} | ' + ' | '.join(f'{r[k]:.2f}' if k != 'pieces' else str(r[k]) for r in res.values()) + ' |' for k in keys]
    lines += ['', 'Median value played when asked for very low / low / medium / high / very high (typical value of real files):', '']
    lines += [f'- {n}, {t}: ' + ' / '.join(f'{x:.1f}' for x in m) + f' ({" / ".join(f"{x:.1f}" for x in LEVEL_VALUES[t])})'
              for n, lv in levels.items() for t, m in lv.items()]
    return '\n'.join(lines), res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint')
    p.add_argument('--out')
    p.add_argument('--seconds', type=float, default=40.0)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--seed', type=int, default=4321)
    p.add_argument('--options', default='{}', help='JSON of generate options on top of SETTING')
    p.add_argument('--report', nargs='+', default=[], help='folders to compare; no generation')
    a = p.parse_args()
    if not a.report:
        from gen_search_v3 import Runner
        opts = dict(SETTING, length_seconds=a.seconds, **json.loads(a.options))
        s = Runner(a.checkpoint, a.batch).run(Path(a.out), prompts(), opts, a.seed)
        print(f'{len(prompts())} pieces in {s:.0f} s -> {a.out}')
    text, res = report(a.report or [a.out])
    print(text)
    if not a.report:
        (Path(a.out) / 'summary.md').write_text(text + '\n')
        (Path(a.out) / 'scores.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
