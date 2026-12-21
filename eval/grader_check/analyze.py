"""
Grader check, step 3 (CPU): does each grader order the tiers, catch corruptions, agree across soundfonts, and
avoid easy-to-game note statistics?

    <grader venv>/bin/python eval/grader_check/analyze.py --run <run dir>

Reads <run>/manifest.csv + scores.csv, writes <run>/summary.md. Gate per grader (decided 2026-12-21): Spearman with
the tier order > 0.6, corrupted-vs-original pair accuracy > 90%, rank agreement across soundfonts > 0.7.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

LEVEL = {'A': 5, 'B': 4, 'C': 3, 'D': 2, 'E': 1, 'F': 0}  # expected order A > B > C > D > E > F
GRADERS = ('muq_MI', 'abx_CE', 'abx_CU', 'abx_PC', 'abx_PQ')
STATS = ('density', 'n_programs', 'drums', 'mean_velocity', 'pitch_range')
MAIN_FONT = 'fluidr3'


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    return p.parse_args()


def auc(hi, lo):
    """P(a random clip of `hi` scores above a random clip of `lo`), ties half."""
    hi, lo = np.asarray(hi)[:, None], np.asarray(lo)[None, :]
    return float(((hi > lo) + 0.5 * (hi == lo)).mean())


def main():
    run = Path(parse_args().run)
    clips = {r['id']: r for r in csv.DictReader(open(run / 'manifest.csv'))}
    scores = defaultdict(dict)  # (id, font) -> grader -> value
    for r in csv.DictReader(open(run / 'scores.csv')):
        scores[(r['id'], r['soundfont'])] = {g: float(r[g]) for g in GRADERS}
    fonts = sorted({f for _, f in scores})
    ids = [i for i in clips if (i, MAIN_FONT) in scores]
    tiers = sorted({clips[i]['tier'] for i in ids})
    group = {t: t[0] for t in tiers}
    out = [f'# Grader check: {run.name}', '', f'{len(ids)} clips x {len(fonts)} soundfonts ({", ".join(fonts)}); '
           f'tables on {MAIN_FONT} unless noted. Expected order A > B > C > D > E > F.', '']

    def col(g, sel, font=MAIN_FONT):
        return [scores[(i, font)][g] for i in sel]

    # tier means
    out += ['## Tier means (sd)', '', '| tier | n | ' + ' | '.join(GRADERS) + ' |', '|---|---|' + '---|' * len(GRADERS)]
    for t in tiers:
        sel = [i for i in ids if clips[i]['tier'] == t]
        cells = [f'{np.mean(col(g, sel)):.2f} ({np.std(col(g, sel)):.2f})' for g in GRADERS]
        out.append(f'| {t} | {len(sel)} | ' + ' | '.join(cells) + ' |')

    # gate metrics
    lv = [LEVEL[group[clips[i]['tier']]] for i in ids]
    pairs = [(i, clips[i]['pair_of']) for i in ids if clips[i]['pair_of'] and (clips[i]['pair_of'], MAIN_FONT) in scores]
    out += ['', '## Gate', '', '| grader | Spearman vs order | pair acc (orig > corrupted) | soundfont agreement | '
            'pass |', '|---|---|---|---|---|']
    for g in GRADERS:
        rho = spearmanr(col(g, ids), lv).statistic
        acc = np.mean([scores[(o, MAIN_FONT)][g] > scores[(c, MAIN_FONT)][g] for c, o in pairs]) if pairs else np.nan
        sf = spearmanr(col(g, ids, fonts[0]), col(g, ids, fonts[-1])).statistic if len(fonts) > 1 else np.nan
        ok = rho > 0.6 and acc > 0.9 and (np.isnan(sf) or sf > 0.7)
        out.append(f'| {g} | {rho:.3f} | {acc:.1%} | {sf:.3f} | {"yes" if ok else "no"} |')

    # adjacent-group AUCs
    groups = sorted({group[t] for t in tiers})
    out += ['', '## AUC: P(higher group scores above lower group)', '',
            '| pair | ' + ' | '.join(GRADERS) + ' |', '|---|' + '---|' * len(GRADERS)]
    for a, b in [('A', 'B'), ('B', 'C'), ('C', 'D'), ('D', 'E'), ('E', 'F'), ('A', 'C'), ('A', 'F')]:
        if a in groups and b in groups:
            ha = [i for i in ids if group[clips[i]['tier']] == a]
            hb = [i for i in ids if group[clips[i]['tier']] == b]
            out.append(f'| {a} > {b} | ' + ' | '.join(f'{auc(col(g, ha), col(g, hb)):.2f}' for g in GRADERS) + ' |')

    # pair accuracy per corruption
    kinds = sorted({clips[c]['tier'] for c, _ in pairs})
    out += ['', '## Pair accuracy per corruption', '', '| corruption | n | ' + ' | '.join(GRADERS) + ' |',
            '|---|---|' + '---|' * len(GRADERS)]
    for k in kinds:
        kp = [(c, o) for c, o in pairs if clips[c]['tier'] == k]
        out.append(f'| {k} | {len(kp)} | ' + ' | '.join(
            f'{np.mean([scores[(o, MAIN_FONT)][g] > scores[(c, MAIN_FONT)][g] for c, o in kp]):.0%}'
            for g in GRADERS) + ' |')

    # bias: note statistics
    real = [i for i in ids if group[clips[i]['tier']] in 'AB']
    out += ['', '## Bias: Spearman of score with note statistics (real music, tiers A + B)', '',
            '| stat | ' + ' | '.join(GRADERS) + ' |', '|---|' + '---|' * len(GRADERS)]
    for s in STATS:
        x = [float(clips[i][s]) for i in real]
        out.append(f'| {s} | ' + ' | '.join(f'{spearmanr(x, col(g, real)).statistic:+.2f}' for g in GRADERS) + ' |')
    X = np.column_stack([[float(clips[i][s]) for i in ids] for s in STATS] + [np.ones(len(ids))])
    r2 = []
    for g in GRADERS:
        y = np.array(col(g, ids))
        resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
        r2.append(1 - resid.var() / y.var())
    out += ['', 'R^2 of a linear fit of the score on those statistics (all clips): ' +
            ', '.join(f'{g} {v:.2f}' for g, v in zip(GRADERS, r2))]

    # grader agreement
    out += ['', '## Grader agreement (Spearman, all clips)', '', '| | ' + ' | '.join(GRADERS) + ' |',
            '|---|' + '---|' * len(GRADERS)]
    for g in GRADERS:
        out.append(f'| {g} | ' + ' | '.join(f'{spearmanr(col(g, ids), col(h, ids)).statistic:.2f}'
                                          for h in GRADERS) + ' |')

    # top / bottom by MuQ-Eval
    order = sorted(ids, key=lambda i: scores[(i, MAIN_FONT)]['muq_MI'])
    for title, sel in (('Top 10 by muq_MI', order[::-1][:10]), ('Bottom 10 by muq_MI', order[:10])):
        out += ['', f'## {title}', '', '| id | muq_MI | abx_CE | label |', '|---|---|---|---|']
        for i in sel:
            out.append(f'| {i} | {scores[(i, MAIN_FONT)]["muq_MI"]:.2f} | {scores[(i, MAIN_FONT)]["abx_CE"]:.2f} | '
                       f'{clips[i]["label"][:80]} |')

    (run / 'summary.md').write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
