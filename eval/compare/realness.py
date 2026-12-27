# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""How far a system's pieces are from the real files of the same captions, in the statistics of the notes: a quality
score for decoding settings that caption following cannot saturate (context/text/decoding_search_v3.md).

    .venv/bin/python eval/compare/realness.py --task midicaps --first 200 caption_v2 pfinh_tuned midi_llm

Per piece, on its first SECONDS seconds: FEATURES, in 8 families. Per feature the Wasserstein-1 distance between the
system's pieces and the real files, in standard deviations of the real files; a family = the mean of its features;
R = the mean of the families. 0 = the same distribution. Nothing about the caption enters, and no model does either.
`floor` = two disjoint halves of other real files against each other at the same number of pieces: what sampling noise alone gives.
R sees distributions, not music: a system could match all of them and still sound bad. It is an instrument for
ranking settings of ONE model, the choice stays with the ear.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from musicar.data.features import FIELDS, file_features  # noqa: E402
from musicar.data.loader import DRUM_PROGRAM  # noqa: E402
from musicar.eval import sample_eval  # noqa: E402
from musicar.generation.repetition import chords, copies  # noqa: E402

SECONDS, DT, MIN_NOTES = 60.0, 0.02, 16
FAMILIES = dict(
    density=('log_nps', 'log_ops', 'notes_per_onset'),
    pitch=('pitch_mean', 'pitch_std'),
    velocity=('vel_mean', 'vel_std'),
    band=('instruments', 'top_share', 'drums'),
    harmony=('pc_entropy', 'key_conf'),
    rhythm=('tempo_conf', 'log_duration', 'log_gap'),
    repetition=('copies16', 'copies4'),
    development=('density_var', 'density_drift', 'mix_change'),
)
FEATURES = tuple(f for fs in FAMILIES.values() for f in fs)


def piece_features(tok, prog, seconds=SECONDS, last=False):
    """FEATURES of one piece (tokens (n, 4), programs (n,)), nan where undefined; None for a piece without notes. last:
    of its last `seconds` instead of the first."""
    onset = np.cumsum(tok[:, 3]) * DT
    keep = onset > onset[-1] - seconds if last else onset <= seconds
    tok, prog = tok[keep].astype(np.int64), prog[keep].astype(np.int64)
    if len(tok) < MIN_NOTES:
        return None
    f = dict(zip(FIELDS, file_features(tok, prog)[0]))
    pitched = prog != DRUM_PROGRAM
    share = np.bincount(prog, minlength=129) / len(prog)
    pc = np.bincount(tok[pitched, 0] % 12, minlength=12) / max(1, pitched.sum())
    keys, notes, _, _ = chords(tok[:, 0], tok[:, 3], prog)
    length = copies(keys)[0] if len(keys) else np.zeros(0, int)

    def copied(m):
        cover = np.zeros(len(keys), bool)
        for i in np.flatnonzero(length >= m):
            cover[i - length[i] + 1:i + 1] = True
        return float(notes[cover].sum() / max(1, notes.sum())) if len(keys) else 0.0

    c = sample_eval.consistency_metrics(tok[:, 0], tok[:, 1], tok[:, 3], prog, []) or {}
    row = dict(log_nps=np.log(f['nps']), log_ops=np.log(f['ops']), notes_per_onset=min(f['notes_per_onset'], 20.0),
               pitch_mean=f['pitch_mean'] if pitched.any() else np.nan, pitch_std=f['pitch_std'] if pitched.any() else np.nan,
               vel_mean=f['vel_mean'], vel_std=f['vel_std'], instruments=float((share >= 0.02).sum()),
               top_share=float(share.max()), drums=f['drums'],
               pc_entropy=float(-(pc[pc > 0] * np.log2(pc[pc > 0])).sum()) if pitched.any() else np.nan,
               key_conf=f['key_conf'] if pitched.any() else np.nan, tempo_conf=f['tempo_conf'],
               log_duration=float(np.log(np.median(tok[pitched, 2]) + 1)) if pitched.any() else np.nan,
               log_gap=float(np.log(tok[1:, 3].max() * DT + 0.02)), copies16=copied(16), copies4=copied(4),
               density_var=c.get('density_var', np.nan), density_drift=c.get('density_drift', np.nan),
               mix_change=c.get('mix_change', np.nan))
    return [float(row[k]) for k in FEATURES]


def file_row(path):
    from head2head import read_midi
    res = read_midi(path) if Path(path).exists() else None
    row = piece_features(*res) if res is not None and len(res[0]) else None
    return row or [np.nan] * len(FEATURES)


def table(paths, workers=6):
    """(n files, FEATURES) of MIDI files, nan rows for missing / empty ones."""
    with ProcessPoolExecutor(workers) as ex:
        return np.array(list(ex.map(file_row, map(str, paths), chunksize=8)), float)


def w1(a, b):
    """Wasserstein-1 distance of two samples, nans left out."""
    a, b = np.sort(a[~np.isnan(a)]), np.sort(b[~np.isnan(b)])
    if not len(a) or not len(b):
        return np.nan
    grid = np.concatenate([a, b])
    grid.sort()
    fa = np.searchsorted(a, grid[:-1], side='right') / len(a)
    fb = np.searchsorted(b, grid[:-1], side='right') / len(b)
    return float((np.abs(fa - fb) * np.diff(grid)).sum())


def distances(x, real, sd):
    """{feature: W1 in real sds}, {family: mean}, R of a table against the real one."""
    f = {k: w1(x[:, j], real[:, j]) / sd[j] for j, k in enumerate(FEATURES)}
    fam = {k: float(np.nanmean([f[m] for m in ms])) for k, ms in FAMILIES.items()}
    return f, fam, float(np.nanmean(list(fam.values())))


def compare(tables, real, draws=300, seed=0):
    """{system: features, families, R, low, high} and {(a, b): R difference with interval} by a bootstrap over captions,
    the same draw for every system and for the real files."""
    sd = np.nanstd(real, 0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(real), (draws, len(real)))
    res, per = {}, {}
    for name, x in tables.items():
        f, fam, r = distances(x, real, sd)
        per[name] = np.array([distances(x[i], real[i], sd)[2] for i in idx])
        lo, hi = np.percentile(per[name] - per[name].mean() + r, [2.5, 97.5])
        res[name] = dict(features=f, families=fam, R=r, low=float(lo), high=float(hi))
    return res, per


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--task', choices=['midicaps', 'midicaps_spare'], default='midicaps_spare')
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--draws', type=int, default=300)
    p.add_argument('--out', default='')
    p.add_argument('systems', nargs='+')
    args = p.parse_args()
    d = ROOT / 'results' / 'head2head' / args.task
    ps = [q for q in json.loads((d / 'prompts.json').read_text())['prompts'][:args.first or None] if not q.get('excluded')]
    files = lambda s: [d / s / f"{q['id']}_0.mid" for q in ps]  # noqa: E731
    real = table(files('real'))
    used = {q['md5'] for q in ps}
    pool = sorted(q for q in (ROOT / 'results/head2head/midicaps/real_all').glob('*.mid') if q.stem not in used)
    extra = table(pool[:2 * len(ps)])
    res, per = compare({s: table(files(s)) for s in args.systems}, real, args.draws)
    n = len(extra) // 2
    floor = distances(extra[:n], extra[n:], np.nanstd(real, 0))
    res['floor (real vs real)'] = dict(features=floor[0], families=floor[1], R=floor[2], low=np.nan, high=np.nan)
    print(f'{len(ps)} captions, first {SECONDS:.0f} s; W1 to the real files in real sds, R = mean of the families\n')
    print('| system | R (95%) | ' + ' | '.join(FAMILIES) + ' |\n' + '|---' * (len(FAMILIES) + 2) + '|')
    for s, r in sorted(res.items(), key=lambda kv: kv[1]['R']):
        print(f"| {s} | {r['R']:.3f} ({r['low']:.3f}-{r['high']:.3f}) | " +
              ' | '.join(f'{v:.2f}' for v in r['families'].values()) + ' |')
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    os.nice(5)
    main()
