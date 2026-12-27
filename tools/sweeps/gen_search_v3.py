# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Decoding-settings search for caption models with attribute tables (V3 = r0_pfinh; plan and rules:
context/text/decoding_search_v3.md). Every setting = the caption_v2 preset with some FACTORS changed.

    python tools/sweeps/gen_search_v3.py run --out DIR            # stages 1-4, resumes; prints the report
    python tools/sweeps/gen_search_v3.py run --out DIR --smoke    # every stage at toy size
    python tools/sweeps/gen_search_v3.py report --out DIR

1 screen   N_SCREEN settings of a balanced design (each run changes several factors at once, so every run informs every
           factor) + the control on 3 seeds, the first 96 dev captions (MidiCaps spare), 40 s each.
2 refine   an additive model of the factors, fitted on stage 1, proposes N_REFINE unseen settings; same captions.
3 confirm  the best N_FINAL by the refitted model + the control on all 300 dev captions, 60 s. The winner rule reads
           this stage only.
4 stress   the best two of stage 3 + the control: 180-s pieces with a context of 2,048 and 8,192 notes (scored on
           their last minute), and the 27 short
           EN / UK prompts of text_eval at 60 s, 4 pieces each (V2's preset looped on short captions, not on long ones).

Objective: R of eval/compare/realness.py (distance of the note statistics to the real files, lower = better) + PENALTY x
what a setting falls short of the GATES against the control: caption following, runaway, loops, length. Caption scores are
gates, not the target: V3 is at or above the real files on them, so more would only please the estimators.
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval' / 'compare')]

import h2h_midicaps as H  # noqa: E402
import realness  # noqa: E402
from musicar.jobstatus import JobStatus  # noqa: E402
from musicar.generation.caption_match import match, note_attributes, parse_caption  # noqa: E402

SPARE = ROOT / 'results' / 'head2head' / 'midicaps_spare'
CHECKPOINT = '/data/musicar_checkpoints/r0_pfinh'
PRESET = 'caption_v2'
# factor -> level -> the options it sets; the first level is the shipped preset's
FACTORS = dict(
    temperature={'1.1': dict(temperature=1.1), '1.0': dict(temperature=1.0), '1.05': dict(temperature=1.05),
                 '1.15': dict(temperature=1.15)},
    top_p={'0.9': dict(top_p=0.9), '0.93': dict(top_p=0.93), '0.96': dict(top_p=0.96), '0.98': dict(top_p=0.98)},
    guidance={'4 on 32': dict(cfg_scale=4.0, cfg_notes=32), '2.5 on 32': dict(cfg_scale=2.5, cfg_notes=32),
              '4 on 128': dict(cfg_scale=4.0, cfg_notes=128), '1.5 on all': dict(cfg_scale=1.5, cfg_notes=0),
              '2.5 on all': dict(cfg_scale=2.5, cfg_notes=0), '4 on all': dict(cfg_scale=4.0, cfg_notes=0)},
    dry={'3 from 8': dict(dry_multiplier=3.0, dry_allowed=8), '3 from 16': dict(dry_multiplier=3.0, dry_allowed=16),
         '3 from 32': dict(dry_multiplier=3.0, dry_allowed=32), '1 from 8': dict(dry_multiplier=1.0, dry_allowed=8),
         '1 from 16': dict(dry_multiplier=1.0, dry_allowed=16)},
    tempo_lock={'10': dict(tempo_lock=10.0), '0': dict(tempo_lock=0.0), '4': dict(tempo_lock=4.0)},
    push={'10': dict(program_push=10.0), '0': dict(program_push=0.0), '5': dict(program_push=5.0)},
    keep_style={'on': dict(keep_style=True), 'off': dict(keep_style=False)},
    lock_instruments={'on': dict(lock_instruments=True), 'off': dict(lock_instruments=False)},
    eos_ramp={'0.5': dict(eos_ramp=0.5), '1': dict(eos_ramp=1.0), '2': dict(eos_ramp=2.0)},
    instrument_t={'= T': dict(instrument_temperature=None), '0.9': dict(instrument_temperature=0.9)},
)
CONTROL = {f: next(iter(levels)) for f, levels in FACTORS.items()}
N_SCREEN, N_REFINE, N_FINAL = 48, 12, 4
SCREEN_CAPTIONS, SCREEN_SECONDS, SECONDS, LONG_SECONDS, LONG_CAPTIONS, SHORT_COPIES = 96, 40.0, 60.0, 180.0, 24, 4
SCREEN_NOTES = 1536  # 38 notes/s over 40 s: only runaway pieces are cut
CAPTION = ('key', 'named', 'exact', 'tempo', 'match')
# length: ends within 15% of the asked length, so a piece the preset's hard stop (at 1.2 x) had to end is a miss
OUTCOMES = (*CAPTION, 'runaway', 'loops', 'copies', 'length')
# how far below (above, for runaway / loops) the control a setting may be before it is penalised; loops: 15% of the real
# files are above LOOP_SHARE, the control 0%, so a setting may come near the real share but not reach it
GATES = dict(key=-0.05, named=-0.03, exact=-0.03, tempo=-0.05, match=-0.03, length=-0.05, runaway=0.02, loops=0.10)
PENALTY, LOOP_SHARE = 2.0, 0.5  # loops = share of pieces with more than half their notes in exact 16-chord copies


def log(msg):
    print(f'[v3 {time.strftime("%m-%d %H:%M:%S")}] {msg}', flush=True)


def options(levels):
    out = {}
    for f, lv in levels.items():
        out.update(FACTORS[f][lv])
    return out


def key_of(levels):
    return tuple(levels[f] for f in FACTORS)


def screen_design(n, seed=0, tries=3000):
    """n settings: every factor's levels equally often; of `tries` random fillings the one whose worst association
    between two factors (Cramer's V) is smallest."""
    rng = np.random.default_rng(seed)
    names = list(FACTORS)
    best, best_v = None, 9.0
    for _ in range(tries):
        cols = [rng.permutation(np.resize(np.arange(len(FACTORS[f])), n)) for f in names]
        worst = 0.0
        for a in range(len(names)):
            for b in range(a):
                ka, kb = len(FACTORS[names[a]]), len(FACTORS[names[b]])
                t = np.zeros((ka, kb))
                np.add.at(t, (cols[a], cols[b]), 1)
                e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / n
                worst = max(worst, math.sqrt(((t - e) ** 2 / e).sum() / n / (min(ka, kb) - 1)))
        if worst < best_v:
            best, best_v = cols, worst
    rows = [{f: list(FACTORS[f])[c[i]] for f, c in zip(names, best)} for i in range(n)]
    return rows, best_v


# --- generation -------------------------------------------------------------------------------------------------------

class Runner:
    """The model, loaded at the first setting that still has files to write."""

    def __init__(self, checkpoint, batch):
        self.checkpoint, self.batch, self.gen = checkpoint, batch, None

    def run(self, folder, prompts, opts, seed, batch=None):
        """<folder>/<id>_0.mid per prompt; finished batches are skipped. Returns the seconds it took."""
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'options.json').write_text(json.dumps(dict(opts, seed=seed), indent=1))
        t0, size = time.time(), batch or self.batch
        for b in range(0, len(prompts), size):
            rows = prompts[b:b + size]
            files = [folder / f"{p['id']}_0.mid" for p in rows]
            if all(f.exists() for f in files):
                continue
            from musicar.generation import piece
            if self.gen is None:
                self.gen = piece.Generator(self.checkpoint)
            args = piece.settings([PRESET], **opts)
            out = sys.stdout
            sys.stdout = open(os.devnull, 'w')
            try:
                pieces = piece.caption_batch(self.gen, args, [p['caption'] for p in rows], seed + b)
            finally:
                sys.stdout.close()
                sys.stdout = out
            for f, pc in zip(files, pieces):
                tmp = f.with_suffix('.tmp')
                pc.midi(args.max_polyphony, args.max_delta).write(str(tmp))
                tmp.replace(f)
        return time.time() - t0


# --- scores -----------------------------------------------------------------------------------------------------------

def piece_row(a):
    """OUTCOMES of one file, then realness.FEATURES; an empty file scores 0 on the caption and nan on the notes."""
    path, p, seconds, window, last = a
    nothing = [0.0 if 'key' in p else np.nan] * len(CAPTION) + [0.0, 0.0, np.nan, 0.0] + [np.nan] * len(realness.FEATURES)
    res = H.read_midi(path) if Path(path).exists() else None
    if res is None or len(res[0]) < realness.MIN_NOTES:
        return nothing
    tok, prog = res
    cap = [np.nan] * 5
    if 'key' in p:
        x = H.file_row(tok, prog, p)
        if x is None:
            return nothing
        named = match(parse_caption(p['caption']), note_attributes(*H.first_seconds(tok, prog)),
                      categories=True)[2].get('instruments', {})
        cap = [x['ck'], np.mean(list(named.values())) if named else np.nan, x['recall'], x['tb'], x['match']]
    whole = note_attributes(tok, prog)
    copies = H.copy_share(tok[:, 0].tolist(), tok[:, 3], prog, H.COPY_LEN)
    length = np.nan if not seconds else float(abs(tok[:, 3].sum() * realness.DT / seconds - 1) <= 0.15)
    features = realness.piece_features(tok, prog, window, last) or [np.nan] * len(realness.FEATURES)
    return [*cap, whole['runaway'], float(copies > LOOP_SHARE), copies, length, *features]


def rows_of(folder, prompts, seconds, window=SECONDS, last=False):
    """(n prompts, OUTCOMES + FEATURES, the latter on the first / last `window` seconds), cached in <folder>/rows.npy once every file is there."""
    cache = folder / 'rows.npy'
    if cache.exists() and np.load(cache).shape == (len(prompts), len(OUTCOMES) + len(realness.FEATURES)):
        return np.load(cache)
    with ProcessPoolExecutor(min(16, max(4, (os.cpu_count() or 4) // 4))) as ex:
        x = np.array(list(ex.map(piece_row, [(str(folder / f"{p['id']}_0.mid"), p, seconds, window, last) for p in prompts],
                                 chunksize=8)), float)
    if folder.name != 'real':
        np.save(cache, x)
    return x


def summary(x, real):
    """{outcome: mean} + R and its families."""
    k = len(OUTCOMES)
    out = {o: float(np.nanmean(x[:, j])) if np.isfinite(x[:, j]).any() else float('nan') for j, o in enumerate(OUTCOMES)}
    _, fam, r = realness.distances(x[:, k:], real[:, k:], np.nanstd(real[:, k:], 0))
    return dict(out, R=r, families=fam)


def shortfall(s, control):
    """What a setting is past the gates by, summed (0 = inside all of them)."""
    total = 0.0
    for o, slack in GATES.items():
        d = s[o] - control[o]
        total += max(0.0, d - slack) if o in ('runaway', 'loops') else max(0.0, slack - d)
    return total


def objective(s, control):
    return s['R'] + PENALTY * shortfall(s, control)


# --- the additive model -----------------------------------------------------------------------------------------------

TARGETS = ('R', *(o for o in GATES))


def encode(levels):
    """Intercept + one column per level (ridge makes the redundant coding harmless)."""
    return np.array([1.0] + [float(levels[f] == lv) for f in FACTORS for lv in FACTORS[f]])


def fit(X, Y, ridge=1.0):
    pen = np.eye(X.shape[1]) * ridge
    pen[0, 0] = 0.0
    return np.linalg.solve(X.T @ X + pen, X.T @ Y)


def fit_runs(runs):
    """(coefficients, {target: leave-one-out R^2}) from [(levels, summary)]."""
    X = np.stack([encode(lv) for lv, _ in runs])
    Y = np.array([[s[t] for t in TARGETS] for _, s in runs])
    loo = np.stack([X[i] @ fit(np.delete(X, i, 0), np.delete(Y, i, 0)) for i in range(len(X))])
    r2 = 1 - ((Y - loo) ** 2).sum(0) / np.maximum(((Y - Y.mean(0)) ** 2).sum(0), 1e-12)
    return fit(X, Y), dict(zip(TARGETS, r2.tolist()))


def predict(coef, levels):
    return dict(zip(TARGETS, (encode(levels) @ coef).tolist()))


def propose(coef, seen, n, seed=0, pool=40000, apart=2):
    """The n unseen settings with the lowest predicted objective that differ from each other in >= `apart` factors."""
    rng = np.random.default_rng(seed)
    names = list(FACTORS)
    control = predict(coef, CONTROL)
    cands = {}
    for _ in range(pool):
        lv = {f: list(FACTORS[f])[rng.integers(len(FACTORS[f]))] for f in names}
        if key_of(lv) not in seen and key_of(lv) not in cands:
            cands[key_of(lv)] = (objective(predict(coef, lv), control), lv)
    picked = []
    for _, lv in sorted(cands.values(), key=lambda c: c[0]):
        if all(sum(lv[f] != q[f] for f in names) >= apart for q in picked):
            picked.append(lv)
        if len(picked) == n:
            break
    return picked


# --- the stages -------------------------------------------------------------------------------------------------------

def short_prompts(copies):
    from text_eval import PROMPTS
    return [dict(id=f'{name.replace("+", "p").replace("-", "m")}_{c}', caption=t) for name, t in PROMPTS if t
            for c in range(copies)]


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    spare = json.loads((SPARE / 'prompts.json').read_text())['prompts']
    spare = [p for p in spare if not p.get('excluded')]
    n_screen, n_refine, n_final, n_cap, n_all, n_long, copies = (
        (3, 1, 2, 8, 8, 2, 1) if args.smoke else
        (N_SCREEN, N_REFINE, N_FINAL, SCREEN_CAPTIONS, len(spare), LONG_CAPTIONS, SHORT_COPIES))
    base = dict(length_seconds=SECONDS)
    if args.smoke:
        base.update(length_seconds=14.0, max_new_tokens=200)
    runner = Runner(args.checkpoint, args.batch)
    real = rows_of(SPARE / 'real', spare[:n_all], 0)
    screen = dict(ref=rows_of(SPARE / 'real', spare[:n_cap], 0, SCREEN_SECONDS), window=SCREEN_SECONDS,
                  extra={} if args.smoke else dict(length_seconds=SCREEN_SECONDS, max_new_tokens=SCREEN_NOTES))
    state_file = out / 'state.json'
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    deadline = time.time() + args.hours * 3600 if args.hours else None

    job = JobStatus('gen_search_v3', 3 + n_screen + n_refine + 1 + n_final + 9, str(out))

    def save():
        tmp = state_file.with_suffix('.tmp')
        tmp.write_text(json.dumps(state, indent=1))
        tmp.replace(state_file)

    def evaluate(name, levels, prompts, seed=1234, extra=None, ref=None, batch=None, window=SECONDS, last=False):
        opts = {**options(levels), **base, **(extra or {})}
        folder = out / name
        secs = runner.run(folder, prompts, opts, seed, batch)
        x = rows_of(folder, prompts, opts['length_seconds'], window, last)
        s = summary(x, ref if ref is not None else real[:len(prompts)])
        log(f'{name}: {secs:.0f} s | R {s["R"]:.3f} | ' + ' '.join(f'{o} {s[o]:.2f}' for o in OUTCOMES) +
            ' | ' + ', '.join(f'{f} {lv}' for f, lv in levels.items() if lv != CONTROL[f]))
        return dict(name=name, levels=levels, seed=seed, **s)

    def stage(key, jobs):
        """jobs = [(name, levels, prompts, kwargs)]; finished ones are read from the state."""
        have = {r['name']: r for r in state.setdefault(key, [])}
        for name, levels, prompts, kw in jobs:
            if name in have:
                continue
            if deadline and time.time() > deadline:
                raise SystemExit(f'--hours {args.hours:g} reached before {name}: run again to go on')
            state[key].append(evaluate(name, levels, prompts, **kw))
            save()
            job.update(sum(len(state.get(k, [])) for k in ('screen', 'refine', 'confirm', 'stress')), name)
        return state[key]

    caps = spare[:n_cap]
    log(f'stage 1: {n_screen} settings + the control x 3 on {len(caps)} captions')
    if 'design' not in state:
        rows, worst = screen_design(n_screen)
        state.update(design=rows, design_worst_association=worst)
        save()
    controls = [(f'1_control_s{i}', CONTROL, caps, dict(screen, seed=1234 + 100000 * i)) for i in range(3)]
    s1 = stage('screen', controls + [(f'1_d{i:02d}', lv, caps, screen) for i, lv in enumerate(state['design'])])

    if 'proposed' not in state:
        coef, r2 = fit_runs([(r['levels'], r) for r in s1])
        state['fit1'] = r2
        state['proposed'] = propose(coef, {key_of(r['levels']) for r in s1}, n_refine)
        save()
    log(f'stage 2: {len(state["proposed"])} proposed settings; leave-one-out R2 ' +
        ' '.join(f'{k} {v:.2f}' for k, v in state['fit1'].items()))
    s2 = stage('refine', [(f'2_r{i:02d}', lv, caps, screen) for i, lv in enumerate(state['proposed'])])

    if 'finalists' not in state:
        coef, r2 = fit_runs([(r['levels'], r) for r in s1 + s2])
        state['fit2'], state['coef'] = r2, coef.tolist()
        control = predict(coef, CONTROL)
        seen = {key_of(r['levels']): r['levels'] for r in s1 + s2}
        ranked = sorted(seen.values(), key=lambda lv: objective(predict(coef, lv), control))
        state['finalists'] = [lv for lv in ranked if key_of(lv) != key_of(CONTROL)][:n_final]
        save()
    log(f'stage 3: {len(state["finalists"])} finalists + the control on {n_all} captions')
    seed3 = dict(seed=777000)  # new noise: stage 1-2 picked on seed 1234
    s3 = stage('confirm', [('3_control', CONTROL, spare[:n_all], seed3)] +
               [(f'3_f{i}', lv, spare[:n_all], seed3) for i, lv in enumerate(state['finalists'])])

    best = sorted(s3[1:], key=lambda r: objective(r, s3[0]))[:2]
    long_real = rows_of(SPARE / 'real', spare[:n_long], 0, last=True)
    secs = 16.0 if args.smoke else LONG_SECONDS
    jobs = []
    for r in [s3[0], *best]:
        tag = r['name'][2:]
        for block in (2048, 8192):
            jobs.append((f'4_long{block}_{tag}', r['levels'], spare[:n_long],
                         dict(seed=888000, ref=long_real, last=True, batch=args.long_batch, extra=dict(
                             length_seconds=secs, block_size=block, max_new_tokens=200 if args.smoke else 6144))))
        jobs.append((f'4_short_{tag}', r['levels'], short_prompts(copies)[:8 if args.smoke else None], dict(seed=999000, ref=real)))
    log('stage 4: long pieces and short captions')
    stage('stress', jobs)
    log('done')
    report(args)
    job.finish(f'{out}/report.md')


def boot(x, y, real, draws=1000, seed=0):
    """Paired bootstrap over captions of setting x - control y: {outcome or R: (difference, low, high)}."""
    rng, k = np.random.default_rng(seed), len(OUTCOMES)
    sd = np.nanstd(real[:, k:], 0)

    def values(i):
        d = [np.nanmean(x[i, j]) - np.nanmean(y[i, j]) for j in range(k)]
        r = [realness.distances(t[i][:, k:], real[i][:, k:], sd)[2] for t in (x, y)]
        return [*d, r[0] - r[1]]
    all_, n = np.arange(len(x)), len(x)
    point = values(all_)
    per = np.array([values(rng.integers(0, n, n)) for _ in range(draws)])
    per = per - per.mean(0) + point
    lo, hi = np.percentile(per, [2.5, 97.5], axis=0)
    return {o: (float(point[j]), float(lo[j]), float(hi[j])) for j, o in enumerate((*OUTCOMES, 'R'))}


def report(args):
    out = Path(args.out)
    state = json.loads((out / 'state.json').read_text())
    spare = [p for p in json.loads((SPARE / 'prompts.json').read_text())['prompts'] if not p.get('excluded')]
    cols = ('R', *OUTCOMES)
    head = '| setting | ' + ' | '.join(cols) + ' | changed from the preset |\n' + '|---' * (len(cols) + 2) + '|'
    changed = lambda lv: ', '.join(f'{f} {v}' for f, v in lv.items() if v != CONTROL[f]) or '-'  # noqa: E731
    line = lambda r: f"| {r['name']} | " + ' | '.join(f'{r[c]:.3f}' for c in cols) + f" | {changed(r['levels'])} |"  # noqa: E731
    text = ['# V3 decoding search', '', __doc__.split('Objective: ')[1].strip(), '']
    s3 = state.get('confirm', [])
    if len(s3) > 1:
        n = len(np.load(out / s3[0]['name'] / 'rows.npy'))
        real = rows_of(SPARE / 'real', spare[:n], 0)
        control = np.load(out / s3[0]['name'] / 'rows.npy')
        r_real = {o: float(np.nanmean(real[:, j])) for j, o in enumerate(OUTCOMES)}
        text += [f'## Stage 3: {n} captions', '', head,
                 '| real files | 0 | ' + ' | '.join(f'{r_real[o]:.3f}' if o != 'length' else '-' for o in OUTCOMES) + ' | |']
        text += [line(r) for r in s3] + ['', '| setting - control | ' + ' | '.join(cols) + ' | gates |',
                                         '|---' * (len(cols) + 2) + '|']
        passed = []
        for r in s3[1:]:
            d = boot(np.load(out / r['name'] / 'rows.npy'), control, real, args.draws)
            miss = shortfall(r, s3[0])
            text.append(f"| {r['name']} | " + ' | '.join(f'{d[c][0]:+.3f} ({d[c][1]:+.3f} to {d[c][2]:+.3f})' for c in cols)
                        + f" | {'pass' if miss == 0 else f'miss by {miss:.3f}'} |")
            if miss == 0 and d['R'][2] < 0:
                passed.append(r)
        win = min(passed, key=lambda r: r['R']) if passed else None
        text += ['', '**Winner rule** (inside every gate, R below the control with the whole 95% interval, lowest R): ' +
                 (f"{win['name']}: {changed(win['levels'])}" if win else 'nobody, the current preset stays') +
                 '. Stage 4 can still veto it, the ear decides.', '']
        state['winner'] = win and win['name']
    if state.get('stress'):
        text += ['## Stage 4: 180-s pieces by context length, short captions (their R is against the MidiCaps files: '
                 'compare it only between settings)', '', head, *map(line, state['stress']), '']
    if 'coef' in state:
        coef = np.array(state['coef'])
        text += ['## What each knob does (additive model over stages 1 + 2, change against the preset\'s level)', '',
                 'Leave-one-out R2: ' + ', '.join(f'{k} {v:.2f}' for k, v in state['fit2'].items()), '',
                 '| factor | level | ' + ' | '.join(TARGETS) + ' |', '|---' * (len(TARGETS) + 2) + '|']
        base = predict(coef, CONTROL)
        for f in FACTORS:
            for lv in list(FACTORS[f])[1:]:
                p = predict(coef, dict(CONTROL, **{f: lv}))
                text.append(f'| {f} | {CONTROL[f]} -> {lv} | ' + ' | '.join(f'{p[t] - base[t]:+.3f}' for t in TARGETS) + ' |')
        text.append('')
    text += ['## Stages 1 and 2', '', head, *map(line, sorted(state.get('screen', []) + state.get('refine', []),
                                                              key=lambda r: r['R']))]
    (out / 'report.md').write_text('\n'.join(text) + '\n')
    (out / 'state.json').write_text(json.dumps(state, indent=1))
    print('\n'.join(text[:40]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['run', 'report'])
    p.add_argument('--out', required=True)
    p.add_argument('--checkpoint', default=CHECKPOINT)
    p.add_argument('--batch', type=int, default=8, help='captions per batch (guidance doubles the rows: 8 GB = 8)')
    p.add_argument('--long-batch', type=int, default=3, help='captions per batch of the 180-s pieces')
    p.add_argument('--hours', type=float, default=0.0, help='stop before the next setting after this long (0 = never)')
    p.add_argument('--draws', type=int, default=1000)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    (run if args.cmd == 'run' else report)(args)


if __name__ == '__main__':
    main()
