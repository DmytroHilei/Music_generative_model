# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Paired comparison of caption-model builds on the first 500 MidiCaps test captions (495 scored), the rules of
cloud/campaigns/v3_nohaiku/README.md applied. Each system is a folder of <prompt id>_0.mid from
`head2head.py ours --task midicaps` (raw f1 preset for the rules).

    python bench/models/v3_pair.py --system nh_pfinh=DIR --system nh_pfinhl=DIR --system haiku_pfinh=DIR \
        --rule ending:nh_pfinhl:nh_pfinh --rule haiku:nh_pfinh:haiku_pfinh --out results/v3_release/pair.md

Rules (fixed before the run):
  ending  B replaces A only if named or match rises by more than 0.03 (paired mean) and no score falls by more than
          key 0.05 / named 0.03 / exact 0.03 / match 0.03 (the long-context condition is read separately).
  haiku   the build without Haiku captions may not fall below the Haiku build by more than those limits.
Scores: key = exact tonic and mode (CK), exact = exact named instruments played (recall), named = caption_match's
instrument checks, match = caption_match's total; also tempo bin (TB), family recall, notes per second, runaway.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval' / 'compare')]
import h2h_midicaps as H  # noqa: E402
from musicar.generation.caption_match import match, note_attributes, parse_caption  # noqa: E402

KEYS = ('key', 'exact', 'named', 'match', 'tempo', 'family', 'nps', 'runaway')
LIMITS = dict(key=0.05, named=0.03, exact=0.03, match=0.03)


def one(job):
    path, p = job
    r = H.read_midi(path) if path.exists() else None
    x = H.file_row(*r, p) if r is not None else None
    if x is None:
        return [np.nan] * len(KEYS)
    tok, prog = H.first_seconds(*r)
    inst = match(parse_caption(p['caption']), note_attributes(tok, prog), categories=True)[2].get('instruments', {})
    return [x['ck'], x['recall'], np.mean(list(inst.values())) if inst else np.nan, x['match'], x['tb'], x['family'],
            x['nps'], x['runaway']]


def paired(a, b, draws=3000, seed=0):
    """{score: (mean a - b, 2.5%, 97.5%)} over songs, bootstrap."""
    d = a - b
    idx = np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))
    m = np.stack([np.nanmean(d[i], 0) for i in idx])
    return {k: (float(np.nanmean(d[:, j])), float(np.percentile(m[:, j], 2.5)), float(np.percentile(m[:, j], 97.5)))
            for j, k in enumerate(KEYS)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--system', action='append', required=True, help='name=folder of <id>_0.mid files')
    ap.add_argument('--rule', action='append', default=[], help='ending:B:A or haiku:NEW:OLD')
    ap.add_argument('--prompts', default=str(ROOT / 'results' / 'head2head' / 'midicaps' / 'prompts.json'))
    ap.add_argument('--first', type=int, default=500)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    prompts = [p for p in json.loads(Path(a.prompts).read_text())['prompts'][:a.first] if not p.get('excluded')]
    systems = dict(s.split('=', 1) for s in a.system)
    real = Path(a.prompts).parent / 'real'
    if real.is_dir():
        systems.setdefault('real', str(real))
    X, lines = {}, [f'# Paired comparison, {len(prompts)} MidiCaps test captions', '',
                    '| system | files | ' + ' | '.join(KEYS) + ' |', '|---' * (len(KEYS) + 2) + '|']
    with ProcessPoolExecutor(6) as ex:
        for name, folder in systems.items():
            jobs = [(Path(folder) / f"{p['id']}_0.mid", p) for p in prompts]
            X[name] = np.array(list(ex.map(one, jobs, chunksize=16)), float)
            n = int((~np.isnan(X[name][:, 0])).sum())
            lines.append(f'| {name} | {n} | ' + ' | '.join(f'{v:.3f}' for v in np.nanmean(X[name], 0)) + ' |')
    verdicts = []
    for r in a.rule:
        kind, new, old = r.split(':')
        d = paired(X[new], X[old])
        lines += ['', f'## {new} - {old} ({kind} rule)', '', '| score | difference | 95% |', '|---|---|---|']
        lines += [f'| {k} | {v[0]:+.3f} | {v[1]:+.3f} to {v[2]:+.3f} |' for k, v in d.items()]
        falls = [f'{k} {d[k][0]:+.3f}' for k, lim in LIMITS.items() if d[k][0] < -lim]
        if kind == 'ending':
            rises = [f'{k} {d[k][0]:+.3f}' for k in ('named', 'match') if d[k][0] > 0.03]
            ok = bool(rises) and not falls
            why = f"rises {', '.join(rises) or 'none over 0.03'}; falls {', '.join(falls) or 'none past the limits'}"
            verdicts.append(f'ending rule: {new} {"REPLACES" if ok else "does not replace"} {old} ({why}); '
                            'check the 4,096-8,192-note loss as well')
        else:
            verdicts.append(f"haiku rule: {new} {'PASSES' if not falls else 'FAILS'} against {old} "
                            f"(falls past the limits: {', '.join(falls) or 'none'})")
    lines += [''] + [f'- {v}' for v in verdicts]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
