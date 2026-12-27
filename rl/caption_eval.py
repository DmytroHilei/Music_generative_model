# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Caption-following check of a policy: one piece per held-out caption (eval.jsonl rows with a caption) in two settings,
scored by generation's caption checks (piece.rank: caption match, runaway share, copies, notes / s):
  plain       T 1.0, no hard instrument mask, up to --max-notes notes (what DPO trains on)
  caption_v2  the shipped preset (guidance, DRY, steering, hard mask) at length_seconds 30 (what users get)

    PYTHONPATH=.:logs/gen_search/textpkgs .venv-cuda/bin/python rl/caption_eval.py --model <ckpt> \
        --captions <eval.jsonl> --out <dir>

Writes <out>/caption_eval.json (means per setting) and caption_rows.jsonl.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--captions', required=True)
    p.add_argument('--n', type=int, default=100)
    p.add_argument('--max-notes', type=int, default=512)
    p.add_argument('--seed', type=int, default=777)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from musicar.generation.piece import Generator, settings
    from musicar.hub import resolve
    gen = Generator(resolve(a.model))
    caps = [r['caption'] for r in map(json.loads, open(a.captions)) if r.get('caption')][:a.n]
    multi = bool(gen.config.n_programs)
    modes = {'plain': ([], dict(temperature=1.0, loose_instruments=True, max_new_tokens=a.max_notes,
                                sample_instruments=multi, cond_instruments='none')),
             'caption_v2': (['caption_v2'], dict(length_seconds=30.0, max_new_tokens=1024))}
    rows = []
    for k, cap in enumerate(caps):
        for mode, (preset, opts) in modes.items():
            piece = gen.run(settings(preset, text=cap, num_samples=1, seed=a.seed + k, **opts))[0]
            s = piece.score
            rows.append(dict(i=k, mode=mode, match=s['match'], score=s['score'], runaway=s['runaway'],
                             copies=s['copies'], nps=s['nps'], notes=piece.new_notes, eos=piece.eos))
        print(k, json.dumps(rows[-2:]), flush=True)
    summary = {}
    for mode in modes:
        sel = [r for r in rows if r['mode'] == mode]
        summary[mode] = {key: float(np.mean([r[key] for r in sel])) for key in
                         ('match', 'score', 'runaway', 'copies', 'nps', 'notes', 'eos')}
    summary['model'] = a.model
    summary['n'] = len(caps)
    (out / 'caption_eval.json').write_text(json.dumps(summary, indent=1))
    with open(out / 'caption_rows.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
