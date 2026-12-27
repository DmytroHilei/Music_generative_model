# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Caption-check preference pairs: per caption the model writes --samples pieces from scratch (plain sampling at
--temperature, no hard instrument mask, so they are its own samples); each is scored by generation's caption checks
(piece.rank: caption match - runaway share - copies beyond COPY_FREE). chosen = best, rejected = worst, kept when the
score gap is at least --min-gap and both have --min-notes notes. Both sides are cut to --cont-notes. A control signal
(the checks are facts: instruments, tempo, key, density, length), not a taste signal.

    PYTHONPATH=.:logs/gen_search/textpkgs .venv-cuda/bin/python rl/caption_pairs.py --captions <jsonl> --out <dir>

--captions: jsonl with a 'caption' field (+ 'name' for the held-out split; default: the caption's hash). Output: the
pairs.npz / pairs.jsonl format of real_cont_pairs.py with empty openings (bos 1), chosen_len / rejected_len and
caption; ref log-probs are left to train_dpo.py (NaN here).
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model', default='musicar-L-caption')
    p.add_argument('--captions', required=True)
    p.add_argument('--n', type=int, default=500)
    p.add_argument('--samples', type=int, default=4)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--cont-notes', type=int, default=512)
    p.add_argument('--min-notes', type=int, default=128)
    p.add_argument('--min-gap', type=float, default=0.15)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from musicar.generation.piece import Generator, settings
    from musicar.hub import resolve
    gen = Generator(resolve(args.model))
    rows = [json.loads(line) for line in open(args.captions)]
    rows = [r for r in rows if r.get('caption')]
    rng.shuffle(rows)
    M = args.cont_notes
    chosen, rejected, lc, lr, caps, meta = [], [], [], [], [], []
    stats = dict(captions=0, short=0, small_gap=0)
    for r in rows[:args.n]:
        stats['captions'] += 1
        seed = rng.randrange(2 ** 31)
        pieces = gen.run(settings([], text=r['caption'], num_samples=args.samples, max_new_tokens=M, seed=seed,
                                  temperature=args.temperature, loose_instruments=True,
                                  sample_instruments=bool(gen.config.n_programs), cond_instruments='none'))
        pieces = [p for p in pieces if p.new_notes >= args.min_notes]
        if len(pieces) < 2:
            stats['short'] += 1
            continue
        pieces.sort(key=lambda p: -p.score['score'])
        best, worst = pieces[0], pieces[-1]
        if best.score['score'] - worst.score['score'] < args.min_gap:
            stats['small_gap'] += 1
            continue
        for side, p, lens in ((chosen, best, lc), (rejected, worst, lr)):
            t = np.array(p.tokens, np.int64).T[:M]
            pad = np.zeros((M, 5), np.int64)
            pad[:len(t)] = t
            side.append(pad)
            lens.append(len(t))
        caps.append(r['caption'])
        meta.append(dict(source='caption_check', name=r.get('name') or hashlib.md5(r['caption'].encode()).hexdigest(),
                         seed=seed, score_chosen=best.score['score'], score_rejected=worst.score['score'],
                         match_chosen=best.score['match'], match_rejected=worst.score['match']))
        print(f"{len(chosen)} pairs | {best.score['score']:.2f} vs {worst.score['score']:.2f} | {r['caption'][:70]}",
              flush=True)
    P = len(chosen)
    nan = np.full(P, np.nan)
    np.savez_compressed(out / 'pairs.npz', offsets=np.zeros(P + 1, np.int64), prompt_tokens=np.zeros((0, 5), np.int64),
                        chosen=np.stack(chosen), rejected=np.stack(rejected), chosen_len=np.array(lc),
                        rejected_len=np.array(lr), bos=np.ones(P, bool), caption=np.array(caps), ref_chosen=nan,
                        ref_rejected=nan, prompt_notes=0, cont_notes=M)
    with open(out / 'pairs.jsonl', 'w') as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + '\n')
    gaps = [m['score_chosen'] - m['score_rejected'] for m in meta]
    lines = [f'# Caption-check pairs: {out.name}', '', f'model {args.model}, {args.samples} samples per caption at '
             f'T {args.temperature}, up to {M} notes, min gap {args.min_gap}', '',
             f'{P} pairs; ' + ', '.join(f'{k} {v}' for k, v in stats.items()),
             f'score chosen {np.mean([m["score_chosen"] for m in meta]):.2f}, rejected '
             f'{np.mean([m["score_rejected"] for m in meta]):.2f}, gap {np.mean(gaps):.2f}' if P else '']
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
