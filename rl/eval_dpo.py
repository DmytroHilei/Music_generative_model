# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Drift eval of a policy on held-out openings (an eval pair directory from real_cont_pairs.py; only its openings and
real continuations are used). Per opening the policy continues --cont-notes notes at --temperature (plain sampling,
same options as the pair builder), then, per note:

    ent_own / ent_real   policy entropy along its own continuation / along the real one (drift = ent_own - ent_real;
                         the aim is real's level, not lower: lower = repetition)
    nll_real             held-out NLL of the real continuation (must not rise much)
    kl                   log p_policy - log p_ref on the policy's own samples (Monte Carlo KL to the reference)
    rep_own / rep_real   share of notes closing a 16-note (pitch, onset step) n-gram that already occurred
    nps_own / nps_real   notes per second; early_eos: share of samples ending before --cont-notes

    PYTHONPATH=.:logs/gen_search/textpkgs .venv-cuda/bin/python rl/eval_dpo.py --model <ckpt dir | hub name> \
        --pairs <eval pair dir> --out <dir>

Writes <out>/eval.json (means), <out>/eval_rows.jsonl, <out>/midi/<i>.mid (opening + own continuation, private).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from musicar.data.features import DT  # noqa: E402
from rl.common import load_pairs, score_rows  # noqa: E402

NGRAM = 16


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model', required=True)
    p.add_argument('--ref', default='musicar-L-caption')
    p.add_argument('--pairs', required=True)
    p.add_argument('--n', type=int, default=200)
    p.add_argument('--cont-notes', type=int, default=512)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--out', required=True)
    return p.parse_args()


def rep_share(rows, first):
    """Share of notes from `first` on that close a NGRAM-note (pitch, delta) n-gram seen earlier in the row."""
    keys = [tuple(r) for r in rows[:, [0, 3]].tolist()]
    seen, hits = set(), 0
    for j in range(NGRAM, len(keys) + 1):
        g = tuple(keys[j - NGRAM:j])
        if j - 1 >= first and g in seen:
            hits += 1
        seen.add(g)
    return hits / max(1, len(keys) - first)


def nps(cont):
    secs = cont[:, 3].sum() * DT
    return len(cont) / secs if secs > 0 else float('nan')


def main():
    args = parse_args()
    out = Path(args.out)
    (out / 'midi').mkdir(parents=True, exist_ok=True)
    from musicar.generation import piece as P
    from musicar.hub import resolve
    gen = P.Generator(resolve(args.model) if not Path(args.model).exists() else args.model)
    ref = None if args.ref == args.model else P.load_model(resolve(args.ref), gen.device, gen.dtype)[0]
    z = load_pairs(args.pairs)
    n = min(args.n, len(z['bos']))
    dev = gen.device

    def opening(i):
        return z['prompt_tokens'][z['offsets'][i]:z['offsets'][i + 1]]

    def loader(i):  # mid-piece openings get a dummy note in front and --prompt-start 1, so no BOS goes in front
        o = opening(i)
        if not z['bos'][i]:
            o = np.concatenate([o[:1], o])
        return lambda: (o[:, :4].copy(), o[:, 4].copy())

    pieces = [(f'eval #{i}', loader(i)) for i in range(n)]
    P.val_pieces = lambda *a, **k: pieces
    rows_out = []
    for i in range(n):
        o = opening(i)
        N = len(o)
        res = gen.run(P.settings([], val_prompt='combined', val_index=i, prompt_start=0 if z['bos'][i] else 1,
                                 prompt_notes=N, max_new_tokens=args.cont_notes, keep_prompt=True, num_samples=1,
                                 seed=args.seed + i, temperature=args.temperature,
                                 sample_instruments=bool(gen.config.n_programs), cond_instruments='none'))[0]
        t = np.array(res.tokens, np.int64).T
        if len(t) < N or not np.array_equal(np.delete(t[:N], 2, 1), np.delete(o, 2, 1)):
            print(f'#{i}: prompt mismatch, skipped')
            continue
        own = t[N:N + args.cont_notes]
        real = z['chosen'][i][:int(z['chosen_len'][i])][:args.cont_notes]
        L = N + max(len(own), len(real))
        rows = np.zeros((2, L, 5), np.int64)
        rows[0, :N + len(own)] = t[:N + len(own)]
        rows[1, :N + len(real)] = np.concatenate([o, real])
        rows_t = torch.from_numpy(rows).to(dev)
        lens = [N + len(own), N + len(real)]
        with torch.no_grad():
            s = score_rows(gen.model, rows_t, lens, N, bool(z['bos'][i]), entropy=True)
            kl = float('nan')
            if ref is not None and len(own):
                r = score_rows(ref, rows_t[:1], lens[:1], N, bool(z['bos'][i]))
                kl = ((s['logp'][0] - r['logp'][0]) / s['n'][0]).item()
        nn = s['n'].clamp(min=1)
        rec = dict(i=i, n_own=len(own), early_eos=len(own) < args.cont_notes,
                   ent_own=(s['ent'][0] / nn[0]).item(), ent_real=(s['ent'][1] / nn[1]).item(),
                   lp_own=(s['logp'][0] / nn[0]).item(), nll_real=-(s['logp'][1] / nn[1]).item(), kl=kl,
                   rep_own=rep_share(rows[0, :lens[0]], N), rep_real=rep_share(rows[1, :lens[1]], N),
                   nps_own=nps(own) if len(own) else float('nan'), nps_real=nps(real))
        rows_out.append(rec)
        res.midi().write(str(out / 'midi' / f'{i:04d}.mid'))
        print(json.dumps(rec), flush=True)
    keys = [k for k in rows_out[0] if k not in ('i',)]
    summary = {k: float(np.nanmean([r[k] for r in rows_out])) for k in keys}
    summary['drift'] = summary['ent_own'] - summary['ent_real']
    summary['n'] = len(rows_out)
    summary['model'] = args.model
    (out / 'eval.json').write_text(json.dumps(summary, indent=1))
    with open(out / 'eval_rows.jsonl', 'w') as f:
        for r in rows_out:
            f.write(json.dumps(r) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
