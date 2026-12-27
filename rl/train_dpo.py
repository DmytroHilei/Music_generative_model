# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
DPO on preference pairs (rl/real_cont_pairs.py, rl/caption_pairs.py), per-note normalized, with an NLL term on the
chosen side (RPO, Pang et al. 2024):

    d_c = (logp_policy(chosen) - logp_ref(chosen)) / n_chosen      (nats per note, all heads summed)
    d_r = (logp_policy(rejected) - logp_ref(rejected)) / n_rejected
    loss = -logsigmoid(beta * (d_c - d_r)) - alpha * logp_policy(chosen) / n_chosen

Per-note normalization keeps beta independent of the continuation length (beta here ~ summed-DPO beta x notes).
The reference log-probs are recomputed by this script with the initial weights, in the training precision, and
cached next to the pairs (ref_<model>.npz): the builder's bf16 numbers differ by ~0.01 nats / note, which at
beta 50 would be a fake margin at step 0.

A trailing EOS row is not scored (drop_eos; --keep-eos = old behaviour): real continuations never end inside the
window, so EOS only ever sits on the rejected side and DPO would learn "never end". Most of those EOS are also a
window artifact, not a musical choice: the caption phase's end windows (boundary_end) put EOS at row 512 of a block
of 512, and mid-piece openings end there (1,202 of 3,995 self-play pairs, 2026-12-21). The notes before it stay.

    PYTHONPATH=.:logs/gen_search/textpkgs .venv-cuda/bin/python rl/train_dpo.py --init musicar-L-caption \
        --pairs <dir>[:n],<dir>[:n] --beta 10 --lr 2e-6 --out checkpoints/dpo/<arm>

Held-out pairs: --holdout of each directory's prompts (by piece name), never trained on; evaluated at the start, every
--eval-every steps and at the end (pair accuracy, d_c, d_r, NLL / note of chosen). Writes <out>/model_bf16.pt
(loadable as a checkpoint dir by musicar / generate.py), <out>/log.jsonl, <out>/args.json.
"""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from musicar.data.loader import EOS_PITCH  # noqa: E402
from musicar.hub import resolve  # noqa: E402
from musicar.model.checkpoint import bf16_cpu_state, load_model, read_checkpoint, save_atomic  # noqa: E402
from rl.common import caption_states, load_pairs, pair_rows, score_rows  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--init', default='musicar-L-caption', help='policy start = reference')
    p.add_argument('--pairs', required=True, help='comma list of DIR or DIR:N (first N training pairs of DIR)')
    p.add_argument('--holdout', type=float, default=0.05, help='share of prompts per directory held out')
    p.add_argument('--beta', type=float, default=10.0, help='per-note beta')
    p.add_argument('--alpha', type=float, default=1.0, help='weight of the chosen NLL (nats / note)')
    p.add_argument('--lr', type=float, default=2e-6)
    p.add_argument('--warmup', type=float, default=0.1, help='share of steps')
    p.add_argument('--batch', type=int, default=32, help='pairs per optimizer step')
    p.add_argument('--epochs', type=float, default=1.0)
    p.add_argument('--clip', type=float, default=1.0)
    p.add_argument('--eval-every', type=int, default=50)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--keep-eos', action='store_true', help='score the EOS row that ends an early-ending side')
    p.add_argument('--no-save', action='store_true', help='metrics only (sweep arms that lose)')
    p.add_argument('--out', required=True)
    return p.parse_args()


def held_out(name, share):
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16) / 16 ** 8 < share


def drop_eos(z):
    """Shorten every side that ends in an EOS row by that row, in place; returns {side: sides shortened}."""
    cut = {}
    for side in ('chosen', 'rejected'):
        n = np.asarray(z[f'{side}_len']).astype(np.int64)
        last = z[side][np.arange(len(n)), np.maximum(n - 1, 0), 0]
        ends = (n > 1) & (last == EOS_PITCH)
        z[f'{side}_len'] = n - ends
        cut[side] = int(ends.sum())
    return cut


def ref_logps(model, z, d, tag, ctx, states):
    """(logp chosen, logp rejected) per pair under the initial weights, cached in d/ref_<tag>.npz."""
    f = Path(d) / f'ref_{tag}.npz'
    if f.exists():
        c = np.load(f)
        if len(c['chosen']) == len(z['bos']):
            return c['chosen'], c['rejected']
    dev = next(model.parameters()).device
    out = np.zeros((len(z['bos']), 2))
    with torch.no_grad(), ctx:
        for i in range(len(z['bos'])):
            rows, lens, first = pair_rows(z, i, dev)
            out[i] = score_rows(model, rows, lens, first, bool(z['bos'][i]), text_of(z, i, states, dev))['logp'].cpu()
    np.savez(f, chosen=out[:, 0], rejected=out[:, 1])
    return out[:, 0], out[:, 1]


def text_of(z, i, states, dev):
    cap = str(z['caption'][i])
    return states[cap].to(dev)[None].expand(2, -1, -1) if cap else None


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'args.json').write_text(json.dumps(vars(args), indent=1))
    dev = 'cuda'
    ckpt = resolve(args.init)
    model, _ = load_model(ckpt, dev, torch.float32)
    model.act_ckpt = -1
    ctx = torch.autocast('cuda', dtype=torch.bfloat16)
    tag = hashlib.md5(str(ckpt).encode()).hexdigest()[:8] + ('' if args.keep_eos else '_noeos')  # own ref cache

    # pairs: (set index, pair index, train?)
    sets, items = [], []
    for spec in args.pairs.split(','):
        d, _, n = spec.partition(':')
        z = load_pairs(d)
        if not args.keep_eos:
            cut = drop_eos(z)
            print(f"{d}: EOS row dropped from {cut['chosen']} chosen, {cut['rejected']} rejected sides")
        sets.append((d, z))
    states = caption_states(model, [c for _, z in sets for c in z['caption']], dev)
    for k, (d, z) in enumerate(sets):
        rc, rr = ref_logps(model, z, d, tag, ctx, states)
        z['ref_c'], z['ref_r'] = rc, rr
        n = args.pairs.split(',')[k].partition(':')[2]
        train = [i for i in range(len(rc)) if not held_out(z['meta'][i].get('name', str(i)), args.holdout)]
        test = [i for i in range(len(rc)) if held_out(z['meta'][i].get('name', str(i)), args.holdout)]
        train = train[:int(n)] if n else train
        items += [(k, i, True) for i in train] + [(k, i, False) for i in test]
        print(f'{d}: {len(train)} train pairs, {len(test)} held out, {sum(bool(c) for c in z["caption"])} captioned')
    train = [(k, i) for k, i, t in items if t]
    test = [(k, i) for k, i, t in items if not t]

    from musicar.training.optim import build_adamw8bit
    opt = build_adamw8bit(model, 0.0, args.lr, (0.9, 0.95))
    steps = max(1, math.ceil(len(train) * args.epochs / args.batch))
    warm = max(1, int(steps * args.warmup))
    log = open(out / 'log.jsonl', 'a')

    def pair_terms(k, i):
        z = sets[k][1]
        rows, lens, first = pair_rows(z, i, dev)
        with ctx:
            s = score_rows(model, rows, lens, first, bool(z['bos'][i]), text_of(z, i, states, dev))
        pc, pr = s['logp'][0] / s['n'][0], s['logp'][1] / s['n'][1]
        dc = pc - float(z['ref_c'][i]) / s['n'][0].item()
        dr = pr - float(z['ref_r'][i]) / s['n'][1].item()
        loss = -F.logsigmoid(args.beta * (dc - dr)) - args.alpha * pc
        return loss, dict(margin=(dc - dr).item(), dc=dc.item(), dr=dr.item(), nll=-pc.item())

    def evaluate(step):
        model.eval()
        rec = []
        with torch.no_grad():
            for k, i in test:
                _, m = pair_terms(k, i)
                rec.append(m | dict(set=k))
        model.train()
        r = dict(step=step, kind='eval', n=len(rec), acc=float(np.mean([m['margin'] > 0 for m in rec])),
                 **{key: float(np.mean([m[key] for m in rec])) for key in ('margin', 'dc', 'dr', 'nll')})
        for k in range(len(sets)):
            sel = [m for m in rec if m['set'] == k]
            if sel:
                r[f'acc_{k}'] = float(np.mean([m['margin'] > 0 for m in sel]))
                r[f'dc_{k}'] = float(np.mean([m['dc'] for m in sel]))
        print(json.dumps(r), flush=True)
        log.write(json.dumps(r) + '\n')
        log.flush()
        return r

    evaluate(0)
    model.train()
    order = []
    while len(order) < steps * args.batch:
        order += random.sample(train, len(train))
    t0 = time.time()
    for step in range(1, steps + 1):
        lr = args.lr * min(step / warm, max(0.0, (steps - step) / max(1, steps - warm)))
        for g in opt.param_groups:  # torchao keeps lr as a tensor
            g['lr'].fill_(lr * g.get('lr_mult', 1.0)) if torch.is_tensor(g['lr']) else g.update(lr=lr * g.get('lr_mult', 1.0))
        rec = []
        for k, i in order[(step - 1) * args.batch:step * args.batch]:
            loss, m = pair_terms(k, i)
            (loss / args.batch).backward()
            rec.append(m | dict(loss=loss.item()))
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        r = dict(step=step, kind='train', lr=lr, grad_norm=gn, s=round(time.time() - t0),
                 acc=float(np.mean([m['margin'] > 0 for m in rec])),
                 **{key: float(np.mean([m[key] for m in rec])) for key in ('loss', 'margin', 'dc', 'dr', 'nll')})
        log.write(json.dumps(r) + '\n')
        if step % 10 == 0 or step == 1:
            print(json.dumps(r), flush=True)
        if step % args.eval_every == 0 and step != steps:
            evaluate(step)
    evaluate(steps)
    if not args.no_save:
        ck = read_checkpoint(ckpt)
        save_atomic(dict(model=bf16_cpu_state(model), model_args=ck['model_args'], iter_num=steps,
                         text_encoder_state=getattr(model, 'text_encoder_state', None), dpo=vars(args)),
                    str(out / 'model_bf16.pt'))
        print(f'saved {out / "model_bf16.pt"}')


if __name__ == '__main__':
    main()
