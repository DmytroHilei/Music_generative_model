# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Switch a caption model to another text encoder without losing its caption reading (2026-12-09, the encoder
comparison of the F1 caption phase): fresh text adapters for the new encoder's states (text_prefix, and
section_prefix with section captions) are trained to give the vectors the old adapters give on the old encoder's
states, for the same captions, so the trunk gets the prefix it learned to read from step 0. The trunk is not used
(only the adapters and both encoders run). A fresh adapter on a trained trunk is what the 2026-10-25 pilots saw the
trunk learn to ignore (context/archive/caption_450m_2026-10-25.md); this starts the new encoder where LaBSE was.

Captions come from the training data of the given configs (train.py defaults + config files, the same loader with
caption / section dropout 0 and no transposition), file captions and section captions in their training mix, EN + UK.
Writes a checkpoint for train.py --init_ckpt: the input's weights with the new adapters, model_args text_encoder /
text_dim set to the new encoder (train.py asserts the config's text_encoder matches).

    python tools/text/adapter_distill.py --init checkpoints/f1/model_bf16.pt --encoder clamp3 \
        --out checkpoints/f1_clamp3/model_bf16.pt config/f1/f1.py config/f1/f1_cap.py
    python tools/text/adapter_distill.py --init checkpoints/f1/model_bf16.pt --encoder Qwen/Qwen3-Embedding-0.6B \
        --out checkpoints/f1_qwen3e/model_bf16.pt config/f1/f1.py config/f1/f1_cap.py
"""

import argparse
import ast
import math
import os
import sys
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from musicar.data.loader import NoteWindowDataset, collate_windows  # noqa: E402
from musicar.model.checkpoint import save_atomic, strip_compile_prefix, torch_load  # noqa: E402
from musicar.model.gpt import TextPrefix  # noqa: E402
from musicar.text.encoder import TextEncoder, encoder_name, text_dim_of  # noqa: E402


def train_settings(configs):
    """train.py's defaults (its source up to the config_keys line) with the config files on top, as a dict."""
    src = (ROOT / 'train.py').read_text()
    start = src.index('# I/O\n')
    end = src.index('config_keys = ')
    env = {"torch": torch, "os": os}
    exec(src[start:end], env)
    for c in configs:
        exec((ROOT / c).read_text(), env)
    return env


def adapters(state, prefix):
    """{name: tensor} of one adapter (e.g. 'transformer.text_prefix.') from a state dict."""
    return {k[len(prefix):]: v.float() for k, v in state.items() if k.startswith(prefix)}


def build_prefix(dim, n_embd, k, n_head):
    return TextPrefix(dim, n_embd, k, n_head=max(h for h in range(1, n_head + 1) if dim % h == 0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('configs', nargs='+', help='train.py config files (the run the new checkpoint starts)')
    p.add_argument('--init', required=True, help='checkpoint read with its own encoder (MusicConfig.text_encoder)')
    p.add_argument('--encoder', required=True, help="new encoder: 'clamp3', a Hugging Face name, ...")
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=2000)
    p.add_argument('--batch', type=int, default=64, help='windows per step (each: a file caption + its sections)')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                   help='a train.py setting on top of the configs (Python literal or string), e.g. --set num_workers=2')
    args = p.parse_args()
    torch.manual_seed(args.seed)
    dev = args.device
    S = train_settings(args.configs)
    for kv in args.set:
        k, v = kv.split('=', 1)
        try:
            S[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            S[k] = v

    ck = torch_load(args.init)
    state = strip_compile_prefix(ck['model'])
    margs = dict(ck['model_args'])
    old_name = encoder_name(argparse.Namespace(**margs))
    assert margs.get('text_prefix'), f'{args.init}: not a T2 caption model'
    sections = bool(margs.get('section_len'))
    n_embd, n_head = margs['n_embd'], margs['n_head']
    new_dim = text_dim_of(args.encoder)
    print(f'{args.init}: {old_name} ({margs["text_dim"]}) -> {args.encoder} ({new_dim}), '
          f'adapters: text_prefix {margs["text_prefix"]}' + (f', section_prefix {margs["section_slots"]}' if sections else ''))

    names = ['text_prefix'] + (['section_prefix'] if sections else [])
    slots = {'text_prefix': margs['text_prefix'], 'section_prefix': margs.get('section_slots', 4)}
    teacher, student = {}, {}
    for n in names:
        t = build_prefix(margs['text_dim'], n_embd, slots[n], n_head)
        t.load_state_dict(adapters(state, f'transformer.{n}.'))
        teacher[n] = t.to(dev).eval().requires_grad_(False)
        s = build_prefix(new_dim, n_embd, slots[n], n_head)
        with torch.no_grad():  # the output side keeps the trunk's scale: the old gate and null vectors
            s.gate.copy_(t.gate)
            s.null.copy_(t.null)
        student[n] = s.to(dev).train()
    params = [q for n in names for q in student[n].parameters() if q is not student[n].null]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    old_enc = TextEncoder(old_name, device=dev, dtype=torch.bfloat16 if dev.startswith('cuda') else torch.float32)
    old_enc.load_trained(ck.get('text_encoder_state'))  # the init's own trained encoder layers, if any
    new_enc = TextEncoder(args.encoder, device=dev, dtype=torch.bfloat16 if dev.startswith('cuda') else torch.float32)

    sec_len = S['section_max_length']
    ds = NoteWindowDataset(
        S['csv_path'], split='train', block_size=S['block_size'], augment=True, root_dir=S['root_dir'],
        cache_dir=S['cache_dir'], special_tokens=S['special_tokens'], programs=margs.get('n_programs', 0) > 0,
        pad_short=S['pad_short'], min_notes=S['min_notes'], captions=S['captions'], caption_uk=S['caption_uk'],
        section_len=margs.get('section_len', 0), section_lead=margs.get('section_lead', 0),
        section_style=S['section_style'], section_attrs=S['section_attrs'],
        section_repeat=margs.get('section_repeat', 0),
        length_words=S['length_words'], caption_dropout=0.0, section_dropout=0.0, aug_transpose=(0, 0),
        boundary_start=None if S['boundary_start'] < 0 else S['boundary_start'],
        boundary_end=None if S['boundary_end'] < 0 else S['boundary_end'],
        splice_frac=S['section_splice_frac'], change_frac=S['section_change_frac'],
        change_min=S['section_change_min'],
        source_weights=[float(x) for x in str(S['source_weights']).split(',') if x.strip()] or None)
    extra = (['program'] if margs.get('n_programs') else []) + ['text'] + (['sec_text', 'sec_pos'] if sections else [])
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                         drop_last=True, collate_fn=partial(collate_windows, extra_names=extra),
                                         persistent_workers=args.workers > 0)

    def caption_sets(X):
        sets = [('text_prefix', [c for c in X[1]['text'] if c], None)]
        if sections:
            caps = sorted({c for row in X[1]['sec_text'] for c in row if c})
            sets.append(('section_prefix', caps, sec_len))
        return sets

    def rel_err(n, caps, max_len, train):
        with torch.no_grad():
            t = teacher[n](old_enc.encode(caps, tokens=True, max_length=max_len))
            s_in = new_enc.encode(caps, tokens=True, max_length=max_len)
        with torch.set_grad_enabled(train):
            s = student[n](s_in)
        err = (s - t).pow(2).sum(-1) / t.pow(2).sum(-1).clamp(min=1e-8)  # per vector, relative to the target
        cos = F.cosine_similarity(s, t, dim=-1)
        return err.mean(), cos.mean()

    held = None
    t0, step, log = time.time(), 0, {}
    def forever():
        while True:
            yield from loader
    batches = forever()
    while step < args.steps:
        X, _ = next(batches)
        if held is None:  # first batch kept out as the check set
            held = X
            continue
        lr = args.lr * min(1.0, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        for g in opt.param_groups:
            g['lr'] = lr
        loss = 0.0
        for n, caps, max_len in caption_sets(X):
            if not caps:
                continue
            err, cos = rel_err(n, caps, max_len, True)
            loss = loss + err
            log[n] = (err.item(), cos.item())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if step % 100 == 0 or step == args.steps:
            print(f'step {step}: ' + ', '.join(f'{n} rel err {e:.4f} cos {c:.4f}' for n, (e, c) in log.items())
                  + f' ({time.time() - t0:.0f} s)')

    for s in student.values():
        s.eval()
    report = []
    for n, caps, max_len in caption_sets(held):
        err, cos = rel_err(n, caps, max_len, False)
        report.append(f'{n} rel err {err.item():.4f} cos {cos.item():.4f} ({len(caps)} captions)')
    print('held-out batch: ' + ', '.join(report))

    new_state = {k: v for k, v in state.items() if not any(k.startswith(f'transformer.{n}.') for n in names)}
    dtype = next(iter(state.values())).dtype
    for n in names:
        for k, v in student[n].state_dict().items():
            new_state[f'transformer.{n}.{k}'] = v.detach().to('cpu', dtype)
    margs.update(text_encoder=args.encoder, text_dim=new_dim)
    cfg = dict(ck.get('config') or {}, text_encoder=args.encoder, text_dim=new_dim)
    out = {'model_args': margs, 'iter_num': ck.get('iter_num'), 'config': cfg, 'model': new_state,
           'adapter_distill': {'from': args.init, 'old_encoder': old_name, 'steps': args.steps,
                               'held_out': report}}
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    save_atomic(out, args.out)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
