# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Per-file loss of a model on a token store, grouped by genre label and instrument family: where the model is weak.

    python eval/probes/file_loss.py run --store <dir>/gigamidi_heldout_validation --out results/file_loss/musicar_L
    python eval/probes/file_loss.py report --out results/file_loss/musicar_L \
        --labels data/labels/gigamidi_heldout_validation.jsonl

run: every file's first --notes rows of [BOS] + notes + [EOS], teacher forced; per file the summed CE and the target
count of every head, and the same per instrument family of the target note (drum durations masked, as in training)
-> <out>/files.npz. report: nats per note (sum of the heads) per label group (MidiCaps first genre, GigaMIDI first
style; groups with >= --min-files files) and per family, pooled over notes -> <out>/report.md.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
FAMILIES = ['piano', 'chrom', 'organ', 'guitar', 'bass', 'strings', 'ensemble', 'brass', 'reed', 'pipe', 'synlead',
            'synpad', 'synfx', 'ethnic', 'perc', 'sfx', 'drums']


def run(args):
    import torch
    import torch.nn.functional as F
    from musicar.data.loader import BOS_PITCH, EOS_PITCH
    from musicar.model.checkpoint import load_model
    sys.path.insert(0, str(ROOT / 'eval' / 'probes'))
    from embed_probe import read_store
    model, it = load_model(args.checkpoint, 'cuda', torch.bfloat16)
    names = model.head_names
    off, tokens, programs = read_store(args.store)
    n = len(off) - 1 if not args.max_files else min(args.max_files, len(off) - 1)
    T = args.notes
    order = np.argsort(-np.minimum(np.diff(off[:n + 1]), T), kind='stable')
    ce = np.zeros((n, len(names)))
    cnt = np.zeros((n, len(names)))
    fce = np.zeros((n, len(FAMILIES)))
    fcnt = np.zeros((n, len(FAMILIES)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    part, start = out / 'partial.npz', 0
    if part.exists():  # resume: batches before `start` are done (same store, --notes and --batch-size)
        z = np.load(part)
        if int(z['n']) == n and int(z['T']) == T and int(z['bs']) == args.batch_size:
            ce, cnt, fce, fcnt, start = z['ce'], z['cnt'], z['fam_ce'], z['fam_cnt'], int(z['start'])
    print(f'{args.checkpoint} @{it}: {n:,} files, heads {names}, from file {start:,}', flush=True)
    with torch.no_grad():
        for s in range(start, n, args.batch_size):
            fs = order[s:s + args.batch_size]
            rows, progs = [], []
            for f in fs:
                a, b = int(off[f]), int(off[f + 1])
                t = np.asarray(tokens[a:min(b, a + T)], np.int64)
                p = np.asarray(programs[a:min(b, a + T)], np.int64)
                t = np.concatenate([[[BOS_PITCH, 0, 0, 0]], t])
                p = np.concatenate([[0], p])
                if b - a < T:  # the whole file fits: its EOS is a target too
                    t = np.concatenate([t, [[EOS_PITCH, 0, 0, 0]]])
                    p = np.concatenate([p, [0]])
                rows.append(t)
                progs.append(p)
            L = max(len(r) for r in rows)
            tok = np.zeros((len(fs), L, 4), np.int64)
            prog = np.zeros((len(fs), L), np.int64)
            valid = np.zeros((len(fs), L), bool)
            for j, (r, p) in enumerate(zip(rows, progs)):
                tok[j, :len(r)], prog[j, :len(r)], valid[j, :len(r)] = r, p, True
            tok, prog, valid = (torch.from_numpy(x).cuda() for x in (tok, prog, valid))
            drums = prog == 128
            tok[:, :, 2] = torch.where(drums, 0, tok[:, :, 2])  # drum durations: 0 as input, masked as target
            x = [tok[:, :-1, j] for j in range(4)]
            y = [tok[:, 1:, j].clone() for j in range(4)]
            y[2] = torch.where(drums[:, 1:], -1, y[2])
            y = [torch.where(valid[:, 1:], t, -1) for t in y]
            kw = {}
            if model.config.n_programs:
                kw['program'] = prog[:, :-1]
                y.append(torch.where(valid[:, 1:], prog[:, 1:], -1))
            if model.config.cond_inst or model.config.n_density:
                kw['cond'] = (torch.zeros(len(fs), model.config.n_programs, device='cuda'),
                              torch.zeros(len(fs), dtype=torch.long, device='cuda'))
            tgt = dict(zip(names, y))
            h = model.encode(*x, **kw)
            logits = model.cascade(h, tgt)
            fam = torch.where(prog[:, 1:] == 128, 16, prog[:, 1:].clamp(0, 127) // 8)
            note = valid[:, 1:] & (y[0] < BOS_PITCH)
            tot = torch.zeros_like(h[:, :, 0], dtype=torch.float32)
            for k, name in enumerate(names):
                c = F.cross_entropy(logits[name].float().transpose(1, 2), tgt[name].clamp(min=0), reduction='none')
                m = tgt[name] != -1
                c = torch.where(m, c, 0.0)
                ce[fs, k] = c.sum(1).cpu().numpy()
                cnt[fs, k] = m.sum(1).cpu().numpy()
                tot += c
            for q in range(len(FAMILIES)):
                m = note & (fam == q)
                fce[fs, q] = torch.where(m, tot, 0.0).sum(1).cpu().numpy()
                fcnt[fs, q] = m.sum(1).cpu().numpy()
            if (s // args.batch_size) % 50 == 0:
                print(f'  {s + len(fs):,} / {n:,}', flush=True)
            if (s // args.batch_size) % 200 == 199:
                tmp = out / 'partial.tmp.npz'
                np.savez(tmp, ce=ce, cnt=cnt, fam_ce=fce, fam_cnt=fcnt, start=s + args.batch_size, n=n, T=T,
                         bs=args.batch_size)
                tmp.replace(part)
    np.savez(out / 'files.npz', ce=ce, cnt=cnt, fam_ce=fce, fam_cnt=fcnt, heads=np.array(names),
             families=np.array(FAMILIES), notes=np.diff(off[:n + 1]))
    print(f'wrote {out}/files.npz; all files: {(ce.sum(0) / np.maximum(cnt.sum(0), 1)).sum():.3f} nats per note',
          flush=True)
    part.unlink(missing_ok=True)


def report(args):
    z = np.load(Path(args.out) / 'files.npz')
    ce, cnt, heads = z['ce'], z['cnt'], [str(h) for h in z['heads']]
    n = len(ce)

    def row(name, m):
        per = ce[m].sum(0) / np.maximum(cnt[m].sum(0), 1)
        return (f"| {name} | {int(m.sum()):,} | {int(cnt[m, 0].sum()):,} | " + ' | '.join(f'{v:.3f}' for v in per)
                + f' | **{per.sum():.3f}** |'), per.sum()

    head = '| group | files | notes | ' + ' | '.join(heads) + ' | sum |\n|' + '---|' * (len(heads) + 4)
    lines = ['# Per-file loss by group (first notes of each file, teacher forced)', '', head,
             row('all', np.ones(n, bool))[0]]
    groups = {'midicaps genre': {}, 'gigamidi style': {}}
    for line in open(args.labels):
        r = json.loads(line)
        if r['file'] >= n:
            continue
        g = r.get('midicaps', {}).get('genre')
        if g:
            groups['midicaps genre'].setdefault(g[0], []).append(r['file'])
        s = r.get('gigamidi', {}).get('styles')
        if s:
            groups['gigamidi style'].setdefault(s[0], []).append(r['file'])
    for title, gs in groups.items():
        rows = []
        for g, fs in gs.items():
            if len(fs) >= args.min_files:
                m = np.zeros(n, bool)
                m[fs] = True
                rows.append(row(g, m))
        lines += ['', f'## {title} (>= {args.min_files} files), worst first', '', head]
        lines += [r for r, _ in sorted(rows, key=lambda x: -x[1])]
    fam = z['fam_ce'].sum(0) / np.maximum(z['fam_cnt'].sum(0), 1)
    share = z['fam_cnt'].sum(0) / z['fam_cnt'].sum()
    lines += ['', '## instrument family of the target note, worst first', '', '| family | note share | nats per note |',
              '|---|---|---|']
    lines += [f'| {z["families"][q]} | {share[q]:.1%} | {fam[q]:.3f} |' for q in np.argsort(-fam) if share[q] > 0.001]
    (Path(args.out) / 'report.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['run', 'report'])
    ap.add_argument('--store')
    ap.add_argument('--checkpoint', default='/media/dmytro-hilei/40B0-A677/v1/probe/musicar-L')
    ap.add_argument('--out', default='results/file_loss/musicar_L')
    ap.add_argument('--labels', default='data/labels/gigamidi_heldout_validation.jsonl')
    ap.add_argument('--notes', type=int, default=2047)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--max-files', type=int, default=0)
    ap.add_argument('--min-files', type=int, default=50)
    args = ap.parse_args()
    run(args) if args.cmd == 'run' else report(args)


if __name__ == '__main__':
    main()
