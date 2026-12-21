"""
Real-continuation preference pairs for DPO (SPIN-style, Chen et al. 2024): the same opening of a real piece, chosen =
the piece's real next notes, rejected = the model's own continuation. Reference log-probs are stored with the pairs,
so DPO training only needs the policy's forward pass.

    PYTHONPATH=.:logs/gen_search/textpkgs .venv-cuda/bin/python data_prep/dpo/real_cont_pairs.py \
        --model musicar-L-caption --sources pdmx,xmidi --n-prompts 100 --out <dir>

Per prompt: a source MIDI tokenized as the generator reads a --prompt (tokenize_tracks at the model's bins), a start s
(0 with probability --p-start0, else random), opening = notes [s, s + N), chosen = notes [s + N, s + N + M). The
model continues the same opening (Generator.run with --prompt / --prompt-start / --keep-prompt; the kept prompt is
checked against the opening note for note) --samples times at --temperature, no top-k / top-p / DRY / preset unless
--preset: samples from the model itself, as DPO's rejected side assumes. Samples that end (EOS) before M notes are
dropped, so both sides have M notes. Pairs whose rejected copies the chosen (>= --max-copy of positions with the same
pitch and onset step) are dropped: a memorized piece gives no preference signal.
ref log-prob = sum over the M continuation notes of every head's log-prob (drum durations masked, as in training),
teacher forced on [BOS] + opening + continuation, no caption (text = none, a trained case through caption dropout).

Output <out>/pairs.npz: offsets (n_pairs + 1) into prompt_tokens (n, 5) [pitch, velocity, duration, delta, program],
chosen / rejected (n_pairs, M, 5), bos (n_pairs,), ref_chosen / ref_rejected (n_pairs,), copy (n_pairs,); <out>/pairs.jsonl
one row per pair (source, name, start, seed); <out>/summary.md. Sources (all local; private, no public song data):
pdmx (PDMX v9, CC BY 4.0, not seen in training yet), xmidi (XMIDI), lakh (Lakh clean_midi on the USB drive),
maestro (MAESTRO v3 MIDI).
"""

import argparse
import csv
import json
import random
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from musicar.data.loader import BOS_PITCH, DRUM_PROGRAM, tokenize_tracks  # noqa: E402

DATA = Path('/home/dmytro-hilei/pythonProjects/MusicAutoregresiveModel/data')
LAKH = Path('/media/dmytro-hilei/40B0-A677/musicar/grader_check/lakh/clean_midi.tar.gz')


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model', default='musicar-L-caption')
    p.add_argument('--sources', default='pdmx,xmidi')
    p.add_argument('--n-prompts', type=int, default=100, help='prompts in all, split evenly over the sources')
    p.add_argument('--prompt-notes', type=int, default=128)
    p.add_argument('--cont-notes', type=int, default=256)
    p.add_argument('--samples', type=int, default=2, help='rejected continuations per prompt (one pair each)')
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--preset', default=None, help='a generation preset instead of plain sampling')
    p.add_argument('--p-start0', type=float, default=0.3, help='share of openings at the start of the piece')
    p.add_argument('--max-copy', type=float, default=0.8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    return p.parse_args()


def source_files(name, rng, n, min_notes=0):
    """Yields (label, MIDI bytes), in random order, about 4n candidates (short files are skipped later; PDMX filters
    on its n_notes column first)."""
    want = n * 4
    if name == 'pdmx':
        csv.field_size_limit(10 ** 8)
        rows = [r for r in csv.DictReader(open(DATA / 'pdmx' / 'PDMX.csv', encoding='utf-8'))
                if r['subset:all_valid'] == 'True' and r['n_notes'].isdigit() and int(r['n_notes']) >= min_notes]
        pick = {r['mid'].lstrip('./'): f"{r['artist_name']}: {r['title']}" for r in rng.sample(rows, want)}
        with tarfile.open(DATA / 'pdmx' / 'mid.tar.gz', 'r|gz') as tar:
            for m in tar:
                key = m.name.lstrip('./')
                if key in pick:
                    yield pick[key], tar.extractfile(m).read()
    elif name == 'xmidi':
        z = zipfile.ZipFile(DATA / 'xmidi' / 'XMIDI.zip')
        names = [x for x in z.namelist() if x.lower().endswith(('.mid', '.midi'))]
        for x in rng.sample(names, want):
            yield Path(x).stem, z.read(x)
    elif name == 'lakh':
        with tarfile.open(LAKH) as tar:
            members = [m for m in tar.getmembers() if m.isfile() and m.name.lower().endswith('.mid')]
            for m in rng.sample(members, want):
                yield m.name.removeprefix('clean_midi/'), tar.extractfile(m).read()
    elif name == 'maestro':
        files = sorted((DATA / 'maestro-v3.0.0').glob('*/*.midi'))
        for f in rng.sample(files, min(want, len(files))):
            yield f.stem, f.read_bytes()
    else:
        raise SystemExit(f'unknown source {name}')


def ref_logprob(model, rows, n_prompt, bos):
    """Summed log-prob (all heads) of the notes after the first n_prompt of each row; rows (B, L, 5) int64, same
    length; bos: rows start at the piece's beginning (a BOS goes in front)."""
    dev = next(model.parameters()).device
    t = torch.as_tensor(rows, device=dev)
    if bos:
        t = torch.cat([torch.tensor([BOS_PITCH, 0, 0, 0, 0], device=dev).expand(len(t), 1, 5), t], 1)
    first = n_prompt + int(bos)  # index of the first continuation note in t
    tok, prog = t[:, :, :4].clone(), t[:, :, 4]
    drums = prog == DRUM_PROGRAM
    tok[:, :, 2] = torch.where(drums, 0, tok[:, :, 2])
    x = [tok[:, :-1, j] for j in range(4)]
    y = [tok[:, 1:, j].clone() for j in range(4)]
    y[2] = torch.where(drums[:, 1:], -1, y[2])
    kw = {}
    if model.config.n_programs:
        kw['program'] = prog[:, :-1]
        y.append(prog[:, 1:].clone())
    if model.config.cond_inst or model.config.n_density:
        kw['cond'] = (torch.zeros(len(t), model.config.n_programs, device=dev),
                      torch.zeros(len(t), dtype=torch.long, device=dev))
    keep = torch.arange(t.size(1) - 1, device=dev) >= first - 1  # target positions of continuation notes
    y = [torch.where(keep, v, -1) for v in y]
    tgt = dict(zip(model.head_names, y))
    with torch.no_grad():
        logits = model.cascade(model.encode(*x, **kw), tgt)
        total = torch.zeros(len(t), device=dev)
        for name in model.head_names:
            ce = F.cross_entropy(logits[name].float().transpose(1, 2), tgt[name].clamp(min=0), reduction='none')
            total -= torch.where(tgt[name] != -1, ce, 0.0).sum(1)
    return total.cpu().numpy()


def copy_share(a, b):
    """Share of positions where two continuations play the same pitch with the same onset step."""
    return float(np.mean((a[:, 0] == b[:, 0]) & (a[:, 3] == b[:, 3])))


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from musicar.generation.piece import Generator, settings
    from musicar.hub import resolve
    gen = Generator(resolve(args.model))
    model, cfg = gen.model, gen.config
    kw = dict(velocity_bins=cfg.velocity_size, max_duration_bin=cfg.duration_size - 1,
              max_delta_bin=cfg.delta_time_size - 1)
    N, M = args.prompt_notes, args.cont_notes
    sources = args.sources.split(',')
    per = -(-args.n_prompts // len(sources))
    prompts, chosen, rejected, bos, meta, offsets = [], [], [], [], [], [0]
    ref_c, ref_r, copies = [], [], []
    stats = dict(files=0, short=0, prompt_mismatch=0, early_eos=0, copied=0)
    tmp = Path(tempfile.mkdtemp(dir=out))
    for src in sources:
        done = 0
        for label, data in source_files(src, rng, per, min_notes=N + M):
            if done == per:
                break
            stats['files'] += 1
            res = tokenize_tracks(data, **kw)
            if res is None or len(res[0]) < N + M:
                stats['short'] += 1
                continue
            toks = np.concatenate([res[0].astype(np.int64), res[1].astype(np.int64)[:, None]], 1)
            s = 0 if rng.random() < args.p_start0 else rng.randrange(0, len(toks) - N - M + 1)
            path = tmp / 'prompt.mid'
            path.write_bytes(data)
            seed = rng.randrange(2 ** 31)
            opts = dict(prompt=str(path), prompt_start=s, prompt_notes=N, max_new_tokens=M, keep_prompt=True,
                        num_samples=args.samples, seed=seed, sample_instruments=bool(cfg.n_programs),
                        cond_instruments='none')  # the window condition ref_logprob scores with (and DPO trains with)
            if not args.preset:
                opts['temperature'] = args.temperature
            pieces = gen.run(settings([args.preset] if args.preset else [], **opts))
            opening, real = toks[s:s + N], toks[s + N:s + N + M]
            for piece in pieces:
                t = np.array(piece.tokens, np.int64).T  # (notes, 5)
                if len(t) < N or not np.array_equal(np.delete(t[:N], 2, 1), np.delete(opening, 2, 1)):
                    stats['prompt_mismatch'] += 1
                    continue
                cont = t[N:]
                if len(cont) < M:
                    stats['early_eos'] += 1
                    continue
                cont = cont[:M]
                c = copy_share(real, cont)
                if c >= args.max_copy:
                    stats['copied'] += 1
                    continue
                lp = ref_logprob(model, np.stack([np.concatenate([opening, real]), np.concatenate([opening, cont])]),
                                 N, s == 0)
                prompts.append(opening)
                offsets.append(offsets[-1] + N)
                chosen.append(real)
                rejected.append(cont)
                bos.append(s == 0)
                ref_c.append(lp[0])
                ref_r.append(lp[1])
                copies.append(c)
                meta.append(dict(source=src, name=label, start=s, seed=seed))
            done += 1
            print(f'{src} {done}/{per}: {label[:60]} -> {len(chosen)} pairs', flush=True)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()

    ref_c, ref_r = np.array(ref_c), np.array(ref_r)
    np.savez_compressed(out / 'pairs.npz', offsets=np.array(offsets), prompt_tokens=np.concatenate(prompts),
                        chosen=np.stack(chosen), rejected=np.stack(rejected), bos=np.array(bos), ref_chosen=ref_c,
                        ref_rejected=ref_r, copy=np.array(copies), prompt_notes=N, cont_notes=M)
    with open(out / 'pairs.jsonl', 'w') as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + '\n')
    gap = (ref_c - ref_r) / M
    lines = [f'# Real-continuation pairs: {out.name}', '',
             f'model {args.model}, sources {args.sources}, opening {N} notes, continuation {M}, '
             f'{args.samples} samples per prompt at ' + (f'preset {args.preset}' if args.preset else
                                                         f'T {args.temperature}, no top-k / top-p / DRY'), '',
             f'{len(chosen)} pairs; ' + ', '.join(f'{k} {v}' for k, v in stats.items()), '',
             '| source | pairs | ref nats/note chosen | rejected | gap (chosen - rejected) | ref prefers chosen |',
             '|---|---|---|---|---|---|']
    for src in sources + ['all']:
        sel = np.array([m['source'] == src or src == 'all' for m in meta])
        if sel.any():
            lines.append(f'| {src} | {sel.sum()} | {ref_c[sel].mean() / M:.3f} | {ref_r[sel].mean() / M:.3f} | '
                         f'{gap[sel].mean():+.3f} | {np.mean(gap[sel] > 0):.0%} |')
    lines += ['', f'copy share of kept pairs: mean {np.mean(copies):.3f}, max {np.max(copies):.3f}']
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
