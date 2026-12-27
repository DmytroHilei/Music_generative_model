# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Real-continuation preference pairs for DPO (SPIN-style, Chen et al. 2024): the same opening of a real piece, chosen =
the piece's real next notes, rejected = the model's own continuation.

    PYTHONPATH=.:logs/gen_search/textpkgs .venv-cuda/bin/python rl/real_cont_pairs.py \
        --model musicar-L-caption --files <list.jsonl> --n-prompts 2000 --out <dir>
    (or --sources pdmx,xmidi,lakh,maestro instead of --files)

--files: jsonl, one piece per row: store + idx (a token store dir: offsets.npy, tokens.u16, programs.u8; file idx) or
path (MIDI file, or a zip / tar archive with member) + optional member; caption
(the piece's own caption: the pair is then built and scored with it), name (held-out split key), source.
Per piece: tokenized as the generator reads a --prompt (tokenize_tracks at the model's bins), a start s (0 with
probability --p-start0, else random), opening = notes [s, s + N), chosen = notes [s + N, s + N + M). The model
continues the same opening (Generator.run on the tokens as a --val-prompt piece with --prompt-start / --keep-prompt;
the kept prompt is checked against the opening note for note) --samples times at --temperature, no top-k / top-p / DRY / preset unless --preset,
window condition 'none', no hard instrument mask (--loose-instruments): samples from the model itself, as DPO's
rejected side assumes. A sample that ends (EOS) before M notes stays as the rejected side with its EOS as the last
scored row (ending too early is a failure to push down; the real side never ends: N + M <= its length); samples
with fewer than --min-rejected notes are dropped. Pairs whose
rejected copies the chosen (>= --max-copy of positions with the same pitch and onset step) are dropped.
ref log-prob (diagnostic; train_dpo.py recomputes it in its own precision) = sum over the M continuation notes of every
head's log-prob (rl.common.score_rows).

Output <out>/pairs.npz: offsets (n_pairs + 1) into prompt_tokens (n, 5) [pitch, velocity, duration, delta, program],
chosen / rejected (n_pairs, M, 5), chosen_len / rejected_len, bos, caption, ref_chosen / ref_rejected (per note), copy;
<out>/pairs.jsonl one row per pair (source, name, start, seed); <out>/summary.md. Song data stays private.
"""

import argparse
import csv
import json
import random
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from musicar.data.loader import EOS_PITCH, tokenize_tracks  # noqa: E402
from rl.common import caption_states, score_rows  # noqa: E402

DATA = Path('/home/dmytro-hilei/pythonProjects/MusicAutoregresiveModel/data')
LAKH = Path('/media/dmytro-hilei/40B0-A677/musicar/grader_check/lakh/clean_midi.tar.gz')


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model', default='musicar-L-caption')
    p.add_argument('--files', default=None, help='jsonl piece list (see the docstring)')
    p.add_argument('--sources', default='pdmx,xmidi', help='built-in sources when there is no --files')
    p.add_argument('--n-prompts', type=int, default=100)
    p.add_argument('--skip', type=int, default=0, help='--files: skip the first rows (later batches of one list)')
    p.add_argument('--prompt-notes', type=int, default=128)
    p.add_argument('--cont-notes', type=int, default=512)
    p.add_argument('--samples', type=int, default=2, help='rejected continuations per prompt (one pair each)')
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--preset', default=None, help='a generation preset instead of plain sampling')
    p.add_argument('--p-start0', type=float, default=0.3, help='share of openings at the start of the piece')
    p.add_argument('--max-copy', type=float, default=0.8)
    p.add_argument('--min-rejected', type=int, default=64, help='fewest notes of an early-ending rejected side')
    p.add_argument('--no-caption', action='store_true', help='ignore the list captions')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', required=True)
    return p.parse_args()


STORES = {}


def store_tokens(store, idx):
    """(n, 5) int64 [pitch, velocity, duration, delta, program] of file idx of a token store (memory-mapped)."""
    if store not in STORES:
        d = Path(store)
        STORES[store] = (np.load(d / 'offsets.npy'), np.memmap(d / 'tokens.u16', np.uint16, 'r').reshape(-1, 4),
                         np.memmap(d / 'programs.u8', np.uint8, 'r'))
    off, tok, prog = STORES[store]
    a, b = int(off[idx]), int(off[idx + 1])
    return np.concatenate([tok[a:b].astype(np.int64), prog[a:b].astype(np.int64)[:, None]], 1)


def list_files(path, skip, n):
    """Yields (row, MIDI bytes or (n, 5) tokens) from a --files list, in list order (shuffle the list when writing
    it)."""
    rows = [json.loads(line) for line in open(path)][skip:]
    archives = {}
    for r in rows:
        if 'store' in r:
            yield r, store_tokens(r['store'], int(r['idx']))
            continue
        p = r['path']
        try:
            if 'member' not in r:
                yield r, Path(p).read_bytes()
            elif p.endswith('.zip'):
                archives.setdefault(p, zipfile.ZipFile(p))
                yield r, archives[p].read(r['member'])
            else:
                archives.setdefault(p, tarfile.open(p))
                yield r, archives[p].extractfile(r['member']).read()
        except (OSError, KeyError) as e:
            print(f'unreadable {p} {r.get("member", "")}: {e}')


def source_files(name, rng, n, min_notes=0):
    """Built-in sources: yields (row, MIDI bytes), in random order, about 4n candidates (short files are skipped
    later; PDMX filters on its n_notes column first)."""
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
                    yield dict(source=name, name=pick[key]), tar.extractfile(m).read()
    elif name == 'xmidi':
        z = zipfile.ZipFile(DATA / 'xmidi' / 'XMIDI.zip')
        names = [x for x in z.namelist() if x.lower().endswith(('.mid', '.midi'))]
        for x in rng.sample(names, want):
            yield dict(source=name, name=Path(x).stem), z.read(x)
    elif name == 'lakh':
        with tarfile.open(LAKH) as tar:
            members = [m for m in tar.getmembers() if m.isfile() and m.name.lower().endswith('.mid')]
            for m in rng.sample(members, want):
                yield dict(source=name, name=m.name.removeprefix('clean_midi/')), tar.extractfile(m).read()
    elif name == 'maestro':
        files = sorted((DATA / 'maestro-v3.0.0').glob('*/*.midi'))
        for f in rng.sample(files, min(want, len(files))):
            yield dict(source=name, name=f.stem), f.read_bytes()
    else:
        raise SystemExit(f'unknown source {name}')


def copy_share(a, b):
    """Share of positions where two continuations play the same pitch with the same onset step."""
    return float(np.mean((a[:, 0] == b[:, 0]) & (a[:, 3] == b[:, 3])))


def main():
    args = parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from musicar.generation import piece as P
    from musicar.generation.piece import Generator, settings
    from musicar.hub import resolve
    gen = Generator(resolve(args.model))
    model, cfg = gen.model, gen.config
    kw = dict(velocity_bins=cfg.velocity_size, max_duration_bin=cfg.duration_size - 1,
              max_delta_bin=cfg.delta_time_size - 1)
    N, M = args.prompt_notes, args.cont_notes
    if args.files:
        streams = [('files', list_files(args.files, args.skip, args.n_prompts), args.n_prompts)]
    else:
        names = args.sources.split(',')
        per = -(-args.n_prompts // len(names))
        streams = [(s, source_files(s, rng, per, min_notes=N + M), per) for s in names]
    prompts, chosen, rejected, bos, caps, meta, offsets = [], [], [], [], [], [], [0]
    ref_c, ref_r, copies, rej_len = [], [], [], []
    stats = dict(files=0, short=0, prompt_mismatch=0, early_eos=0, too_short=0, copied=0)
    states = {}
    for src, stream, per in streams:
        done = 0
        for row, data in stream:
            if done == per:
                break
            stats['files'] += 1
            if isinstance(data, np.ndarray):
                toks = data
            else:
                res = tokenize_tracks(data, **kw)
                toks = None if res is None else \
                    np.concatenate([res[0].astype(np.int64), res[1].astype(np.int64)[:, None]], 1)
            if toks is None or len(toks) < N + M:
                stats['short'] += 1
                continue
            s = 0 if rng.random() < args.p_start0 else rng.randrange(0, len(toks) - N - M + 1)
            cap = '' if args.no_caption else (row.get('caption') or '')
            seed = rng.randrange(2 ** 31)
            P.val_pieces = lambda *a, toks=toks, **k: [('piece', lambda: (toks[:, :4].copy(), toks[:, 4].copy()))]
            opts = dict(val_prompt='combined', val_index=0, prompt_start=s, prompt_notes=N, max_new_tokens=M, keep_prompt=True,
                        num_samples=args.samples, seed=seed, sample_instruments=bool(cfg.n_programs),
                        cond_instruments='none', loose_instruments=True)
            if cap:
                opts['text'] = cap
            if not args.preset:
                opts['temperature'] = args.temperature
            pieces = gen.run(settings([args.preset] if args.preset else [], **opts))
            opening, real = toks[s:s + N], toks[s + N:s + N + M]
            if cap and cap not in states:
                states.update(caption_states(model, [cap], gen.device))
            text = states[cap].to(gen.device)[None].expand(2, -1, -1) if cap else None
            for piece in pieces:
                t = np.array(piece.tokens, np.int64).T  # (notes, 5)
                if len(t) < N or not np.array_equal(np.delete(t[:N], 2, 1), np.delete(opening, 2, 1)):
                    stats['prompt_mismatch'] += 1
                    continue
                cont = t[N:N + M]
                if len(cont) < M:
                    if len(cont) < args.min_rejected:
                        stats['too_short'] += 1
                        continue
                    stats['early_eos'] += 1
                    cont = np.concatenate([cont, [[EOS_PITCH, 0, 0, 0, 0]]])
                c = copy_share(real[:len(cont)], cont)
                if c >= args.max_copy:
                    stats['copied'] += 1
                    continue
                padded = np.zeros((M, 5), np.int64)
                padded[:len(cont)] = cont
                rows = torch.from_numpy(np.stack([np.concatenate([opening, real]),
                                                  np.concatenate([opening, padded])])).to(gen.device)
                with torch.no_grad():
                    sc = score_rows(model, rows, [N + M, N + len(cont)], N, s == 0, text)
                lp = sc['logp'].float().cpu().numpy() / sc['n'].cpu().numpy()  # per note
                prompts.append(opening)
                offsets.append(offsets[-1] + N)
                chosen.append(real)
                rejected.append(padded)
                rej_len.append(len(cont))
                bos.append(s == 0)
                caps.append(cap)
                ref_c.append(lp[0])
                ref_r.append(lp[1])
                copies.append(c)
                meta.append(dict(source=row.get('source', src), name=row.get('name', ''), start=s, seed=seed))
            done += 1
            print(f'{src} {done}/{per}: {str(row.get("name", ""))[:60]} -> {len(chosen)} pairs', flush=True)

    ref_c, ref_r = np.array(ref_c), np.array(ref_r)
    P = len(chosen)
    np.savez_compressed(out / 'pairs.npz', offsets=np.array(offsets), prompt_tokens=np.concatenate(prompts),
                        chosen=np.stack(chosen), rejected=np.stack(rejected), chosen_len=np.full(P, M),
                        rejected_len=np.array(rej_len), bos=np.array(bos), caption=np.array(caps), ref_chosen=ref_c,
                        ref_rejected=ref_r, copy=np.array(copies), prompt_notes=N, cont_notes=M)
    with open(out / 'pairs.jsonl', 'w') as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + '\n')
    gap = ref_c - ref_r  # per note
    lines = [f'# Real-continuation pairs: {out.name}', '',
             f'model {args.model}, {args.files or args.sources}, opening {N} notes, continuation {M}, '
             f'{args.samples} samples per prompt at ' + (f'preset {args.preset}' if args.preset else
                                                         f'T {args.temperature}, no top-k / top-p / DRY'), '',
             f'{P} pairs ({sum(bool(c) for c in caps)} captioned); ' + ', '.join(f'{k} {v}' for k, v in stats.items()),
             '', '| source | pairs | ref nats/note chosen | rejected | gap (chosen - rejected) | ref prefers chosen |',
             '|---|---|---|---|---|---|']
    for src in sorted({m['source'] for m in meta}) + ['all']:
        sel = np.array([m['source'] == src or src == 'all' for m in meta])
        if sel.any():
            lines.append(f'| {src} | {sel.sum()} | {ref_c[sel].mean():.3f} | {ref_r[sel].mean():.3f} | '
                         f'{gap[sel].mean():+.3f} | {np.mean(gap[sel] > 0):.0%} |')
    lines += ['', f'copy share of kept pairs: mean {np.mean(copies):.3f}, max {np.max(copies):.3f}']
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
