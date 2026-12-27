# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Multi-instrument samples for listening, each scored against its own song's real continuation: a multi-instrument
checkpoint continues real band songs, either GigaMIDI songs of style_eval's five styles (every style with its own
best settings from the settings sweep) or the validation songs of a multi-track CSV.

    python eval/compare/multi_generate.py --checkpoint checkpoints/long_450m_final --out-dir samples/multi_450m
    python eval/compare/multi_generate.py --checkpoint checkpoints/long_450m_final --csv my_multitrack.csv \\
        --songs 12 --out-dir samples/multi_csv

Songs: --per-style per style from style_eval.style_set on --store, default the held-out 10 % of the clean GigaMIDI
test split (data_prep/stores/split_store.py; the other 90 % is fine-tune replay, and the val store is not on the laptop). With
--csv: --songs validation songs of that CSV (style_eval.csv_set: evenly spaced over the ones long enough), with
the settings of --csv-style (default ua_multi = style_eval.UA_MULTI; base model: --csv-style rock_pop); --match picks
songs by name instead. Prompt = the first 128 notes with their instruments, then
--new-notes notes; the instrument of every new note is sampled. Settings per style from --settings
(eval/settings/style_search.py's best_settings.json): temperature, top-p, instrument temperature, delta-time bias,
conditioning 'band' (the prompt's instrument set) or 'none'; --set overrides them (e.g. 'dt_bias=0,temperature=1').
--min-new: no end-of-piece before that many new notes. --density prompt: density condition = the prompt's level
(default none). --target-nps prompt: the density controller tracks the prompt's notes/s.

Text models: --captions JSON {'<part of artist - title>': {'en': ..., 'uk': ...}} gives each song a caption in
--caption-lang (songs without one get none), with classifier-free guidance --cfg-scale.

Score per sample = style_eval's row distance to its own song's real next --new-notes notes (instruments, out-of-band
share, notes/s, top-instrument share, takeover, runaway; spreads from the real continuations of the same group),
lower = closer; the mean per group is printed and written to <out-dir>/scores.json.
Writes <out-dir>/<group>_<song>.mid/.mp3 (prompt + continuation) and real/<group>_<song>.mid/.mp3 (the real song,
same length; --no-mp3: MIDI only) and prints the instruments each sample used.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pretty_midi
import torch

from musicar.model.checkpoint import load_model
from musicar.data.loader import BOS_PITCH, DRUM_PROGRAM, EOS_PITCH
from musicar.eval.style_eval import (SETTINGS, STYLES, TRACK, consistency_scales, csv_set, score_row, style_scales,
                                     style_set)
from musicar.data.midi_io import render_mp3, tokens_to_midi
from musicar.generation.sampling import generate, prompt_inputs

SOUNDFONT = '/usr/share/sounds/sf2/FluidR3_GM.sf2'
STORE = 'data/cache/gigamidi_heldout_validation'


def names(programs):
    return ', '.join('Drums' if p == DRUM_PROGRAM else pretty_midi.program_to_instrument_name(p)
                     for p in sorted(set(programs)))


def write(path, tokens, programs, mp3=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    tokens_to_midi(*[tokens[:, j].tolist() for j in range(4)], programs=programs.tolist()).write(str(path))
    if mp3:
        render_mp3(path, SOUNDFONT)


def store_arrays(store):
    off = np.load(f'{store}/offsets.npy')
    n = int(off[-1])
    return (off, np.memmap(f'{store}/tokens.u16', dtype=np.uint16, mode='r', shape=(n, 4)),
            np.memmap(f'{store}/programs.u8', dtype=np.uint8, mode='r', shape=(n,)))


def song_captions(args, songs):
    """--captions: each song's caption in --caption-lang (the first key found in its lower-case name), '' without."""
    if not args.captions:
        return [''] * len(songs)
    table = {k.lower(): v for k, v in json.loads(Path(args.captions).read_text()).items()}
    out = []
    for song in songs:
        name = song['name'].lower().replace('_', ' ')
        hit = next((v for k, v in table.items() if k.replace('_', ' ') in name), None)
        out.append(hit[args.caption_lang] if hit else '')
    return out


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument('--checkpoint', default='checkpoints/long_450m_final')
    ap.add_argument('--settings', default='results/long_450m_sweep/best_settings.json')
    ap.add_argument('--styles', default=','.join(STYLES))
    ap.add_argument('--per-style', type=int, default=3)
    ap.add_argument('--store', default=STORE)
    ap.add_argument('--skip', type=int, default=0, help='leave out the first songs of each style')
    ap.add_argument('--csv', default='', help='multi-track CSV: continue its validation songs instead of the styles')
    ap.add_argument('--songs', type=int, default=12, help='with --csv: number of songs')
    ap.add_argument('--match', default='', help="with --csv: comma-separated parts of 'artist - title' (any case) "
                                                "to continue these songs instead of --songs")
    ap.add_argument('--csv-style', default='ua_multi',
                    help="with --csv: settings, 'ua_multi' (style_eval.UA_MULTI) or a style of --settings "
                         "('rock_pop' = the base model's pick for band songs)")
    ap.add_argument('--new-notes', type=int, default=1000)
    ap.add_argument('--set', default='', help="settings overrides, e.g. 'dt_bias=0,temperature=1,top_p=none'")
    ap.add_argument('--min-new', type=int, default=None,
                    help='no end-of-piece before this many new notes (default: from the settings, else 0)')
    ap.add_argument('--density', default='none', choices=['none', 'prompt'], help='density condition')
    ap.add_argument('--target-nps', default='none', choices=['none', 'prompt'],
                    help="density controller target: the prompt's notes/s")
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out-dir', default='samples/multi_450m')
    ap.add_argument('--no-mp3', action='store_true', help='write MIDI only (scoring runs)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--captions', default='', help="text models: JSON {'<part of artist - title>': {'en': ..., 'uk': "
                    "...}}, a caption per song")
    ap.add_argument('--caption-lang', default='en', choices=['en', 'uk'])
    ap.add_argument('--cfg-scale', type=float, default=1.0, help='guidance scale with --captions')
    ap.add_argument('--quant', default=None, help="fake quantization spec (musicar/model/quant.py, e.g. 'w4g32-a8-kv8'): "
                    "weights rounded in float32, then the usual bf16 run")
    args = ap.parse_args()

    best = json.loads(Path(args.settings).read_text()) if Path(args.settings).exists() else {}
    if args.csv:
        groups = {g: (args.csv_style, v) for g, v in csv_set(args.csv, args.songs, 128, args.new_notes,
                                                             args.match).items()}
    else:
        sset = style_set(per_style=args.per_style, new_notes=args.new_notes, store=args.store, skip=args.skip)
        groups = {s.strip(): (s.strip(), [dict(song, store=args.store, name=str(song['file'])) for song in sset[s.strip()]])
                  for s in args.styles.split(',')}
    dev = args.device
    model, it = load_model(args.checkpoint, dev, torch.bfloat16 if dev == 'cuda' else torch.float32,
                           quant=args.quant)
    cfg = model.config
    out = Path(args.out_dir)
    print(f"{args.checkpoint} @{it}: {', '.join(f'{g} {len(v[1])}' for g, v in groups.items())} songs, "
          f"{args.new_notes} new notes", flush=True)

    scores = {'checkpoint': args.checkpoint, 'iter': it, 'groups': {}}
    for group, (style, songs) in groups.items():
        st = dict(SETTINGS[style]) if style in SETTINGS else dict(best.get(style, {}).get('settings', TRACK))
        st.setdefault('cond', 'band')
        for kv in filter(None, args.set.split(',')):
            k, v = kv.split('=')
            st[k] = v if k == 'cond' else None if v == 'none' else float(v)
        min_new = args.min_new if args.min_new is not None else int(st.get('min_new', 0))
        st.update(min_new=min_new, density=args.density, target_nps=args.target_nps)
        scale = style_scales(songs)
        c_scale = consistency_scales(songs)
        tok = torch.stack([torch.from_numpy(s['prompt']) for s in songs]).to(dev)
        prog = torch.stack([torch.from_numpy(s['prompt_prog']) for s in songs]).to(dev)
        streams, prog, cond = prompt_inputs(model, tok, prog, band=st['cond'] == 'band',
                                            density=args.density == 'prompt')
        has_bos = cfg.pitch_size > BOS_PITCH  # models with BOS/EOS: the prompt starts at the piece's beginning
        target = None
        if args.target_nps == 'prompt':  # same notes/s as window_conditions (BOS rows ignored, 0.02 s per bin)
            real = streams[0] < BOS_PITCH
            target = (real.sum(1) / ((streams[3] * real).sum(1) * 0.02).clamp(min=0.5)).tolist()
        texts, text = song_captions(args, songs), None
        if any(texts):
            assert cfg.text_dim, f'{args.checkpoint} has no text input'
            from musicar.text.encoder import TextEncoder
            encoder = TextEncoder(device=dev)
            text = encoder.encode(texts, tokens=bool(cfg.text_prefix))
            del encoder
            for song, t in zip(songs, texts):
                print(f"  caption {song['name']}: {t or '-'}")
        torch.manual_seed(args.seed)
        with torch.no_grad():
            res = generate(model, *streams, max_new_tokens=args.new_notes, temperature=st['temperature'],
                           top_p=st['top_p'], dt_bias=st['dt_bias'], program=None, programs=prog,
                           return_programs=True, cond=cond, cuda_graph=False,
                           program_temperature=st.get('instrument_temperature'), min_new=min_new,
                           target_nps=target, text=text, cfg_scale=args.cfg_scale if text is not None else 1.0)
        print(f"\n{group}: settings of {style}: T {st['temperature']}, top-p {st['top_p']}, instrument T "
              f"{st.get('instrument_temperature')}, dt bias {st['dt_bias']}, cond {st['cond']}, min new "
              f"{min_new}, density {args.density}, target nps {args.target_nps}", flush=True)
        n0 = streams[0].size(1)
        rows_out = []
        for r, song in enumerate(songs):
            m, d, c, dc = score_row(res, r, n0, song, scale, c_scale)
            rows = np.stack([x[r].float().cpu().numpy().astype(np.int64) for x in res[:4]], 1)[int(has_bos):]
            progs = res[4][r].cpu().numpy().astype(np.int64)[int(has_bos):]
            p0 = n0 - int(has_bos)  # first new note in rows
            new = rows[p0:, 0]
            if EOS_PITCH in new:
                cut = p0 + list(new).index(EOS_PITCH)
                rows, progs = rows[:cut], progs[:cut]
            keep = rows[:, 0] < BOS_PITCH
            rows, progs = rows[keep], progs[keep]
            name = f"{group}_{song['name']}"
            write(out / f'{name}.mid', rows, progs, mp3=not args.no_mp3)
            c_txt = '-' if dc is None else f'{dc:.2f}'
            print(f"  {name}: d {d:.2f} C {c_txt} | {m['notes_per_s'] if m else 0:.1f} notes/s (real "
                  f"{song['real']['notes_per_s']:.1f}), {m['instruments'] if m else 0} instr (real "
                  f"{song['real']['instruments']}), out-of-band {m['out_of_band'] if m else 0:.0%} | prompt "
                  f"[{names(song['prompt_prog'])}] -> sample [{names(progs[p0:])}]", flush=True)
            rows_out.append(dict(song=song['name'], file=song['file'], dist=d, metrics=m, real=song['real'], cons=dc,
                                 cons_metrics=c, cons_real=song.get('real_c'), caption=texts[r]))
            # the real song, as long as the sample
            off, tokens, programs = store_arrays(song['store'])
            a = off[song['file']]
            write(out / 'real' / f'{name}.mid', np.asarray(tokens[a:a + len(rows)], dtype=np.int64),
                  np.asarray(programs[a:a + len(rows)], dtype=np.int64), mp3=not args.no_mp3)
        mean = float(np.mean([x['dist'] for x in rows_out]))
        cs = [x['cons'] for x in rows_out if x['cons'] is not None]
        mean_c = float(np.mean(cs)) if cs else float('nan')
        print(f"  {group} mean distance {mean:.3f} over {len(rows_out)} songs, consistency C {mean_c:.3f} over "
              f"{len(cs)}", flush=True)
        scores['groups'][group] = dict(settings=st, mean_dist=mean, mean_cons=mean_c, songs=rows_out,
                                       cfg_scale=args.cfg_scale if text is not None else 1.0)
    if len(scores['groups']) > 1:
        scores['mean_dist'] = float(np.mean([g['mean_dist'] for g in scores['groups'].values()]))
        print(f"\nmean over groups {scores['mean_dist']:.3f}")
    out.mkdir(parents=True, exist_ok=True)
    (out / 'scores.json').write_text(json.dumps(scores, indent=1, default=float) + '\n')


if __name__ == '__main__':
    main()
