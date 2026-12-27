# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Continuations of Alex's reference seeds (asigalov61/Giant-Music-Transformer, folder Seeds: 6 solo piano + 6
multi-instrument MIDIs) for listening and seam numbers. Task and background: tools/alex_seeds/TASK.md.

Steps (each skips files that already exist, so a re-run continues):
    roundtrip  every seed tokenized as musicar-L reads it (tokenize_tracks, 20 ms grid, 32 velocity bins, durations
               and gaps clipped at 511 steps) and written straight back: roundtrip/<seed>.mid/.mp3, next to the
               original rendered with the same soundfont (original/<seed>.mp3). Seeds with sustain pedal also get
               roundtrip_pedal/<seed>: note ends moved to the pedal release (cut at a re-strike of the same pitch)
               before tokenizing, i.e. what a pedal-extend tokenizer would give. roundtrip.csv: per-seed losses
    generate   per model: prompts p128 (first 128 notes) and pfull (all notes, at most 1,024), 1,000 new notes,
               --keep-prompt, 4 samples in one batch, seed 1234, T 0.85, top-p 0.9; MI seeds sample instruments
               among the prompt's. <model>/<seed>_<variant>_<k>.mid/.mp3, tokens in <model>/samples.jsonl.
               Seeds with <= 128 notes get only pfull (p128 would be the same prompt)
    space      the Space's defaults (spaces/musicar/app.py, live since 2026-11-26): 64-note prompt kept, T 0.9, no
               top-p / DRY, 1,024 notes, instruments 'the model chooses' (musicar-L) / piano (big_107M);
               musicar-L-caption with the default description, 30 s, preset f1 + top-p 0.9. One request per seed
               1234-1237 through musicar.generate: space/<model>/<seed>_s<seed>.mid/.mp3
    seams      last 10 s of the prompt vs first 10 s of the continuation for every sample: seams.csv + tables.md

    python tools/alex_seeds/run.py --seeds ../gmt_seeds/Seeds
    python tools/alex_seeds/run.py --seeds ../gmt_seeds/Seeds --steps space,seams
    python tools/alex_seeds/run.py --seeds ../gmt_seeds/Seeds --steps seams
"""

import argparse
import csv
import json
import shutil
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pretty_midi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from musicar.data.loader import DRUM_PROGRAM, _note_tokens, tokenize_midi, tokenize_tracks  # noqa: E402
from musicar.data.midi_io import note_events, render_mp3, tokens_to_midi  # noqa: E402

SOUNDFONT = '/usr/share/sounds/sf2/FluidR3_GM.sf2'
MODELS = ('musicar-L', 'checkpoints/big_107M', 'musicar-L-caption')
PIANO_ONLY = {'checkpoints/big_107M'}  # piano models: run on the piano seeds only
GEN = dict(max_new_tokens=1000, keep_prompt=True, num_samples=4, seed=1234, temperature=0.85, top_p=0.9)
FULL_CAP = 1024
WINDOW = 10.0  # seconds before / after the seam


def seed_name(path):
    return path.stem.replace('Giant-Music-Transformer-', '')


def is_mi(name):
    return name.startswith('MI-')


# ---------------------------------------------------------------- round trip

def pedal_extended(midi):
    """A copy of the PrettyMIDI with every note that is released while the sustain pedal (CC64 >= 64) is down held to
    the pedal release, or to the next strike of the same pitch if that comes first."""
    out = pretty_midi.PrettyMIDI()
    for inst in midi.instruments:
        new = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum, name=inst.name)
        downs, down_at = [], None  # (pedal down, pedal up) intervals
        for cc in sorted((c for c in inst.control_changes if c.number == 64), key=lambda c: c.time):
            if cc.value >= 64 and down_at is None:
                down_at = cc.time
            elif cc.value < 64 and down_at is not None:
                downs.append((down_at, cc.time))
                down_at = None
        if down_at is not None:
            downs.append((down_at, max(n.end for n in inst.notes) if inst.notes else down_at))
        by_pitch = {}
        for n in sorted(inst.notes, key=lambda n: n.start):
            by_pitch.setdefault(n.pitch, []).append(n)
        for notes in by_pitch.values():
            for i, n in enumerate(notes):
                end = n.end
                for a, b in downs:
                    if a <= n.end < b:
                        end = max(end, b)
                        break
                if i + 1 < len(notes):
                    end = min(end, max(n.end, notes[i + 1].start))
                new.notes.append(pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=end))
        out.instruments.append(new)
    return out


def tokens_of(midi):
    """tokenize_tracks on an in-memory PrettyMIDI (same sort and quantization)."""
    notes = [(n.start, DRUM_PROGRAM if inst.is_drum else inst.program, n.pitch, n.velocity, n.end - n.start)
             for inst in midi.instruments for n in inst.notes]
    notes.sort(key=lambda n: n[:3])
    tokens = _note_tokens([(s, p, v, d) for s, _, p, v, d in notes], 32, 0.02, 511, 511)
    return tokens, np.array([n[1] for n in notes], dtype=np.uint8)


def sounding(notes, t0, t1, step=0.05):
    """Mean number of non-drum notes sounding at times t0, t0 + step, ... < t1; notes = (onset, program, pitch,
    duration, velocity)."""
    ts = np.arange(t0, t1, step)
    if len(ts) == 0:
        return float('nan')
    on = np.array([n[0] for n in notes if n[1] != DRUM_PROGRAM])
    off = np.array([n[0] + n[3] for n in notes if n[1] != DRUM_PROGRAM])
    if len(on) == 0:
        return 0.0
    return float(((on[None, :] <= ts[:, None]) & (ts[:, None] < off[None, :])).sum(1).mean())


def midi_notes(midi):
    first = min(n.start for inst in midi.instruments for n in inst.notes)
    return sorted((n.start - first, DRUM_PROGRAM if inst.is_drum else inst.program, n.pitch, n.end - n.start,
                   n.velocity) for inst in midi.instruments for n in inst.notes)


def roundtrip(seeds, out, pool):
    rows, jobs = [], []
    for path in seeds:
        name = seed_name(path)
        midi = pretty_midi.PrettyMIDI(str(path))
        orig = out / 'original' / f'{name}.mid'
        orig.parent.mkdir(parents=True, exist_ok=True)
        if not orig.exists():
            shutil.copyfile(path, orig)
        if not orig.with_suffix('.mp3').exists():
            jobs.append(orig)
        tokens, programs = tokenize_tracks(str(path))
        rt = out / 'roundtrip' / f'{name}.mid'
        rt.parent.mkdir(parents=True, exist_ok=True)
        if not rt.exists():
            tokens_to_midi(*tokens.T.astype(int).tolist(), programs=programs.astype(int).tolist()).write(str(rt))
        if not rt.with_suffix('.mp3').exists():
            jobs.append(rt)
        cc64 = sum(1 for i in midi.instruments for c in i.control_changes if c.number == 64)
        orig_notes = midi_notes(midi)
        rt_notes = list(note_events(*tokens.T.astype(int).tolist(), programs=programs.astype(int).tolist()))
        end = max(n[0] for n in orig_notes)
        # onset drift: delta_time is quantized note by note against the real previous onset, so errors add up
        err = np.abs(np.array(sorted(n[0] for n in orig_notes)) - np.array(sorted(n[0] for n in rt_notes)))
        row = dict(seed=name, music_s=round(max(n[0] + n[3] for n in orig_notes), 1),
                   file_s=round(__import__('mido').MidiFile(str(path)).length, 1),
                   notes_midi=len(orig_notes), notes_tokens=len(tokens),
                   tokens_piano_model=len(tokenize_midi(str(path))), cc64=cc64,
                   programs_declared=declared_programs(path),
                   programs_tokenized=' '.join(sorted({prog_name(p) for p in programs.tolist()})),
                   dur_clipped=int((tokens[:, 2] >= 511).sum()), gap_clipped=int((tokens[:, 3] >= 511).sum()),
                   onset_err_ms=round(1000 * float(np.mean(err)), 1), onset_err_max_ms=round(1000 * float(np.max(err)), 1),
                   mean_dur_s=round(float(np.mean([n[3] for n in orig_notes])), 3),
                   mean_dur_rt_s=round(float(np.mean([n[3] for n in rt_notes])), 3),
                   poly=round(sounding(orig_notes, 0, end), 2), poly_rt=round(sounding(rt_notes, 0, end), 2))
        if cc64:
            ped = pedal_extended(midi)
            ptok, pprog = tokens_of(ped)
            pnotes = list(note_events(*ptok.T.astype(int).tolist(), programs=pprog.astype(int).tolist()))
            prt = out / 'roundtrip_pedal' / f'{name}.mid'
            prt.parent.mkdir(parents=True, exist_ok=True)
            if not prt.exists():
                tokens_to_midi(*ptok.T.astype(int).tolist(), programs=pprog.astype(int).tolist()).write(str(prt))
            if not prt.with_suffix('.mp3').exists():
                jobs.append(prt)
            row.update(mean_dur_pedal_s=round(float(np.mean([n[3] for n in pnotes])), 3),
                       poly_pedal=round(sounding(pnotes, 0, end), 2),
                       dur_clipped_pedal=int((ptok[:, 2] >= 511).sum()))
        rows.append(row)
        print(f"roundtrip {name}: {row}")
    list(pool.map(lambda p: render_mp3(p, SOUNDFONT), jobs))
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / 'roundtrip.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def prog_name(p):
    return 'drums' if p == DRUM_PROGRAM else f'{p}:{pretty_midi.program_to_instrument_name(p)}'


def declared_programs(path):
    """Program changes anywhere in the file (any track) per channel, as a GM player hears them."""
    import mido
    progs = {}
    for track in mido.MidiFile(str(path)).tracks:
        for msg in track:
            if msg.type == 'program_change':
                progs.setdefault(msg.channel, msg.program)
    used = set()
    for track in mido.MidiFile(str(path)).tracks:
        for msg in track:
            if msg.type == 'note_on' and msg.velocity > 0:
                used.add(msg.channel)
    return ' '.join(sorted({'drums' if ch == 9 else prog_name(progs.get(ch, 0)) for ch in used}))


# ---------------------------------------------------------------- generation

def generate(seeds, models, out, pool):
    from musicar.generation.piece import Generator, settings
    from musicar.hub import resolve
    for model in models:
        mdir = out / model
        mdir.mkdir(parents=True, exist_ok=True)
        log = mdir / 'samples.jsonl'
        done = set()
        if log.exists():
            done = {(r['seed'], r['variant']) for r in map(json.loads, log.read_text().splitlines())}
        todo = []
        for path in seeds:
            name = seed_name(path)
            if model in PIANO_ONLY and is_mi(name):
                continue
            n = len(tokenize_midi(str(path))) if model in PIANO_ONLY else len(tokenize_tracks(str(path))[0])
            variants = [('pfull', min(n, FULL_CAP))] if n <= 128 else [('p128', 128), ('pfull', min(n, FULL_CAP))]
            todo += [(path, name, v, k) for v, k in variants if (name, v) not in done]
        if not todo:
            print(f"{model}: nothing to do")
            continue
        gen = Generator(resolve(model), device='cuda', dtype='bf16')  # the released weights (Hub cache)
        renders = []
        for path, name, variant, n_prompt in todo:
            t0 = time.time()
            mi = is_mi(name) and model not in PIANO_ONLY
            args = settings(prompt=str(path), prompt_notes=n_prompt, sample_instruments=mi,
                            instruments='prompt' if mi else None, **GEN)
            pieces = gen.run(args)
            recs = []
            for k, piece in enumerate(pieces):
                mid = mdir / f'{name}_{variant}_{k}.mid'
                piece.midi().write(str(mid))
                renders.append(pool.submit(render_mp3, mid, SOUNDFONT))
                recs.append(dict(model=model, seed=name, variant=variant, k=k, n_prompt=n_prompt,
                                 new_notes=piece.new_notes, eos=piece.eos, label=piece.label, tokens=piece.tokens))
            with open(log, 'a') as f:
                f.writelines(json.dumps(r) + '\n' for r in recs)
            print(f"{model} {name} {variant} ({n_prompt} prompt notes): "
                  f"new notes {[r['new_notes'] for r in recs]}, eos {[r['eos'] for r in recs]}, "
                  f"{time.time() - t0:.0f} s", flush=True)
        for r in renders:
            r.result()  # raise a failed render here
        del gen
        import torch
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- the Space's defaults

# spaces/musicar/app.py as deployed on 2026-11-26 (live when Alex tried it): its MODELS table, slider defaults and
# run_model options. One request = one sample with its own seed, through musicar.generate like the Space
SPACE = {'musicar-L': dict(temperature=0.9, n_notes=1024, instruments='sample'),
         'checkpoints/big_107M': dict(temperature=0.9, n_notes=1024, instruments='piano'),
         'musicar-L-caption': dict(temperature=0.9, length=30.0, instruments='sample',
                                   text='a calm, slow and quiet piano piece')}  # the Description box's default
SPACE_PROMPT_NOTES, SPACE_SEEDS = 64, (1234, 1235, 1236, 1237)


class Capture:
    """Stands in for the Generator inside musicar.generate, keeping the Pieces (tokens, EOS) next to the MIDI."""

    def __init__(self, gen):
        self.gen, self.config, self.pieces = gen, gen.config, None

    def run(self, args, **kw):
        self.pieces = self.gen.run(args, **kw)
        return self.pieces


def space(seeds, models, out, pool):
    import musicar
    from musicar.generation.piece import Generator, GenerationError
    from musicar.hub import resolve
    for model in models:
        spec = SPACE[model]
        mdir = out / 'space' / model
        mdir.mkdir(parents=True, exist_ok=True)
        log = mdir / 'samples.jsonl'
        done = {(r['seed'], r['k']) for r in map(json.loads, log.read_text().splitlines())} if log.exists() else set()
        todo = [(p, seed_name(p), k, s) for p in seeds for k, s in enumerate(SPACE_SEEDS)
                if not (model in PIANO_ONLY and is_mi(seed_name(p))) and (seed_name(p), k) not in done]
        if not todo:
            print(f"space {model}: nothing to do")
            continue
        gen = Capture(Generator(resolve(model), device='cuda', dtype='bf16'))
        renders = []
        for path, name, k, seed in todo:
            t0 = time.time()
            options = dict(n_notes=spec.get('n_notes'), temperature=spec['temperature'], seed=seed,
                           instruments=spec['instruments'], prompt=str(path), prompt_notes=SPACE_PROMPT_NOTES,
                           keep_prompt=True, no_cuda_graph=False)
            if 'text' in spec:
                length = spec['length']
                options['n_notes'] = min(2048, int(length * 80) + 64)  # NOTES_PER_SECOND 80, cap 2,048
                onsets = sorted(n.start for i in pretty_midi.PrettyMIDI(str(path)).instruments for n in i.notes)
                if onsets[min(SPACE_PROMPT_NOTES, len(onsets)) - 1] - onsets[0] > 0.8 * length:
                    print(f"space {model} {name}: the Space refuses (prompt longer than 80% of {length:.0f} s)")
                    continue
                options.update(text=spec['text'], preset='f1', top_p=0.9, length_seconds=length,
                               length_after_prompt=False)
            try:
                midi = musicar.generate(gen, **options)
            except GenerationError as e:
                print(f"space {model} {name} seed {seed}: GenerationError {e}")
                continue
            piece = gen.pieces[0]
            mid = mdir / f'{name}_s{seed}.mid'
            midi.write(str(mid))
            renders.append(pool.submit(render_mp3, mid, SOUNDFONT))
            n_prompt = min(SPACE_PROMPT_NOTES, len(piece.tokens[0]) - piece.new_notes)
            rec = dict(model=f'space/{model}', seed=name, variant='p64', k=k, run_seed=seed, n_prompt=n_prompt,
                       new_notes=piece.new_notes, eos=piece.eos, stopped=piece.stopped, label=piece.label,
                       tokens=piece.tokens)
            with open(log, 'a') as f:
                f.write(json.dumps(rec) + '\n')
            progs = sorted(set(piece.tokens[4][n_prompt:]))
            print(f"space {model} {name} seed {seed}: {piece.new_notes} new notes, eos {piece.eos}, "
                  f"new-note programs {[prog_name(p) for p in progs]}, {time.time() - t0:.0f} s", flush=True)
        for r in renders:
            r.result()
        del gen
        import torch
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- seam numbers

def window_stats(notes, t0, t1):
    sel = [n for n in notes if t0 <= n[0] < t1]
    pitched = [n for n in sel if n[1] != DRUM_PROGRAM]
    span = max(t1 - t0, 1e-6)
    pitches = [n[2] for n in pitched]
    return dict(nps=len(sel) / span,
                pitch=float(np.mean(pitches)) if pitches else float('nan'),
                prange=float(np.percentile(pitches, 95) - np.percentile(pitches, 5)) if pitches else float('nan'),
                vel=float(np.mean([n[4] for n in sel])) if sel else float('nan'),
                poly=sounding(sel, t0, t1))


def loop_share(seq, max_period=32, min_copies=4, min_len=24):
    """Share of the notes inside a short loop: a stretch where every note equals the one `p` notes earlier
    (p <= max_period) for at least max(min_copies * p, min_len + p) notes."""
    n = len(seq)
    covered = np.zeros(n, bool)
    for p in range(1, max_period + 1):
        eq = [seq[i] == seq[i - p] for i in range(p, n)]
        i = 0
        while i < len(eq):
            if not eq[i]:
                i += 1
                continue
            j = i
            while j < len(eq) and eq[j]:
                j += 1
            if j - i + p >= max(min_copies * p, min_len + p):
                covered[i:j + p] = True
            i = j
    return float(covered.mean()) if n else 0.0


def prompt_copy_share(prompt_seq, new_seq, n=16):
    """Share of the new notes inside a run of >= n notes (pitch, delta_time, instrument) found verbatim in the
    prompt."""
    grams = {tuple(prompt_seq[i:i + n]) for i in range(len(prompt_seq) - n + 1)}
    covered = np.zeros(len(new_seq), bool)
    for i in range(len(new_seq) - n + 1):
        if tuple(new_seq[i:i + n]) in grams:
            covered[i:i + n] = True
    return float(covered.mean()) if len(new_seq) else 0.0


def seam_row(r):
    toks = r['tokens']
    notes = [list(e) for e in note_events(*toks[:4], programs=toks[4])]
    n_prompt = min(r['n_prompt'], len(notes))
    prompt, new = notes[:n_prompt], notes[n_prompt:]
    t_last = prompt[-1][0]
    t_first = prompt[0][0]
    before0 = max(t_first, t_last - WINDOW)
    b = window_stats(prompt, before0, t_last + 1e-6)
    onsets = sorted({round(n[0], 4) for n in prompt if n[0] >= before0})
    gaps = np.diff(onsets)
    med_ioi = float(np.median(gaps[gaps > 0])) if (gaps > 0).any() else float('nan')
    row = dict(model=r['model'], seed=r['seed'], variant=r['variant'], k=r['k'], n_prompt=n_prompt,
               new_notes=r['new_notes'], prompt_s=round(t_last, 2),
               seam_mp3_s=round(new[0][0], 2) if new else '', eos=r['eos'],
               early_eos=bool(r['eos'] and r['new_notes'] < GEN['max_new_tokens']))
    if not new:
        return row
    after_end = min(t_last + WINDOW, new[-1][0] + 1e-6)
    a = window_stats(new, t_last, after_end)
    gap = new[0][0] - t_last
    seq = [(p, int(round(dt)), prog) for p, dt, prog in zip(toks[0][n_prompt:], toks[3][n_prompt:], toks[4][n_prompt:])]
    # density runaway: densest 10 s of the continuation
    on = np.array([n[0] for n in new])
    max_nps = max(((on >= s) & (on < s + WINDOW)).sum() for s in on) / WINDOW
    ls = loop_share(seq)
    pseq = [(p, int(round(dt)), prog) for p, dt, prog in zip(toks[0][:n_prompt], toks[3][:n_prompt], toks[4][:n_prompt])]
    row.update(gap_s=round(gap, 3), med_ioi_s=round(med_ioi, 3),
               gap_ratio=round(gap / med_ioi, 2) if med_ioi == med_ioi and med_ioi > 0 else '',
               nps_before=round(b['nps'], 2), nps_after=round(a['nps'], 2),
               nps_ratio=round(a['nps'] / b['nps'], 2) if b['nps'] else '',
               pitch_before=round(b['pitch'], 1), pitch_after=round(a['pitch'], 1),
               pitch_shift=round(a['pitch'] - b['pitch'], 1),
               range_before=round(b['prange'], 1), range_after=round(a['prange'], 1),
               vel_before=round(b['vel'], 1), vel_after=round(a['vel'], 1), vel_shift=round(a['vel'] - b['vel'], 1),
               poly_before=round(b['poly'], 2), poly_after=round(a['poly'], 2),
               loop_share=round(ls, 2), runaway=ls >= 0.25, max_nps_10s=round(float(max_nps), 1),
               copy_prompt=round(prompt_copy_share(pseq, seq), 2))
    return row


def med(xs):
    xs = [x for x in xs if x != '' and x == x]
    return round(statistics.median(xs), 2) if xs else ''


def table(rows, keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    lines = ['| ' + ' | '.join(keys) + ' | n | gap ratio | notes/s ratio | |pitch shift| | |vel shift| | '
             'poly after/before | early EOS | runaway (loop >= 25%) | copied from prompt |',
             '|' + '---|' * (len(keys) + 9)]
    for key, rs in sorted(groups.items()):
        poly = med([r['poly_after'] / r['poly_before'] for r in rs if r.get('poly_before')])
        lines.append('| ' + ' | '.join(map(str, key)) + f" | {len(rs)} | {med([r.get('gap_ratio', '') for r in rs])} | "
                     f"{med([r.get('nps_ratio', '') for r in rs])} | "
                     f"{med([abs(r['pitch_shift']) for r in rs if 'pitch_shift' in r and r['pitch_shift'] == r['pitch_shift']])} | "
                     f"{med([abs(r['vel_shift']) for r in rs if 'vel_shift' in r])} | {poly} | "
                     f"{sum(r['early_eos'] for r in rs)} | {sum(bool(r.get('runaway')) for r in rs)} | "
                     f"{med([r.get('copy_prompt', '') for r in rs])} |")
    return '\n'.join(lines)


def seams(out, models):
    rows = []
    for model in models:
        for log in (out / model / 'samples.jsonl', out / 'space' / model / 'samples.jsonl'):
            if log.exists():
                rows += [seam_row(json.loads(line)) for line in log.read_text().splitlines()]
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / 'seams.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    md = ['# Seam tables (generated by tools/alex_seeds/run.py --steps seams)', '',
          f'Medians over samples; windows = last {WINDOW:.0f} s of the prompt vs first {WINDOW:.0f} s after its last '
          'onset. gap ratio = (first new onset - last prompt onset) / median prompt inter-onset gap. copied from prompt = '
          'share of the new notes inside >= 16-note runs (pitch, delta_time, instrument) found verbatim in the prompt.',
          '',
          '## Per model and prompt variant', '', table(rows, ['model', 'variant']), '',
          '## Piano vs MI seeds', '',
          table([dict(r, kind='MI' if is_mi(r['seed']) else 'piano') for r in rows], ['model', 'kind', 'variant']), '',
          '## Per seed', '', table(rows, ['seed', 'model', 'variant']), '']
    (out / 'tables.md').write_text('\n'.join(md))
    print(f"seams: {len(rows)} samples -> {out / 'seams.csv'}, {out / 'tables.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seeds', required=True, help="folder with the seed .mid files (untrusted data)")
    ap.add_argument('--out', default=str(ROOT / 'samples' / 'alex_seeds'))
    ap.add_argument('--models', default=','.join(MODELS))
    ap.add_argument('--steps', default='roundtrip,generate,seams')
    a = ap.parse_args()
    seeds = sorted(Path(a.seeds).glob('*.mid'))
    seeds = sorted(seeds, key=lambda p: (is_mi(seed_name(p)), seed_name(p)))  # piano seeds first
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in a.models.split(',') if m]
    steps = a.steps.split(',')
    with ThreadPoolExecutor(4) as pool:
        if 'roundtrip' in steps:
            roundtrip(seeds, out, pool)
        if 'generate' in steps:
            generate(seeds, models, out, pool)
        if 'space' in steps:
            space(seeds, models, out, pool)
    if 'seams' in steps:
        seams(out, models)


if __name__ == '__main__':
    main()
