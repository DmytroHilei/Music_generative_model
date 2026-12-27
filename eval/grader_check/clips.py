# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Shared clip helpers for the grader check: MIDI -> musicar note list (tokenizer round trip) -> 30 s window ->
MIDI -> one MP3 per soundfont. Notes are (onset s, program, pitch, duration s, velocity), program 128 = drums,
as musicar.data.midi_io.note_events yields them."""

import shutil
from pathlib import Path

from musicar.data.loader import DRUM_PROGRAM, tokenize_tracks
from musicar.data.midi_io import note_events, notes_to_midi, render_mp3

WINDOW = 30.0
SOUNDFONTS = {
    'fluidr3': '/usr/share/sounds/sf2/FluidR3_GM.sf2',
    'musescore': '/media/dmytro-hilei/40B0-A677/musicar/grader_check/soundfonts/MuseScore_General.sf3',
}


def midi_notes(midi):
    """MIDI (path or bytes) -> notes after musicar's tokenizer (20 ms grid, 32 velocity bins), or None."""
    out = tokenize_tracks(midi)
    if out is None:
        return None
    tokens, programs = out
    cols = [tokens[:, j].tolist() for j in range(4)]
    return list(note_events(*cols, programs=programs.tolist()))


def window(notes, length=WINDOW, start=None):
    """Notes with onset in [start, start + length), shifted to 0 and cut at the window's end; start None = the first
    note's onset."""
    if not notes:
        return []
    t0 = min(n[0] for n in notes) if start is None else start
    out = []
    for onset, prog, pitch, dur, vel in notes:
        if t0 <= onset < t0 + length:
            t = onset - t0
            out.append((t, prog, pitch, min(dur, length - t), vel))
    return sorted(out)


def stats(notes):
    """Simple note statistics, for the bias check."""
    if not notes:
        return dict(n_notes=0, density=0.0, n_programs=0, drums=0, mean_velocity=0.0, pitch_range=0, end=0.0)
    end = max(n[0] + n[3] for n in notes)
    tonal = [n for n in notes if n[1] != DRUM_PROGRAM]
    return dict(n_notes=len(notes), density=len(notes) / max(end, 1.0), n_programs=len({n[1] for n in notes}),
                drums=int(any(n[1] == DRUM_PROGRAM for n in notes)),
                mean_velocity=sum(n[4] for n in notes) / len(notes),
                pitch_range=(max(n[2] for n in tonal) - min(n[2] for n in tonal)) if tonal else 0, end=end)


def write_and_render(notes, clip_id, out_dir):
    """<out_dir>/midi/<id>.mid and <out_dir>/audio/<soundfont>/<id>.mp3 for every soundfont; returns the MIDI path."""
    out_dir = Path(out_dir)
    midi_path = out_dir / 'midi' / f'{clip_id}.mid'
    midi_path.parent.mkdir(parents=True, exist_ok=True)
    notes_to_midi(notes).write(str(midi_path))
    for name, sf in SOUNDFONTS.items():
        d = out_dir / 'audio' / name
        d.mkdir(parents=True, exist_ok=True)
        if (d / f'{clip_id}.mp3').exists():
            continue
        tmp = d / f'{clip_id}.mid'
        shutil.copyfile(midi_path, tmp)
        render_mp3(tmp, sf)
        tmp.unlink()
        mp3 = d / f'{clip_id}.mp3'
        if not mp3.exists() or mp3.stat().st_size == 0:
            raise RuntimeError(f'render failed: {mp3}')
    return midi_path
