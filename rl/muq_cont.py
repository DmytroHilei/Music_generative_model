# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
MuQ-Eval gate rate on drift-eval continuations: 30 s from the first continuation note, rendered with FluidR3, scored by
MuQ-Eval A1 (MI). Failure = MI below the 10th percentile of the real continuations of the same openings.

  render (.venv-cuda, CPU):  rl/muq_cont.py render --eval-dir <eval_dpo out> [...] --pairs <eval pairs> --out <dir>
  score (grader venv, GPU):  HF_HOME=<usb>/grader_check/hf <grader venv>/bin/python rl/muq_cont.py score --out <dir> \
                                 --muqeval-src <usb>/grader_check/src_muqeval/MuQ-Eval-main

Own continuations come from <eval-dir>/midi/<i>.mid (opening + continuation, eval_dpo.py): read back through the
tokenizer, the window starts at the onset of note --prompt-notes. Real ones: opening + chosen of the eval pairs, the
same way. Writes <out>/muq.csv (set, i, MI) and <out>/muq.json (per set: mean MI, failure rate).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FONT = '/usr/share/sounds/sf2/FluidR3_GM.sf2'


def cont_window(notes, n_prompt, length=30.0):
    notes = sorted(notes)
    if len(notes) <= n_prompt:
        return []
    t0 = notes[n_prompt][0]
    return [(t - t0, p, k, min(d, length - (t - t0)), v) for t, p, k, d, v in notes[n_prompt:] if t - t0 < length]


def render(a):
    import numpy as np
    from eval.grader_check.clips import midi_notes
    from musicar.data.midi_io import note_events, notes_to_midi, render_mp3
    from rl.common import load_pairs
    out = Path(a.out)
    jobs = []
    for d in a.eval_dir:
        name = Path(d).name
        for f in sorted((Path(d) / 'midi').glob('*.mid')):
            jobs.append((name, int(f.stem), midi_notes(str(f))))
    z = load_pairs(a.pairs)
    for i in range(min(a.n, len(z['bos']))):
        o = z['prompt_tokens'][z['offsets'][i]:z['offsets'][i + 1]]
        t = np.concatenate([o, z['chosen'][i][:int(z['chosen_len'][i])]])
        notes = [list(e) for e in note_events(*[t[:, j].tolist() for j in range(4)], programs=t[:, 4].tolist())]
        jobs.append(('real', i, notes))
    for name, i, notes in jobs:
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        mp3 = d / f'{i:04d}.mp3'
        if mp3.exists() and mp3.stat().st_size:
            continue
        w = cont_window(notes or [], a.prompt_notes)
        if not w:
            continue
        mid = d / f'{i:04d}.mid'
        notes_to_midi(w).write(str(mid))
        render_mp3(mid, FONT)
        mid.unlink()
        if not mp3.exists() or mp3.stat().st_size == 0:
            raise RuntimeError(f'render failed: {mp3}')
    print(f'rendered {len(jobs)} clips into {out}')


def score(a):
    import numpy as np
    import torch
    import torchaudio
    sys.path.insert(0, str(ROOT / 'eval' / 'grader_check'))
    from score import load_audio, muqeval
    out = Path(a.out)
    clips = sorted((d.name, int(f.stem), f) for d in out.iterdir() if d.is_dir() for f in d.glob('*.mp3'))
    muq = muqeval(a.muqeval_src, 'cuda')
    res = []
    with torch.inference_mode():
        for k in range(0, len(clips), a.batch):
            chunk = clips[k:k + a.batch]
            wins, owner = [], []
            for n, (_, _, f) in enumerate(chunk):
                wav, sr = load_audio(f)
                wav = torchaudio.functional.resample(wav.mean(0), sr, 24000)
                for w in range(3):
                    seg = wav[w * 240000:(w + 1) * 240000]
                    if len(seg) >= 24000 * 3:
                        wins.append(torch.nn.functional.pad(seg, (0, 240000 - len(seg))))
                        owner.append(n)
            if not wins:
                continue
            muq(torch.stack(wins).to('cuda'))
            mi = muq._last_expected_scores['MI'].float().flatten().cpu().numpy()
            for n, (s, i, _) in enumerate(chunk):
                v = [m for m, o in zip(mi, owner) if o == n]
                if v:
                    res.append((s, i, float(np.mean(v))))
    with open(out / 'muq.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['set', 'i', 'MI'])
        w.writerows(res)
    real = np.array([m for s, _, m in res if s == 'real'])
    floor = float(np.percentile(real, 10)) if len(real) else float('nan')
    summary = {'floor_real_p10': floor}
    for s in sorted({s for s, _, _ in res}):
        v = np.array([m for t, _, m in res if t == s])
        summary[s] = dict(n=len(v), mean_MI=float(v.mean()), fail=float((v < floor).mean()))
    (out / 'muq.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('phase', choices=['render', 'score'])
    p.add_argument('--eval-dir', nargs='*', default=[])
    p.add_argument('--pairs')
    p.add_argument('--n', type=int, default=200)
    p.add_argument('--prompt-notes', type=int, default=128)
    p.add_argument('--muqeval-src')
    p.add_argument('--batch', type=int, default=8, help='clips per MuQ batch (3 windows each)')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    render(a) if a.phase == 'render' else score(a)


if __name__ == '__main__':
    main()
