# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Grader check, step 2 (GPU, the grader venv, not .venv-cuda): every clip of a run scored by MuQ-Eval A1 and
Audiobox Aesthetics, per soundfont.

    HF_HOME=<usb>/grader_check/hf <grader venv>/bin/python eval/grader_check/score.py --run <run dir> \
        --muqeval-src <usb>/grader_check/src_muqeval/MuQ-Eval-main

MuQ-Eval A1 (zhudi2825/MuQ-Eval-A1; head MIT, MuQ weights CC-BY-NC 4.0): MI = predicted MusicEval overall musical
impression (1-5), mean over the three 10 s windows of the 30 s clip, 24 kHz mono, fp32 (MuQ NaNs in half precision).
Its TA head (text alignment) is left out: it gets no text here.
Audiobox Aesthetics (facebook/audiobox-aesthetics, CC-BY 4.0): CE content enjoyment, CU content usefulness, PC
production complexity, PQ production quality (1-10), its own 10 s windowing at 16 kHz.
Output: <run>/scores.csv (id, soundfont, muq_MI, abx_CE, abx_CU, abx_PC, abx_PQ).
"""

import argparse
import csv
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--run', required=True)
    p.add_argument('--muqeval-src', required=True)
    p.add_argument('--batch', type=int, default=8)
    return p.parse_args()


def stub_x_clip():
    """muq imports its MuLan text tower (x_clip -> torchvision) at package import; MuQ-Eval only uses the audio MuQ."""
    m, t = types.ModuleType('x_clip'), types.ModuleType('x_clip.tokenizer')
    t.tokenizer = types.SimpleNamespace(vocab_size=49408)
    m.tokenizer = t
    sys.modules.setdefault('x_clip', m)
    sys.modules.setdefault('x_clip.tokenizer', t)


def load_audio(path):
    data, sr = sf.read(str(path), dtype='float32', always_2d=True)
    return torch.from_numpy(data.T.copy()), sr  # (channels, samples)


def muqeval(src, device):
    stub_x_clip()
    sys.path.insert(0, str(src))
    from huggingface_hub import hf_hub_download
    from omegaconf import OmegaConf
    from src.model import MusicQualityModel
    base = OmegaConf.load(hf_hub_download('zhudi2825/MuQ-Eval-A1', 'base.yaml'))
    exp = OmegaConf.load(hf_hub_download('zhudi2825/MuQ-Eval-A1', 'config.yaml'))
    exp.pop('defaults', None)
    cfg = OmegaConf.merge(base, exp)
    model = MusicQualityModel(cfg)
    state = torch.load(hf_hub_download('zhudi2825/MuQ-Eval-A1', 'model_state_dict.pt'), map_location='cpu',
                       weights_only=False)
    state = state.get('model_state', state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not [k for k in missing if not k.startswith('encoder.encoder.')], missing
    assert not unexpected, unexpected
    return model.to(device).eval().float()


def main():
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    run = Path(args.run)
    ids = [r['id'] for r in csv.DictReader(open(run / 'manifest.csv'))]
    fonts = sorted(d.name for d in (run / 'audio').iterdir() if d.is_dir())
    jobs = [(i, f, run / 'audio' / f / f'{i}.mp3') for f in fonts for i in ids]
    print(f'{len(jobs)} renders ({len(ids)} clips x {fonts})', flush=True)

    muq = muqeval(args.muqeval_src, device)
    muq_scores = {}
    with torch.inference_mode():
        for k in range(0, len(jobs), args.batch):
            chunk = jobs[k:k + args.batch]
            wins, owner = [], []
            for n, (_, _, path) in enumerate(chunk):
                wav, sr = load_audio(path)
                wav = torchaudio.functional.resample(wav.mean(0), sr, 24000)
                for w in range(3):
                    seg = wav[w * 240000:(w + 1) * 240000]
                    if len(seg) >= 24000 * 3:  # skip windows under 3 s
                        wins.append(torch.nn.functional.pad(seg, (0, 240000 - len(seg))))
                        owner.append(n)
            muq(torch.stack(wins).to(device))
            mi = muq._last_expected_scores['MI'].float().flatten().cpu().numpy()
            for n, (i, f, _) in enumerate(chunk):
                muq_scores[(i, f)] = float(np.mean([m for m, o in zip(mi, owner) if o == n]))
            print(f'muq {k + len(chunk)}/{len(jobs)}', flush=True)
    del muq
    torch.cuda.empty_cache()

    from audiobox_aesthetics.infer import initialize_predictor
    abx = initialize_predictor()
    abx_scores = {}
    for k in range(0, len(jobs), args.batch):
        chunk = jobs[k:k + args.batch]
        batch = []
        for _, _, path in chunk:
            wav, sr = load_audio(path)
            batch.append({'path': wav, 'sample_rate': sr})
        for (i, f, _), row in zip(chunk, abx.forward(batch)):
            abx_scores[(i, f)] = row
        print(f'abx {k + len(chunk)}/{len(jobs)}', flush=True)

    with open(run / 'scores.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'soundfont', 'muq_MI', 'abx_CE', 'abx_CU', 'abx_PC', 'abx_PQ'])
        for i, f, _ in jobs:
            a = abx_scores[(i, f)]
            w.writerow([i, f, f'{muq_scores[(i, f)]:.4f}'] + [f'{a[x]:.4f}' for x in ('CE', 'CU', 'PC', 'PQ')])
    print(f'-> {run / "scores.csv"}')


if __name__ == '__main__':
    main()
