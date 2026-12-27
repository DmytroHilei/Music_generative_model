# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Grader check, step 2b (GPU, grader venv): TuneJury scores for every clip of a run, per soundfont.

    HF_HOME=<usb>/grader_check/hf <grader venv>/bin/python eval/grader_check/score_tunejury.py --run <run dir> \
        --tunejury-src <usb>/grader_check/src_tunejury/TuneJury-main

TuneJury (arXiv 2606.17006): an MLP trained on ~17.5K human A/B pairs (Music Arena, MusicPrefs, AIME, SongEval) over
frozen LAION-CLAP-Music + MERT-v1-330M embeddings.
  tj        tunejury.pt (CLAP audio + MERT + CLAP text, CC-BY-NC 4.0 via MERT), empty prompt (zero text vector,
            the paper's protocol for prompts unlike arena requests)
  tj_cap    the same head with the clip's caption as the prompt (C_caption / P_* clips only)
  tj_clap   the Apache-2.0 CLAP-audio-only head (input ablation A1)
Each score = mean over the three 10 s windows of the 30 s clip (CLAP's own non-fusion path would take a random
10 s crop). Output: <run>/tj_scores.csv (id, soundfont, tj, tj_cap, tj_clap).
"""

import argparse
import csv
import importlib.util
import re
import sys
import types
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


def stub_torchvision():
    """laion_clap imports torchvision for image transforms / dataset code it doesn't run on the audio path."""
    class Stub(types.ModuleType):
        def __getattr__(self, name):
            return type(name, (), {'__init__': lambda self, *a, **k: None})
    import importlib.machinery
    for name in ('torchvision', 'torchvision.ops', 'torchvision.ops.misc', 'torchvision.transforms',
                 'torchvision.datasets'):
        mod = Stub(name)
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
        sys.modules.setdefault(name, mod)


def head(src, path, input_dim, device):
    spec = importlib.util.spec_from_file_location('tj_model', Path(src) / 'tunejury' / 'model.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    h = mod.TuneJury(input_dim=input_dim)
    state = torch.load(path, map_location='cpu', weights_only=False)
    h.load_state_dict(state.get('state_dict', state))
    return h.to(device).eval()


def windows(path, sr_out, seconds=10.0):
    data, sr = sf.read(str(path), dtype='float32', always_2d=True)
    wav = torchaudio.functional.resample(torch.from_numpy(data.T.copy()).mean(0), sr, sr_out)
    n = int(seconds * sr_out)
    segs = [wav[i * n:(i + 1) * n] for i in range(3)]
    return [torch.nn.functional.pad(s, (0, n - len(s))) for s in segs if len(s) >= sr_out * 3]  # windows >= 3 s


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--tunejury-src', required=True)
    args = p.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    run, src = Path(args.run), Path(args.tunejury_src)

    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, Wav2Vec2FeatureExtractor  # before the stub: it probes for torchvision
    stub_torchvision()
    import laion_clap
    torch.manual_seed(0)
    np.random.seed(0)
    clap = laion_clap.CLAP_Module(enable_fusion=False, amodel='HTSAT-base')
    clap.load_ckpt(ckpt=hf_hub_download('lukewys/laion_clap', 'music_audioset_epoch_15_esc_90.14.pt'))
    clap.to(device).eval()
    mert_proc = Wav2Vec2FeatureExtractor.from_pretrained('m-a-p/MERT-v1-330M', trust_remote_code=True)
    mert = AutoModel.from_pretrained('m-a-p/MERT-v1-330M', trust_remote_code=True).to(device).eval()
    full = head(src, src / 'checkpoints' / 'tunejury.pt', 2048, device)
    clap_only = head(src, src / 'checkpoints' / 'input_ablation' / 'A1_clap_audio_only.pt', 512, device)

    clips = list(csv.DictReader(open(run / 'manifest.csv')))
    fonts = sorted(d.name for d in (run / 'audio').iterdir() if d.is_dir())
    rows = []
    with torch.no_grad():
        for k, c in enumerate(clips):
            m = re.fullmatch(r'(.*) \[seed \d+.*\]', c['label'], re.S)
            caption = m.group(1) if c['tier'] == 'C_caption' or c['tier'].startswith('P_') else ''
            text = (torch.tensor(clap.get_text_embedding([caption], use_tensor=False)[0]).float().flatten()
                    if caption else None)
            for f in fonts:
                path = run / 'audio' / f / f"{c['id']}.mp3"
                cw = windows(path, 48000)
                ca = torch.tensor(clap.get_audio_embedding_from_data(x=torch.stack(cw).numpy(), use_tensor=False)).float()
                ma = []
                for w in windows(path, 24000)[:len(cw)]:
                    inputs = mert_proc(w.numpy(), sampling_rate=24000, return_tensors='pt').to(device)
                    ma.append(mert(**inputs).last_hidden_state.mean(1).squeeze(0).float().cpu())
                ma = torch.stack(ma)
                zero = torch.zeros(len(cw), 512)
                s_tj = full(torch.cat([ca, ma, zero], -1).to(device)).mean().item()
                s_cap = (full(torch.cat([ca, ma, text.expand(len(cw), -1)], -1).to(device)).mean().item()
                         if text is not None else float('nan'))
                s_clap = clap_only(ca.to(device)).mean().item()
                rows.append([c['id'], f, f'{s_tj:.4f}', '' if text is None else f'{s_cap:.4f}', f'{s_clap:.4f}'])
            if k % 20 == 0:
                print(f'{k + 1}/{len(clips)}', flush=True)
    with open(run / 'tj_scores.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'soundfont', 'tj', 'tj_cap', 'tj_clap'])
        w.writerows(rows)
    print(f'-> {run / "tj_scores.csv"}')


if __name__ == '__main__':
    main()
