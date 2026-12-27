# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Caption vectors of <dir>/texts.jsonl (tools/caption_head/build_data.py) with the frozen text encoder the music
model uses (TextEncoder.encode: unit vectors, CLaMP 3 = mean over tokens) -> <dir>/emb.npy (float16, row order of
texts.jsonl). Sorted by length for batching; written in parts of --part texts (<dir>/emb_parts/), so a rerun
continues where it stopped.

    MUSICAR_CACHE=<folder with clamp3_c2_text.pt> python tools/caption_head/embed.py --dir results/caption_head
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from musicar.text.encoder import TextEncoder  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dir', required=True)
    p.add_argument('--encoder', default='clamp3')
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=10)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--part', type=int, default=20000)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    d = Path(a.dir)
    texts = [json.loads(l)['text'] for l in open(d / 'texts.jsonl')]
    order = np.argsort([len(t) for t in texts], kind='stable')
    parts = d / 'emb_parts'
    parts.mkdir(exist_ok=True)
    enc = TextEncoder(a.encoder, device=a.device)
    t0, done = time.time(), 0
    for s in range(0, len(order), a.part):
        f = parts / f'{s:07d}.npy'
        if f.exists():
            continue
        idx = order[s:s + a.part]
        vec = np.concatenate([enc.encode([texts[i] for i in idx[b:b + a.batch]]).cpu().numpy()
                              for b in range(0, len(idx), a.batch)]).astype(np.float16)
        np.save(str(f) + '.tmp.npy', vec)
        Path(str(f) + '.tmp.npy').rename(f)
        done += len(idx)
        print(f'{time.strftime("%H:%M")} {s + len(idx):,} / {len(order):,} ({done / (time.time() - t0):.0f} texts/s)',
              flush=True)
    emb = np.zeros((len(texts), enc.dim), np.float16)
    for s in range(0, len(order), a.part):
        emb[order[s:s + a.part]] = np.load(parts / f'{s:07d}.npy')
    np.save(d / 'emb.npy', emb)
    (d / 'emb.json').write_text(json.dumps(dict(encoder=a.encoder, n=len(texts), dim=enc.dim)))
    print('written', d / 'emb.npy', emb.shape)


if __name__ == '__main__':
    main()
