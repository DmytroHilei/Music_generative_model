# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
A checkpoint as the Hub repos hold it (musicar/hub.py, read_checkpoint): model.safetensors (bf16, no pickle) and
config.json (library, model_args, dtype, iter_num, text_encoder), plus text_encoder.safetensors when the checkpoint
trained the top layers of its text encoder (train.py text_train_layers; read_checkpoint loads that file from next to
model.safetensors), caption_table_head.safetensors when the model has attribute tables (from the caption_table_head.pt next to
the checkpoint; with --bundle-encoder also caption_table_encoder.safetensors, the original weights of the trained encoder
layers, which the head reads), and model_bf16.pt itself (the repos keep it for the training code).

--bundle-encoder (CLaMP 3 only, MIT): text_encoder.safetensors holds the whole text tower in float32 (the frozen
layers from the C2 checkpoint, the trained ones from the model), so users don't download the 2.5 GB C2 checkpoint
(musicar.text.encoder.bundled_state). Needs the C2 checkpoint here (checkpoints/baselines/clamp3, MUSICAR_CLAMP3_PTH,
the musicar cache, or the Hub).

    python tools/checkpoints/export_hub.py checkpoints/enc_clamp3_t2_key/model_bf16.pt build/hub/musicar-L-caption \
        --bundle-encoder --block-size 2048
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from musicar.model.checkpoint import strip_compile_prefix, torch_load
from musicar.text.table_head import ENCODER_FILE, HEAD_FILE, HUB_FILE, export

LIBRARY = 'musicar (github.com/DmytroHilei/Music_generative_model)'
LABSE = 'sentence-transformers/LaBSE'
NEEDS = '0.3.5'  # the first release that loads other text encoders and text_encoder.safetensors
NEEDS_TABLES = '0.4.5'  # the first release that fetches the caption -> table head


def cast(state, dtype):
    return {k: (v.to(dtype) if v.is_floating_point() else v).contiguous() for k, v in state.items()}


def main(src, out, bundle_encoder=False, block_size=None):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ck = torch_load(src)
    state = {k: v for k, v in strip_compile_prefix(ck['model']).items() if not k.startswith('aux_')}
    save_file(cast(state, torch.bfloat16), str(out / 'model.safetensors'))
    args = dict(ck['model_args'], dropout=0.0)
    if block_size:  # a caption phase at 512 notes on a model that runs at 2,048 (the f1 preset's window)
        args['block_size'] = int(block_size)
    config = dict(library=LIBRARY, model_args=args, dtype='bfloat16', iter_num=ck.get('iter_num'))
    if args.get('text_dim'):
        config['text_encoder'] = args.get('text_encoder') or LABSE
    enc = ck.get('text_encoder_state') or {}
    original = {}  # the trained layers as they were: the caption -> table head reads the original tower
    if bundle_encoder:
        from musicar.text.encoder import CLAMP3, _clamp3_text_state
        assert config.get('text_encoder') == CLAMP3, f"--bundle-encoder is for CLaMP 3, not {config.get('text_encoder')}"
        full = cast(_clamp3_text_state(), torch.float32)
        unknown = sorted(set(enc) - set(full))
        assert not unknown, f'trained encoder tensors not in the C2 text tower: {unknown[:4]}'
        original = {k: full[k].clone() for k in enc}
        full.update(cast(enc, torch.float32))
        save_file(full, str(out / 'text_encoder.safetensors'))
        config['text_encoder_bundled'] = True
    elif enc:
        save_file(cast(enc, torch.bfloat16), str(out / 'text_encoder.safetensors'))
    elif (out / 'text_encoder.safetensors').exists():
        (out / 'text_encoder.safetensors').unlink()  # a frozen encoder: no stale file from an earlier export
    if config.get('text_encoder', LABSE) != LABSE or (out / 'text_encoder.safetensors').exists():
        config['requires_musicar'] = NEEDS  # older packages would run the model on LaBSE without a word
    (out / HUB_FILE).unlink(missing_ok=True)  # no stale head from an earlier export
    (out / ENCODER_FILE).unlink(missing_ok=True)
    if args.get('n_tab'):
        head = src.parent / HEAD_FILE
        assert head.exists(), f'{head}: missing, a model with attribute tables needs it (tools/caption_head/attach.py)'
        export(head, out / HUB_FILE)
        if original:
            save_file(original, str(out / ENCODER_FILE))
        config['requires_musicar'] = NEEDS_TABLES
    (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    if src.resolve() != (out / 'model_bf16.pt').resolve():
        shutil.copyfile(src, out / 'model_bf16.pt')
    for f in sorted(out.iterdir()):
        print(f'{f} ({f.stat().st_size / 1e6:.1f} MB)')
    print(f"iter {config['iter_num']}, text encoder {config.get('text_encoder', '-')}, "
          f"{len(enc)} trained encoder tensors{', whole tower bundled' if bundle_encoder else ''}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('src', help='training checkpoint (model_bf16.pt)')
    p.add_argument('out', help='folder to write the repo files into')
    p.add_argument('--bundle-encoder', action='store_true', help='CLaMP 3: the whole text tower in text_encoder.safetensors')
    p.add_argument('--block-size', type=int, help="model_args block_size of the release (default: the checkpoint's)")
    a = p.parse_args()
    main(a.src, a.out, a.bundle_encoder, a.block_size)
