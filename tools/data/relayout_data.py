# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
One-off move of a checkout's data/ from the flat layout (before 2026-12-21) to the sorted one of data/README.md.
Dry run by default; --apply moves. Renames inside one filesystem only, nothing is copied or deleted except the
symlink-only upload staging folder data/hf_upload. Run from the repo root with the app engine stopped:

    python tools/data/relayout_data.py                  # what would move
    systemctl --user stop musicar-engine && python tools/data/relayout_data.py --apply && \\
        systemctl --user start musicar-engine && systemctl --user restart musicar-dashboard

  data/<dataset>/                    -> data/datasets/<dataset>/   (gigamidi, aria, discover, midicaps, xmidi, pdmx,
                                                                    piast, giantmidi, maestro-v3.0.0)
  data/labels/<store>.<suffix>       -> data/labels/{source,computed,pseudo}/   (musicar/data/paths.py LABEL_KINDS)
  data/captions/<store>.<kind>.jsonl -> data/captions/<split>/                  (train / validation / test)
  data/captions/{templates_en,uk_labels}.json -> data/captions/bank/
  data/dicts/*                       -> data_prep/captions/resources/
  data/serve/*                       -> ~/.local/share/musicar/serve/   (the engine's tokens and admin key)
  data/hf_upload/manifest.json       -> logs/hf_upload_manifest.json; the rest of data/hf_upload (symlinks) removed
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from musicar.data.paths import LABEL_KINDS, split_of  # noqa: E402

DATASETS = ('gigamidi', 'aria', 'discover', 'midicaps', 'xmidi', 'pdmx', 'piast', 'giantmidi', 'maestro-v3.0.0')
CAPTION_KINDS = ('.uk.fixed.jsonl', '.uk.jsonl', '.free.jsonl')


def plan(data):
    moves = []
    for name in DATASETS:
        src, dst = data / name, data / 'datasets' / name
        if src.is_dir() and not src.is_symlink():
            clash = [p.name for p in src.iterdir() if (dst / p.name).exists()]
            if clash:
                print(f'skip {src}: {dst} already has {clash[:3]}')
                continue
            moves.append(('merge', src, dst))  # dst may exist with its tracked files (SOURCE.md, MAESTRO metadata)
    labels = data / 'labels'
    for p in sorted(labels.glob('*')) if labels.is_dir() else []:
        if p.is_dir():
            continue
        suffix = next((s for s in sorted(LABEL_KINDS, key=len, reverse=True) if p.name.endswith(s)), None)
        if suffix is None:
            print(f'leave {p} (unknown kind)')
            continue
        moves.append(('move', p, labels / LABEL_KINDS[suffix] / p.name))
    caps = data / 'captions'
    for p in sorted(caps.glob('*')) if caps.is_dir() else []:
        if p.is_dir():
            continue
        if p.name in ('templates_en.json', 'uk_labels.json'):
            moves.append(('move', p, caps / 'bank' / p.name))
            continue
        kind = next((k for k in CAPTION_KINDS if p.name.endswith(k)), None)
        split = split_of(p.name[:-len(kind)]) if kind else None
        if split:
            moves.append(('move', p, caps / split / p.name))
        else:
            print(f'leave {p} (no split in the name)')
    for p in sorted((data / 'dicts').glob('*')) if (data / 'dicts').is_dir() else []:
        moves.append(('move', p, ROOT / 'data_prep' / 'captions' / 'resources' / p.name))
    serve = Path('~/.local/share/musicar/serve').expanduser()
    for p in sorted((data / 'serve').glob('*')) if (data / 'serve').is_dir() else []:
        moves.append(('move', p, serve / p.name))
    staging = data / 'hf_upload'
    if staging.is_dir():
        if (staging / 'manifest.json').exists():
            moves.append(('move', staging / 'manifest.json', ROOT / 'logs' / 'hf_upload_manifest.json'))
        moves.append(('drop_links', staging, None))
    return moves


def drop_links(folder):
    """Remove a folder that holds only symlinks (and empty folders); refuse if it holds a real file."""
    real = [p for p in folder.rglob('*') if p.is_file() and not p.is_symlink()]
    if real:
        raise SystemExit(f'{folder} holds real files, not removed: {real[:3]}')
    shutil.rmtree(folder)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--apply', action='store_true')
    ap.add_argument('--data', default=str(ROOT / 'data'))
    a = ap.parse_args()
    moves = plan(Path(a.data))
    for op, src, dst in moves:
        print(f'{op:10s} {src} -> {dst}' if dst else f'{op:10s} {src}')
        if not a.apply:
            continue
        if op == 'drop_links':
            drop_links(src)
        elif op == 'merge':
            dst.mkdir(parents=True, exist_ok=True)
            for p in src.iterdir():
                if (dst / p.name).exists():
                    raise SystemExit(f'{dst / p.name} exists: stopped (nothing overwritten)')
                p.rename(dst / p.name)
            src.rmdir()
        else:
            if dst.exists():
                raise SystemExit(f'{dst} exists: stopped (nothing overwritten)')
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
    for d in ('dicts', 'serve'):
        p = Path(a.data) / d
        if a.apply and p.is_dir() and not any(p.iterdir()):
            p.rmdir()
    print(f"{len(moves)} moves {'done' if a.apply else 'planned (dry run; --apply to move)'}")


if __name__ == '__main__':
    main()
