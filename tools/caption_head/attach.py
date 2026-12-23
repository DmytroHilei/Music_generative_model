"""Put a trained caption -> table head next to a checkpoint that has tables (MusicConfig.n_tab), with that model's
table layout, so generation fills the tables from --text by itself (musicar.generation.piece.Generator).

    python tools/caption_head/attach.py checkpoints/pilot_a4_gk --head results/caption_head/head.pt \
        --tables data/labels/aria_train.tables.npz

The layout is the run's --table_names (read from the checkpoint's config unless --table-names is given) with the
widths of those arrays in --tables (the training tables). Writes <checkpoint dir>/caption_table_head.pt.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from musicar.model.checkpoint import resolve_checkpoint  # noqa: E402
from musicar.text.table_head import NAMED, CaptionTableHead, attach  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('checkpoint')
    p.add_argument('--head', required=True)
    p.add_argument('--tables', required=True, help='a <store>.tables.npz the model was trained with (widths)')
    p.add_argument('--table-names', default=None, help="default: the checkpoint's --table_names")
    a = p.parse_args()
    path = Path(resolve_checkpoint(a.checkpoint))
    ck = torch.load(path, map_location='cpu', weights_only=False)
    n_tab = ck['model_args'].get('n_tab', 0)
    assert n_tab, f'{path}: this model has no tables'
    names = (a.table_names or (ck.get('config') or {}).get('table_names', '')).split(',')
    names = [n for n in names if n]
    z = np.load(a.tables)
    widths = [NAMED if n == 'named' else z[n].shape[1] for n in names]  # 'named' is read from the caption, no file has it
    assert sum(widths) == n_tab, f'layout {list(zip(names, widths))} does not add up to the model\'s {n_tab}'
    head = CaptionTableHead.load(a.head)
    out = attach(head, path.parent, names, widths)
    print(f'{out}: {list(zip(names, widths))}, encoder {head.encoder_name}, genres {list(head.genres)}')


if __name__ == '__main__':
    main()
