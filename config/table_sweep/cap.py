# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Table sweep caption phase (cloud/campaigns/table_sweep): every arm's pre_cooldown.pt -> the caption phase of the 108M m-arms
# (cloud/run/r0_caption.sh mb: 3,600 it at block 512, half the windows at piece starts, its own WSD decay) on the sweep's v1
# stores, with the no-Haiku captions and the same table layout for T0-T3 (genre,key,tempo,named; T4 adds the note tables).
# Loaded after config/f1/f1.py, f1_cap.py and f1_enc.py:
#   python train.py config/f1/f1.py config/f1/f1_cap.py config/f1/f1_enc.py config/table_sweep/cap.py --init_ckpt=checkpoints/ts_t1/pre_cooldown.pt
wandb_log = False
csv_path = 'store:data/sweep/stores/sweepgiga,store:data/sweep/stores/sweepgalaxy'
source_weights = '0.75,0.25'    # V3's labeled GigaMIDI / Aria balance: the captions are mostly on the GigaMIDI files
val_csv_path = 'store:data/sweep/stores/sweepgiga'
val_name = 'gigamidi'
val2_csv_path = 'store:data/sweep/stores/sweepgalaxy'
val2_name = 'galaxy'
val_extra = ''
grid = 'beat,bar,tempo,meter,pedal'
captions = 'data/sweep/labels'
caption_window = True
caption_free = 0.75
caption_rare = True
rare_files = 2
end_row_min = 64
tables = 'data/sweep/labels'
table_names = 'genre,key,tempo,named'
aug_transpose = '-5,5'
max_iters = 3600
lr_decay_iters = 3600
save_every = 0
