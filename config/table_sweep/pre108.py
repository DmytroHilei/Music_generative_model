# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Table sweep (cloud/campaigns/table_sweep, 2026-12-25): which whole-piece tables go into Polyhymnia's pretraining. The 108M of
# cap108.py (14x768, 32,768 notes per step) on v1 stores with the five per-note grid inputs, as Polyhymnia: GigaMIDI (the
# final list's keep files, every captioned one among them) + Galaxy piano. Arms differ only in --table_names (run.sh).
# Each arm stops at its pre_cooldown.pt: 36,620 constant-LR steps = 1.2B notes, the base of the caption phase (mb showed
# that a caption phase from the state before the cooldown is the right base). Loaded after long_450m.py and cap108.py:
#   python train.py config/pretrain/long_450m.py config/pretrain/cap108.py config/table_sweep/pre108.py --table_names=genre,key
out_dir = 'checkpoints/ts_t0'
wandb_run_name = 'ts-t0'
wandb_log = False
csv_path = 'store:data/sweep/stores/sweepgiga,store:data/sweep/stores/sweepgalaxy'
source_weights = '0.6,0.4'      # by notes (README: store sizes); piano ~50% with the GigaMIDI piano files, as Polyhymnia
val_csv_path = 'store:data/sweep/stores/sweepgiga'
val_name = 'gigamidi'
val2_csv_path = 'store:data/sweep/stores/sweepgalaxy'
val2_name = 'galaxy'
val_extra = ''
grid = 'beat,bar,tempo,meter,pedal'
tables = 'data/sweep/labels'    # <store>.tables.npz of tools/pilots/build_tables.py --genre-npz --named --tempo
table_names = ''                # per arm: '' (T0), genre, genre,key, genre,key,tempo,named (+ the note tables in T4)
lr_decay_iters = 45775          # cooldown from 45,775 - int(0.2 x 45,775) = 36,620
max_iters = 36621               # the last step is 36,620: pre_cooldown.pt holds the state before it
cooldown_frac = 0.2
save_pre_cooldown = True
eval_interval = 4000
eval_iters = 25
ckpt_interval_min = 30.0
