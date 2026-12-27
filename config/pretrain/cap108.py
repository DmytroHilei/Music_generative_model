# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# 108M base for the "one cooldown or two" test of the caption phase (2026-12-23, context/retrain/caption_phase_todo.md run 3): the recipe
# of long_450m.py at the scaling study's 14x768 and its 32,768 notes per step, GigaMIDI + Aria, 27 notes per parameter:
#   89,000 steps = 2.92B notes; constant LR to step 71,200 (2.33B), then the WSD cooldown (0.58B)
# pre_cooldown.pt (step 71,200) starts the one-cooldown arms, model_bf16.pt (the end) the two-cooldown arm (cloud/run/r0_caption.sh
# ma / mb / mc). Loaded after long_450m.py:
#   python train.py config/pretrain/long_450m.py config/pretrain/cap108.py
out_dir = 'checkpoints/m108'
wandb_run_name = 'm108-base'
csv_path = 'store:data/cache/gigamidi,store:data/cache/aria'
source_weights = '0.75,0.25'    # ~ by size: 1.1 passes over GigaMIDI, 1.3 over Aria
val_extra = ''

n_layer = 14
n_embd = 768
n_head = 12

batch_size = 16
gradient_accumulation_steps = 1
max_iters = 89000
lr_decay_iters = 89000
cooldown_frac = 0.2
save_pre_cooldown = True
always_save_checkpoint = True   # model_bf16.pt = the last weights
ckpt_interval_min = 30.0
eval_interval = 4450            # 20 evaluations
eval_iters = 25
sample_eval_rows = 0
style_eval_songs = 0
