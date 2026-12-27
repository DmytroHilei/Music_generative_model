# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Healing pass after the version 2 caption phase (2026-12-10), loaded after f1.py, f1_cap.py and f1_enc.py: the
# 3,600 it at block 512 (enc_clamp3_t2_key) raised the held-out CE at block 2048 from 1.882 (F1 long run) to 1.914
# (v1 after 600 it: 1.898; the 1,200-it arms 1.901-1.904, with or without transposition), and pieces asked for 60 s
# (~600-800 notes, past the 512-note window) ended within 20% of the request less often (56% vs v1 81%; 30 s held).
# Here: 300 it at block 2048 with the same caption mix and the key fix, low LR (3e-5 after a 20-it warmup, 1 - sqrt
# down to 1e-6), 32 windows per step (65,536 notes, as in the phase). cloud/campaigns/encoders/heal.sh runs it and the card evals:
#   python train.py config/f1/f1.py config/f1/f1_cap.py config/f1/f1_enc.py config/f1/f1_heal.py \
#       --text_encoder=clamp3 --text_train_layers=2 --batch_size=M --gradient_accumulation_steps=32/M
init_ckpt = 'checkpoints/enc_clamp3_t2_key/model_bf16.pt'
out_dir = 'checkpoints/enc_clamp3_t2_heal'
wandb_run_name = 'enc-clamp3-t2-heal'
wandb_log = False             # no wandb key on the rented instance

block_size = 2048
aug_transpose = '-5,5'        # the key name moves with the notes (StoreCaptions.caption_shifted)

max_iters = 300
lr_decay_iters = 300
warmup_iters = 20
cooldown_frac = 0.9           # constant 3e-5 from it 20 to 30, then down to min_lr at 300
learning_rate = 3e-5          # adapters 10x, trained encoder layers 0.3x (f1.py / f1_enc.py multipliers)
min_lr = 1e-6
eval_interval = 150
save_every = 0
ckpt_interval_min = 0.0       # model_bf16.pt at the end is all the evals need
