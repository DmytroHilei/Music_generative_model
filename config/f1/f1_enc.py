# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Encoder comparison of the F1 caption phase (2026-12-09), loaded after f1.py and f1_cap.py: the same phase (block
# 512, half the windows at piece starts, own WSD decay, 128 windows per step) without transposition, 1,200 it.
# Why no transposition: the loader transposes every window by up to +-5 semitones (aug_transpose '-5,5') while the
# caption keeps the file's key, so the key name was right in ~1 window in 11 and the model learned to ignore it:
# musicar-L-caption's exact key on the MidiCaps test captions is 0.042, at the shuffled floor (0.051; MIDI-LLM 0.317).
# The proper fix (2026-12-10): the loader moves the key name with the transposition (StoreCaptions.caption_shifted);
# the <arm>_key arms of cloud/campaigns/encoders/enc_all.sh turn transposition back on with --aug_transpose=-5,5.
# Arms (cloud/campaigns/encoders/enc_all.sh): the encoder (text_encoder, init from tools/text/adapter_distill.py for a new one) and
# text_train_layers (0 = frozen as in every run so far).
#   python train.py config/f1/f1.py config/f1/f1_cap.py config/f1/f1_enc.py --init_ckpt=... --text_encoder=... \
#       --text_train_layers=2 --out_dir=checkpoints/enc_<arm> --batch_size=M --gradient_accumulation_steps=128/M
init_ckpt = 'checkpoints/f1/model_bf16.pt'   # the long run's final weights (before the released caption phase)
out_dir = 'checkpoints/enc_labse'
wandb_run_name = 'enc-labse'

aug_transpose = '0,0'
max_iters = 1200
lr_decay_iters = 1200
warmup_iters = 100
cooldown_frac = 0.3           # 1e-4 to it 840, then down to min_lr at 1,200
eval_interval = 300
save_every = 600              # model_bf16_it600.pt kept (constant LR), model_bf16.pt = the last weights
text_encoder_lr_mult = 0.3    # trained encoder layers: 3e-5 peak
