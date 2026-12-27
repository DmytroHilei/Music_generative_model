# config/f1/

F1 is the caption run of the 450M model: musicar-L's weights continued with caption, section and length inputs
(2026-10-27/28, rented RTX 5090). The cloud scripts that ran it are in `cloud/campaigns/f1/`.

| File | Loaded after | What | Outcome |
|---|---|---|---|
| `f1.py` | - | The F1 run itself: T2 text prefix (LaBSE), English + Ukrainian captions, section captions with the `s50_v2` recipe, length input | Base of every caption model since |
| `f1_cap.py` | `f1.py` | The caption phase after the run: block 512, half the windows at piece starts | `f1_cap` = musicar-L-caption v1 (Hub tag `v1-labse`) |
| `f1_enc.py` | `f1.py`, `f1_cap.py` | The caption phase with other text encoders, and the key fix (the key name in the caption moves with the transposition) | Arm `clamp3_t2_key` (CLaMP 3 text tower) = musicar-L-caption v2; also the harness of the R0 caption-path arms, of which `pfinhl` = v3 (`cloud/campaigns/v3_nohaiku`) |
| `f1_heal.py` | `f1.py`, `f1_cap.py`, `f1_enc.py` | Healing pass after v2's caption phase: 300 it at block 2048, low LR (`cloud/campaigns/encoders/heal.sh`) | Held-out CE 1.914 -> 1.891, 60 s length fixed; not shipped |
| `f1_local.py` | `f1.py` | F1 on the laptop (8 GB): local stores, micro-batch 1, text encoder on the CPU | Rehearsals and profiles only |
| `f1_gqa_s1.py` | `f1.py` | Stage 1 of a GQA conversion of the finished model, for the Raspberry Pi | Prepared, not used: F1 kept full attention |
