---
license: cc-by-nc-sa-4.0
datasets:
- Metacreation/GigaMIDI
- loubb/aria-midi
tags:
- music
- midi
- symbolic-music
- music-generation
- multi-instrument
- general-midi
- transformer
- autoregressive
- pytorch
---

# musicar-S

Continues piano or band MIDI, or starts a piece on its own. 108M parameters, one note at a time, no text input.

```bash
pip install -U "git+https://github.com/DmytroHilei/Music_generative_model"
```

```python
import musicar
model = musicar.from_pretrained("musicar-S")
musicar.generate(model, prompt="song.mid", n_notes=1000).write("continued.mid")
```

A 216 MB download; runs on a GPU with 1 GB, or a CPU.

## Results

Distance to the real continuations of 96 openings, over 1,000 new notes (lower is better). It compares density and instrument use, not how
good the music sounds.

| | **v2** | v1 | [musicar-L](https://huggingface.co/Dimitri-206265/musicar-L) (464M) |
|---|---|---|---|
| Band | 0.08 | 0.49 | 0.14 |
| Piano | 0.11 | 0.13 | 0.04 |

Version 2's lead over version 1 on band music is clear; its lead over musicar-L is within chance. On piano the two versions are level and
musicar-L is ahead. Held-out loss in nats per note, 2,048-note windows: GigaMIDI 1.830 (musicar-L 1.679, lower is better), Aria-MIDI 5.598.
Many held-out songs have another version of the same song in the training data, so the GigaMIDI losses are lower than on new music.

## Speed

| | Notes per second |
|---|---|
| Laptop RTX 5060 | 615 |
| Half an RTX Pro 6000 (the Space) | 550 |
| Laptop CPU (Ryzen AI 9 HX 370) | 50 |

One piece at a time. Band music plays at about 24 notes per second, solo piano at about 8.

## Architecture

musicar-L's architecture at 14 blocks of width 768, 12 heads: trunk 99.1M parameters, output heads 7.9M, embeddings 1.0M.

[![Architecture of musicar-S](https://huggingface.co/Dimitri-206265/musicar-S/resolve/main/diagram.png)](https://huggingface.co/Dimitri-206265/musicar-S/resolve/main/diagram.png)

## Training

From scratch on 2.9 billion notes: 75% GigaMIDI, 25% Aria-MIDI, transposed by up to ±5 semitones. 89,000 steps of 32,768 notes in 2,048-note windows;
Muon and AdamW at 10⁻³, falling to 0 over the last 20% of the steps. 4 h 42 min on one RTX 5090.

## Sampling

Temperature 0.9, as in the table. The model picks the instruments; `instruments=[0, 33, 128]` limits them (128 = drums).

## Limits

- Started without a prompt, it often plays piano alone; for a band, continue a band file.
- Up to 2,048 notes of context, no text (that is [musicar-S-caption](https://huggingface.co/Dimitri-206265/musicar-S-caption)), no tempo or pedal events.

## Versions and license

Version 2. Version 1, a piano model extended to other instruments: `revision="v1"`.

CC BY-NC-SA 4.0. The training notes are under non-commercial terms (GigaMIDI, Aria-MIDI).

```bibtex
@misc{hilei2026musicar,
  author       = {Dmytro Hilei},
  title        = {musicar: autoregressive symbolic music models},
  year         = {2026},
  howpublished = {\url{https://github.com/DmytroHilei/Music_generative_model}},
  note         = {musicar-S}
}
```

Please also cite GigaMIDI ([arXiv:2502.17726](https://arxiv.org/abs/2502.17726)) and Aria-MIDI
([arXiv:2504.15071](https://arxiv.org/abs/2504.15071)).
