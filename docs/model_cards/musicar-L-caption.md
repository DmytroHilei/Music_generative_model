---
license: cc-by-nc-sa-4.0
base_model: Dimitri-206265/musicar-L
datasets:
- Metacreation/GigaMIDI
- loubb/aria-midi
- projectlosangeles/Discover-MIDI-Dataset
- amaai-lab/MidiCaps
language:
- en
- uk
tags:
- music
- midi
- symbolic-music
- music-generation
- text-to-midi
- multi-instrument
- transformer
- autoregressive
- classifier-free-guidance
- pytorch
---

# musicar-L-caption

Writes multi-instrument MIDI from a caption in English or Ukrainian, and ends near the length you ask for.
477M parameters, one note at a time.

[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/Dimitri-206265/musicar)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DmytroHilei/Music_generative_model/blob/main/notebooks/musicar_colab.ipynb)

```bash
pip install -U "musicar[text] @ git+https://github.com/DmytroHilei/Music_generative_model"
```

```python
import musicar
model = musicar.from_pretrained("musicar-L-caption")
midi = musicar.generate(model, text="a calm jazz piano trio in D minor", preset="caption_v3", length_seconds=60)
midi.write("jazz.mid")
```

Needs musicar 0.4.5 and a GPU with 4 GB (a CPU works, slowly).

## Results

198 long captions from the MidiCaps test set, not used in training or tuning; one piece per caption, first 40 s.

| | **v3** | v2 | v1 | MIDI-LLM | Text2midi | real files |
|---|---|---|---|---|---|---|
| Exact key | **80%** | 60% | 4% | 31% | 31% | 61% |
| Tempo | **62%** | 41% | 25% | 39% | 32% | 60% |
| Named instruments | **69%** | 64% | 41% | 66% | 43% | 83% |
| Caption match | **83%** | 76% | 55% | 61% | 55% | 71% |
| Notes per second, at release | 145 | 145 | 95 | | | |
| Notes per second, musicar 0.4.8 | **195** | **195** | 165 | | | |

Key and tempo are estimated from the notes, so real files don't reach 100% either. Caption match uses this project's own
thresholds. Speed: one piece at a time on a laptop RTX 5060; not measured for the other systems. Version 2 is in musicar 0.3.10; its first
release (0.3.5) wrote 95.

**Held-out loss: 1.935** nats per note, or 2.069 with the instrument (v2: 1.914; musicar-S-caption: 2.151 and 2.306). Lower is
better. Measured on captioned GigaMIDI files over 2,048-note windows. Many of those songs
have another version in the training data, so expect a higher loss on new music.

## Speed

| | Notes per second |
|---|---|
| Laptop RTX 5060 | 195 |
| Half an RTX Pro 6000 (the Space) | 155 |

One piece at a time. Band music plays at about 24 notes per second, solo piano at about 8.

## Architecture

musicar-L with two caption adapters, length inputs and attribute tables: 28 blocks of width 1152, 18 heads. Section 6 of the diagram shows the
`caption_v3` preset. The CLaMP 3 text encoder (278M) is not in the 477M.

[![Architecture of musicar-L-caption](https://huggingface.co/Dimitri-206265/musicar-L-caption/resolve/main/diagram.png)](https://huggingface.co/Dimitri-206265/musicar-L-caption/resolve/main/diagram.png)

## Training

1. **Base:** [musicar-L](https://huggingface.co/Dimitri-206265/musicar-L), pretrained on GigaMIDI, Aria-MIDI and Discover MIDI.
2. **Captions:** 11,600 steps of 65,536 notes in 512-note windows. The [CLaMP 3](https://arxiv.org/abs/2502.10362) text encoder is
   trained along (top 2 layers), and tables of genre, key, tempo and instruments are filled from the caption.
3. **Healing pass over long context:** 300 steps in 8,192-note windows at a low learning rate. Step 2 sees only 512 notes at a
   time, which makes the model worse at longer pieces; this pass wins that back (held-out loss 1.985 before, 1.935 after).

8-bit AdamW at 10⁻⁴ (3·10⁻⁵ in step 3), about 6 hours on one RTX 5090. Captions: 265,555 files described by Gemma 4 E4B and Qwen
from their computed features, plus MidiCaps and templates; 30% are in Ukrainian.

## Sampling

The `caption_v3` preset:

| | |
|---|---|
| Guidance | 4 on the first 32 notes, then off |
| Temperature, top-p | 1.1, 0.96 |
| Repetition | light penalty after 16 repeated chords |
| Opening | pushed toward the named instruments and the stated tempo |
| Density, silence | held near 40 notes per second at most, no gap over 4 s |
| Length | no ending before 85% of the request, stop at 120% |

The settings come from a search on 300 captions outside the test set. The final model was chosen with a blind listening test.

## Limits

- About 3 in 10 named instruments don't appear, and chord progressions are not followed.
- Very vague captions can give repetitive pieces.
- Swing and triplet feels are pulled toward straight 16ths in the opening.

## Versions and license

Version 3, 2026-12-27. Earlier ones: `revision="v2-clamp3"`, `revision="v1-labse"`.
[All measurements and details](https://github.com/DmytroHilei/Music_generative_model/blob/main/docs/musicar-L-caption.md).

CC BY-NC-SA 4.0. The training notes are under non-commercial terms (Aria-MIDI, Discover MIDI, GigaMIDI); the captions use MidiCaps
(CC BY-SA 4.0) and XMIDI labels (no license stated). The CLaMP 3 text encoder is MIT-licensed (© 2025 Sander Wood,
`LICENSE-clamp3.txt`).

```bibtex
@misc{hilei2026musicar,
  author       = {Dmytro Hilei},
  title        = {musicar: autoregressive symbolic music models},
  year         = {2026},
  howpublished = {\url{https://github.com/DmytroHilei/Music_generative_model}},
  note         = {musicar-L-caption}
}
```
