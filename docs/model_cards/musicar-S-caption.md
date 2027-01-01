---
license: cc-by-nc-sa-4.0
base_model: Dimitri-206265/musicar-S
datasets:
- Metacreation/GigaMIDI
- loubb/aria-midi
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

# musicar-S-caption

Writes multi-instrument MIDI from a caption in English or Ukrainian, and ends near the length you ask for.
119M parameters: a quarter of [musicar-L-caption](https://huggingface.co/Dimitri-206265/musicar-L-caption), 2.5 times as fast on a laptop GPU.

```bash
pip install -U "musicar[text] @ git+https://github.com/DmytroHilei/Music_generative_model"
```

```python
import musicar
model = musicar.from_pretrained("Dimitri-206265/musicar-S-caption")
midi = musicar.generate(model, text="a calm jazz piano trio in D minor", preset="caption_v3", length_seconds=60)
midi.write("jazz.mid")
```

Needs musicar 0.4.5 and a GPU with 3 GB (a CPU works, slowly).

## Results

198 long captions from the MidiCaps test set, not used in training or tuning; one piece per caption, first 40 s.

| | **S-caption** | L-caption v3 | MIDI-LLM | Text2midi | real files |
|---|---|---|---|---|---|
| Exact key | 74% | 80% | 31% | 31% | 61% |
| Tempo | 62% | 62% | 39% | 32% | 60% |
| Named instruments | 69% | 69% | 66% | 43% | 83% |
| Caption match | 79% | 83% | 61% | 55% | 71% |

Key and tempo are estimated from the notes, so real files don't reach 100% either. Caption match uses this project's own
thresholds.

**Held-out loss: 2.151** nats per note, or 2.306 with the instrument (musicar-L-caption: 1.935 and 2.069). Lower is better.
Measured on captioned GigaMIDI files over 2,048-note windows. Many of those songs
have another version in the training data, so expect a higher loss on new music.

## Speed

| | Notes per second |
|---|---|
| Laptop RTX 5060 | 520 |
| Half an RTX Pro 6000 (the Space) | 160 |

One piece at a time. Band music plays at about 24 notes per second, solo piano at about 8.

## Architecture

musicar-L-caption's architecture at 14 blocks of width 768, 12 heads. Section 6 of the diagram shows the `caption_v3` preset. The CLaMP 3 text
encoder (278M) is not in the 119M.

[![Architecture of musicar-S-caption](https://huggingface.co/Dimitri-206265/musicar-S-caption/resolve/main/diagram.png)](https://huggingface.co/Dimitri-206265/musicar-S-caption/resolve/main/diagram.png)

## Training

1. **Base:** [musicar-S](https://huggingface.co/Dimitri-206265/musicar-S) version 2, taken before its final learning-rate cooldown.
2. **Captions:** 12,500 steps of 65,536 notes in 512-note windows on GigaMIDI and Aria-MIDI, with the captions of musicar-L-caption
   version 3. The [CLaMP 3](https://arxiv.org/abs/2502.10362) text encoder is trained along (top 2 layers).
3. **Healing pass over long context:** 300 steps in 8,192-note windows at a low learning rate (held-out loss 2.228 before, 2.151 after).

Learning rate 10⁻⁴, 3·10⁻⁵ in step 3; about 3 hours on one RTX 5090.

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

The settings are musicar-L-caption's, not tuned again for this model.

## Limits

- It adds instruments the caption doesn't name more often than musicar-L-caption.
- About 3 in 10 named instruments don't appear; thin or thick texture is often missed.
- Very vague captions can give repetitive pieces.

## Version and license

Version 1, 2026-12-27.

CC BY-NC-SA 4.0. The training notes are under non-commercial terms (Aria-MIDI, GigaMIDI); the captions use MidiCaps
(CC BY-SA 4.0) and XMIDI labels (no license stated). The CLaMP 3 text encoder is MIT-licensed (© 2025 Sander Wood,
`LICENSE-clamp3.txt`).

```bibtex
@misc{hilei2026musicar,
  author       = {Dmytro Hilei},
  title        = {musicar: autoregressive symbolic music models},
  year         = {2026},
  howpublished = {\url{https://github.com/DmytroHilei/Music_generative_model}},
  note         = {musicar-S-caption}
}
```
