# MusicAutoregresiveModel

musicar writes MIDI one note at a time. It continues a MIDI file, or writes a piece from a caption in English or Ukrainian.

**Try it:** [web page](https://musicar-ivory.vercel.app) (runs on my laptop, new pieces need [access](https://github.com/DmytroHilei/Music_generative_model/issues/new?template=access-request.yml)) ·
[Hugging Face Space](https://huggingface.co/spaces/Dimitri-206265/musicar) ·
[Colab](https://colab.research.google.com/github/DmytroHilei/Music_generative_model/blob/main/notebooks/musicar_colab.ipynb)

## Quick start

```bash
pip install "musicar[text] @ git+https://github.com/DmytroHilei/Music_generative_model"
```

```python
import musicar

model = musicar.from_pretrained("musicar-L-caption")   # from a caption
midi = musicar.generate(model, text="a calm jazz piano trio in D minor",
                        preset="caption_v3", length_seconds=60)
midi.write("jazz.mid")

model = musicar.from_pretrained("musicar-L")           # continues a MIDI file
musicar.generate(model, prompt="song.mid", n_notes=1000).write("continued.mid")
```

All options, the command line, speeds and the presets: [`docs/usage.md`](https://github.com/DmytroHilei/Music_generative_model/blob/main/docs/usage.md).

## Pretrained models

| Model | Parameters | Starts from | Needs |
|---|---|---|---|
| [musicar-L-caption](https://huggingface.co/Dimitri-206265/musicar-L-caption) | 477M | a caption | 4 GB GPU |
| [musicar-S-caption](https://huggingface.co/Dimitri-206265/musicar-S-caption) | 119M | a caption | 3 GB GPU |
| [musicar-L](https://huggingface.co/Dimitri-206265/musicar-L) | 464M | a MIDI file, or nothing | 2 GB GPU |
| [musicar-S](https://huggingface.co/Dimitri-206265/musicar-S) | 108M | a MIDI file, or nothing | 1 GB GPU, or a CPU |

All play 128 instruments and drums, and remember 2,048 notes. Training, limits and losses are in the
[model cards](https://github.com/DmytroHilei/Music_generative_model/tree/main/docs/model_cards).

**Speed**, in notes per second, one piece at a time:

| | Laptop RTX 5060 | Half an RTX Pro 6000 | Laptop CPU |
|---|---|---|---|
| musicar-L-caption | 195 | 155 | |
| musicar-S-caption | 520 | 160 | |
| musicar-L | 210 | 240 | 14 |
| musicar-S | 615 | 550 | 50 |

Band music plays at about 24 notes per second, solo piano at about 8. Empty = not measured.

## Comparison with other open models

**Text to MIDI**, 198 long captions from the MidiCaps test set, not used in training or tuning:

| | **L-caption** | **S-caption** | MIDI-LLM | Text2midi | real files |
|---|---|---|---|---|---|
| Exact key | **80%** | 74% | 31% | 31% | 61% |
| Tempo | **62%** | **62%** | 39% | 32% | 60% |
| Named instruments | **69%** | **69%** | 66% | 43% | 83% |
| Caption match | **83%** | 79% | 61% | 55% | 71% |

Key and tempo are estimated from the notes, so real files don't reach 100% either. Caption match uses this project's own
thresholds.

**Continuing a MIDI file**, 96 prompts each: with several instruments, musicar-L is closer to the real continuation than AMT
large and SkyTNT medium by CLaMP 3, but by note statistics it can't be ranked against AMT. On solo piano it's about level with
Aria medium. Tables, method and limits: [`docs/comparison.md`](https://github.com/DmytroHilei/Music_generative_model/blob/main/docs/comparison.md).

## How it works

<a href="https://github.com/DmytroHilei/Music_generative_model/blob/main/docs/figures/architecture.png"><img src="https://raw.githubusercontent.com/DmytroHilei/Music_generative_model/main/docs/figures/architecture.png" width="380" alt="Diagram of musicar-L-caption (click for full size)"></a>

Each position is one note: time since the previous note, instrument, pitch, duration and velocity, picked one after another. A
caption goes through the CLaMP 3 text encoder and becomes a few vectors inside the note sequence. musicar-L was trained on 8.3B
notes in about 41 hours on one rented RTX 5090; most experiments ran on an 8 GB laptop GPU.

The parts in detail: [`docs/architecture.md`](https://github.com/DmytroHilei/Music_generative_model/blob/main/docs/architecture.md). What worked and what didn't:
[`docs/experiments.md`](https://github.com/DmytroHilei/Music_generative_model/blob/main/docs/experiments.md).

## Working with the code

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps -e .

.venv/bin/python train.py config/pretrain/long_450m.py    # train
.venv/bin/python tests/run.py                             # test
```

What is in each folder: [`docs/usage.md`](https://github.com/DmytroHilei/Music_generative_model/blob/main/docs/usage.md#layout).

## Licenses

The code is under the [MIT license](https://github.com/DmytroHilei/Music_generative_model/blob/main/LICENSE), with [parts from other projects](https://github.com/DmytroHilei/Music_generative_model/blob/main/THIRD_PARTY_LICENSES.md). The models are under
CC BY-NC-SA 4.0. The music samples and the training data are not covered by either: they keep their own terms (MAESTRO, GiantMIDI
and Aria-MIDI are non-commercial).
