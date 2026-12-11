---
license: cc-by-nc-sa-4.0
base_model: Dimitri-206265/musicar-S-piano
base_model_relation: finetune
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

A 108M-parameter transformer that continues multi-instrument MIDI one note at a time. It is
[musicar-S-piano](https://huggingface.co/Dimitri-206265/musicar-S-piano) grown to 129 instruments and trained briefly
on band music. For new work use [musicar-L](https://huggingface.co/Dimitri-206265/musicar-L), which is larger and
trained far longer; this model stays as a small, cheap base for experiments.

| Parameters | Context | Instruments | Inputs | License |
|---|---|---|---|---|
| 108M | 2,048 notes | 129 (128 General MIDI programs + drums) | MIDI prompt | CC BY-NC-SA 4.0 |

![Architecture of musicar-S](https://huggingface.co/Dimitri-206265/musicar-S/resolve/main/diagram.png)

## Quick start

[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/Dimitri-206265/musicar)
in the browser, or [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DmytroHilei/Music_generative_model/blob/transformer-v2/notebooks/musicar_colab.ipynb)
on a free GPU.

```bash
pip install -U "git+https://github.com/DmytroHilei/Music_generative_model"
```

```python
import musicar
model = musicar.from_pretrained("musicar-S")
musicar.generate(model, prompt="song.mid", n_notes=1000).write("continued.mid")   # continue a MIDI file
musicar.generate(model, prompt="song.mid", instruments=[0, 33, 128], seed=1).write("trio.mid")   # piano, bass, drums
```

```bash
musicar-generate --model musicar-S --sample-instruments --prompt song.mid --max-new-tokens 1000 --output continued.mid
```

The download is 216 MB. Each Python call prints its random seed; pass `seed=` to get the same piece again (the
command line uses seed 42 unless `--seed` is given). Give it a prompt: the model has no start-of-piece token, so
without one it starts from a single artificial note and can write very dense passages.

## What it does

- **Continues a MIDI prompt**, piano or band (the first 64 notes of the file unless `--prompt-notes` says otherwise).
- **Instruments**: `instruments=[0, 33, 128]` limits the choice (128 = drums); on the command line `--instruments
  prompt` keeps to the prompt's own.
- **Does not**: start a piece well without a prompt, end a piece (it has no end token and writes until the note
  count runs out), read text, or take the window conditions that musicar-L has.

## Evaluation

One seed. Teacher-forced cross-entropy on held-out windows of 2,048 notes (200 per set), nats per note summed over
time shift, pitch, duration and velocity; lower is better. It measures how well the model predicts real music, not
how its samples sound. No generation benchmark was run on this model.

| Held-out set | musicar-S | Same recipe from scratch |
|---|---|---|
| GigaMIDI validation (not deduplicated) | 2.232 | 2.597 |
| Aria-MIDI validation | 5.819 | 6.931 |
| Instrument head, GigaMIDI validation | 0.218 | 0.258 |

- **2.232 is optimistic.** 54,209 of the 209,500 GigaMIDI validation files also occur in its training split (found
  after this run). It cannot be compared with musicar-L's 1.679, which is on the deduplicated validation.
- **5.819 cannot be compared with musicar-S-piano's 5.706**: at 2,048 notes the Aria-MIDI validation holds only its
  791 longest files, and the piano model was scored on 512-note windows of all files.
- **Growing vs scratch** compares equal steps of this stage (the run from scratch ended where the grown run was at
  about step 1,150), not equal total training: the grown model starts from the piano model's 2.33B notes.

## Model details

| | |
|---|---|
| Architecture | Decoder-only, 14 pre-norm blocks, width 768, 12 heads, RoPE, GELU MLP, LayerNorm. 107.93M parameters: trunk 99.11M, output heads 7.90M, embeddings 0.92M |
| Notes | One sequence position per note, on a 20 ms grid: time since the previous note's onset (512 steps), instrument (129), pitch (128), duration (512 steps), velocity (32 levels). Gaps and durations are capped at 10.22 s |
| Output heads | Five heads pick time shift → instrument → pitch → duration → velocity, each seeing the values already chosen |
| Special tokens, conditions | None: no start or end of piece, no window conditions |
| Context | 2,048 notes |
| Weights | bfloat16 |

## Training

| Dataset | Share of windows | What it is |
|---|---|---|
| GigaMIDI ([arXiv:2502.17726](https://arxiv.org/abs/2502.17726)) | 0.7 | Multi-track MIDI collected from the web (training split: 1.96B notes in 1.68M files) |
| Aria-MIDI, deduplicated ([arXiv:2504.15071](https://arxiv.org/abs/2504.15071)) | 0.3 | Piano transcribed from recordings (551M notes), kept in the mix so the piano is not forgotten |

Only files longer than 2,048 notes were used. Pitches are transposed by up to ±5 semitones, drums excepted.

| | |
|---|---|
| Start | The weights of musicar-S-piano. New: the instrument embedding and the instrument head, starting at zero so they change no prediction at first. The learned position table was replaced by RoPE, which does change the predictions (Aria-MIDI cross-entropy 11.8 at step 0, 6.35 after 250 steps) |
| Steps | 3,000 of 65,536 notes (32 windows × 2,048): 197M notes, about a tenth of one pass |
| Objective | The sum of the five heads' cross-entropies |
| Optimizer | Muon for the blocks' weight matrices, AdamW for the rest; learning rate 10⁻³, weight decay 0.1 |
| Schedule | 200 warmup steps, constant, then decay to 0 over the last 20% of the steps |
| Precision | bf16 with fp8 matrix multiplies in the blocks |
| Hardware | One laptop RTX 5060 (8 GB), 83 min; finished 2026-10-02 |
| Config | `config/pilots/pilot_mi.py` with `--init_from=finetune --init_ckpt=<musicar-S-piano>` |

## Limitations

- Short band training: 197M notes on multi-instrument data, against musicar-L's 8.3B.
- No start or end of piece: it does not end pieces by itself, and starting without a prompt is outside what it was
  trained on.
- Only files longer than 2,048 notes were used in this stage, so short pieces and loops are under-represented.
- Free instrument sampling may wander through many instruments. This was seen on a sibling checkpoint of the same
  recipe, not measured on this one; pass `instruments=` to hold the set.
- Time is absolute (20 ms steps): no bars, beats or tempo. Pedal is ignored.
- Reading a MIDI file has two known faults, in prompts and in the training data alike: note gaps are rounded one by
  one, so timing drifts over a long file, and instrument changes stored outside the note tracks are lost, so such
  files are read as piano.
- The data lean toward Western classical and popular music, and Aria-MIDI carries transcription errors that the model
  learns as if they were music.
- Output can reproduce passages from the training data; this was not measured for this model.

## Hardware

A CUDA GPU with 1 GB (0.35 GiB peak in bf16), or a CPU with about 1 GB of RAM. One piece at a time, a laptop RTX 5060
writes 432 notes per second (measured before musicar 0.3.6; not re-measured), the Space's GPU 326, and a laptop CPU
in float32 about 36 to 47. Real multi-instrument music runs at about 24 notes per second.

## Files

| File | What it is |
|---|---|
| `model.safetensors` + `config.json` | Weights and model settings (what `musicar.from_pretrained` loads) |
| `model_bf16.pt` | The training checkpoint, for the repository's scripts (`generate.py --checkpoint`, `train.py`) |
| `diagram.png` | The architecture diagram |

## License

CC BY-NC-SA 4.0. The model starts from weights trained on non-commercial data (MAESTRO and Aria-MIDI under CC
BY-NC-SA 4.0, GiantMIDI-Piano non-commercial) and is trained further on Aria-MIDI and GigaMIDI, so it is released
under the same non-commercial, share-alike terms. Check GigaMIDI's own terms before any reuse.

## Citation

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
