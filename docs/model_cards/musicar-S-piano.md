---
license: cc-by-nc-sa-4.0
datasets:
- loubb/aria-midi
tags:
- music
- midi
- symbolic-music
- music-generation
- piano
- solo-piano
- transformer
- autoregressive
- pytorch
---

# musicar-S-piano

> **No longer public** since 2026-12-27: its Hugging Face repository is private, so the download commands below don't work any
> more. This card stays as a record.

A 107M-parameter transformer that writes solo-piano MIDI one note at a time. It is the earliest of the
project's four models, trained on one laptop GPU in 12.5 hours. For new work use
[musicar-L](https://huggingface.co/Dimitri-206265/musicar-L), which also plays solo piano and remembers four times
as many notes; this model stays as a small, fast base for experiments.

| Parameters | Context | Instruments | Inputs | License |
|---|---|---|---|---|
| 107M | 512 notes | piano only | optional MIDI prompt | CC BY-NC-SA 4.0 |

![Architecture of musicar-S-piano](../figures/base_107m_piano.png)

## Quick start

[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/Dimitri-206265/musicar)
in the browser, or [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DmytroHilei/Music_generative_model/blob/transformer-v2/notebooks/musicar_colab.ipynb)
on a free GPU.

```bash
pip install -U "git+https://github.com/DmytroHilei/Music_generative_model"
```

```python
import musicar
model = musicar.from_pretrained("musicar-S-piano")
musicar.generate(model, prompt="theme.mid", n_notes=1000, seed=1).write("continued.mid")   # continue a piano file
musicar.generate(model, n_notes=1000).write("piano.mid")   # without a prompt: works, but see below
```

```bash
musicar-generate --model musicar-S-piano --prompt theme.mid --max-new-tokens 1000 --output continued.mid
```

The download is about 0.2 GB. Each Python call prints its random seed; pass `seed=` to get the same piece again (the
command line uses seed 42 unless `--seed` is given). The model has no start-of-piece token, so without a prompt it
starts from a single artificial note, which it never saw in training; a prompt gives better results.

## What it does

- **Continues a solo-piano prompt** (the first 64 notes of the file unless `--prompt-notes` says otherwise).
- **Does not**: play other instruments, end a piece (it has no end token and writes until the note count runs out),
  read text, or remember more than its last 512 notes.

## Evaluation

One run. Teacher-forced cross-entropy on held-out windows of 512 notes, nats per note summed over time shift, pitch,
duration and velocity; lower is better. It measures how well the model predicts real music, not how its samples
sound. No generation benchmark was run on this model.

| Held-out set | Cross-entropy | Per attribute (Δt / pitch / duration / velocity) |
|---|---|---|
| Aria-MIDI validation (3,735 files) | **5.706** | |
| MAESTRO + GiantMIDI-Piano validation (612 files) | 6.987 | 1.259 / 1.434 / 2.473 / 1.821 |

- The project's smaller runs forecast 5.47 to 5.72 on Aria-MIDI before this run; 5.706 is at the upper end of that
  range.
- The last 20% of the steps, where the learning rate decays, took it from 5.979 to 5.706.
- These numbers cannot be compared with musicar-S or musicar-L, which are scored on 2,048-note windows of other
  validation sets.

## Model details

| | |
|---|---|
| Architecture | Decoder-only, 14 pre-norm blocks, width 768, 12 heads, learned positions (512), GELU MLP, LayerNorm. 106.84M parameters: trunk 99.11M, output heads 6.52M, embeddings 1.21M |
| Notes | One sequence position per note, on a 20 ms grid: time since the previous note's onset (512 steps), pitch (128), duration (512 steps), velocity (32 levels). Gaps and durations are capped at 10.22 s |
| Output heads | Four heads pick time shift → pitch → duration → velocity, each seeing the values already chosen |
| Special tokens, conditions | None: no start or end of piece, no instrument, no window conditions |
| Context | 512 notes, about a minute of piano music. Past it the window slides |
| Weights | bfloat16 |

## Training

| Dataset | Share of notes | What it is |
|---|---|---|
| Aria-MIDI, deduplicated ([arXiv:2504.15071](https://arxiv.org/abs/2504.15071)) | about 95% (550.8M notes, 367,318 files) | Piano transcribed from recordings; classical is its largest genre, then pop, soundtrack, jazz and rock |
| MAESTRO v3 and GiantMIDI-Piano, a curated subset | about 5% (31.4M notes, 7,723 files) | Classical piano |

Windows of 512 notes are drawn uniformly over the notes of files longer than 512 notes. Pitches are transposed by up
to ±5 semitones.

| | |
|---|---|
| Steps | 38,000 of 61,440 notes (120 windows × 512), from scratch: 2.33B notes, about 4 passes over the data |
| Objective | The sum of the four heads' cross-entropies |
| Optimizer | Muon for the blocks' weight matrices, AdamW for the rest; learning rate 10⁻³, weight decay 0.1 |
| Schedule | 400 warmup steps, constant, then decay to 0 over the last 20% of the steps |
| Precision | bf16 with fp8 matrix multiplies in the blocks |
| Hardware | One laptop RTX 5060 (8 GB), 12 h 27 min; finished 2026-09-30 |
| Config | `config/pretrain/big.py` |

## Limitations

- Short memory: 512 notes. In longer pieces, material from further back is forgotten.
- No start or end of piece: it does not end pieces by itself, and starting without a prompt is outside what it was
  trained on.
- It can fall into short loops: with temperature 0.85 and top-p 0.9, 10 of 24 continuations of whole test files did;
  in a second pass at temperature 0.9 without top-p none did.
- Classical-heavy data: MAESTRO and GiantMIDI-Piano are classical, and classical is Aria-MIDI's largest genre.
- Aria-MIDI is transcribed from recordings, so it carries transcription errors (missed, extra or mistimed notes) that
  the model learns as if they were music.
- Time is absolute (20 ms steps): no bars, beats or tempo. Pedal is ignored, so pedalled music is read with shorter
  notes than it sounds.
- Reading a MIDI file rounds note gaps one by one, so timing drifts over a long file, in prompts and in the training
  data alike.
- Output can reproduce passages from the training data; this was not measured for this model.

## Hardware

A CUDA GPU with 1 GB (0.33 GiB peak in bf16), or a CPU with about 1 GB of RAM. One piece at a time, a laptop RTX 5060
writes 628 notes per second (measured before musicar 0.3.6; not re-measured), the Space's GPU 717, and a laptop CPU
in float32 about 45 to 50. Solo piano runs at about 8 notes per second.

## Files

| File | What it is |
|---|---|
| `model.safetensors` + `config.json` | Weights and model settings (what `musicar.from_pretrained` loads) |
| `model_bf16.pt` | The training checkpoint, for the repository's scripts (`generate.py --checkpoint`, `train.py`) |
| `diagram.png` | The architecture diagram |

## License

CC BY-NC-SA 4.0. The training data are licensed for non-commercial use only (MAESTRO and Aria-MIDI under CC BY-NC-SA
4.0, GiantMIDI-Piano non-commercial), so the weights are released under the same non-commercial, share-alike terms.

## Citation

```bibtex
@misc{hilei2026musicar,
  author       = {Dmytro Hilei},
  title        = {musicar: autoregressive symbolic music models},
  year         = {2026},
  howpublished = {\url{https://github.com/DmytroHilei/Music_generative_model}},
  note         = {musicar-S-piano}
}
```

Please also cite Aria-MIDI ([arXiv:2504.15071](https://arxiv.org/abs/2504.15071)), MAESTRO and GiantMIDI-Piano.
