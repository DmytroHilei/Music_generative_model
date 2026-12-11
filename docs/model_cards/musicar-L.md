---
license: cc-by-nc-sa-4.0
datasets:
- Metacreation/GigaMIDI
- loubb/aria-midi
- projectlosangeles/Discover-MIDI-Dataset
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

# musicar-L

A 464M-parameter transformer that writes multi-instrument MIDI one note at a time. It continues a MIDI file or starts
a piece on its own; it has no text input. It is the base of
[musicar-L-caption](https://huggingface.co/Dimitri-206265/musicar-L-caption), which adds captions and length control.

| Parameters | Context | Instruments | Inputs | License |
|---|---|---|---|---|
| 464M | 2,048 notes | 129 (128 General MIDI programs + drums) | optional MIDI prompt, instrument set, notes per second | CC BY-NC-SA 4.0 |

![Architecture of musicar-L](https://huggingface.co/Dimitri-206265/musicar-L/resolve/main/diagram.png)

## Quick start

[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/Dimitri-206265/musicar)
in the browser, or [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DmytroHilei/Music_generative_model/blob/transformer-v2/notebooks/musicar_colab.ipynb)
on a free GPU.

```bash
pip install -U "git+https://github.com/DmytroHilei/Music_generative_model"
```

```python
import musicar
model = musicar.from_pretrained("musicar-L")
musicar.generate(model, prompt="band.mid", n_notes=1000).write("continued.mid")   # keeps the prompt's band going
musicar.generate(model, prompt="band.mid", instruments=[0, 33, 128], seed=1).write("trio.mid")   # piano, bass, drums
musicar.generate(model, n_notes=1000).write("solo.mid")   # from the start: usually one instrument
```

```bash
musicar-generate --model musicar-L --sample-instruments --prompt band.mid --max-new-tokens 1000 --output continued.mid
```

The download is about 0.9 GB. Each Python call prints its random seed; pass `seed=` to get the same piece again (the
command line uses seed 42 unless `--seed` is given). A prompt is the first 64 notes of the file unless
`--prompt-notes` says otherwise. For music from a text caption, use
[musicar-L-caption](https://huggingface.co/Dimitri-206265/musicar-L-caption).

## What it does

- **Continues a MIDI prompt**, piano or band, and keeps the prompt's instruments. This is what it does best.
- **Starts from nothing** (the start-of-piece token): usually one instrument, even with an instrument list. For a
  band, continue a band file.
- **Controls**: the instruments allowed (`instruments=[0, 33, 128]`; 128 = drums), and two optional window
  conditions, the instrument set and the notes per second (`--cond-instruments`, `--cond-density`).
- **Ends pieces** on its own with an end-of-piece token; `--min-notes` forbids an early end.
- **Does not**: read text, follow a genre or mood, keep a form over more than 2,048 notes, or write tempo, pedal or
  other controller events.

## Evaluation

One seed per measurement. These numbers count properties of the notes, not how good the music sounds, and no
listening results are reported here.

**Cross-entropy** (teacher-forced, 2,048-note windows, nats per note summed over time shift, pitch, duration and
velocity; lower is better):

| Held-out set | Cross-entropy | Per attribute (Δt / pitch / duration / velocity) |
|---|---|---|
| Clean GigaMIDI validation | **1.679** | 0.170 / 0.367 / 0.644 / 0.497 |
| The same, both window conditions off | 1.681 | |
| Scaling-study windows (10% of the clean GigaMIDI test split) | 1.641 | 0.167 / 0.377 / 0.641 / 0.456 |
| Instrument head, clean GigaMIDI validation | 0.117 | |

"Clean" = without the files whose notes also occur in GigaMIDI's training split. The two sets are different files
scored with the same checkpoint; scaling-law figures in the code repository use 1.641. Before the learning-rate decay
(step 100,000) the first number was 1.876.

**Continuing real multi-instrument music** (96 clean GigaMIDI validation prompts of 128 notes with at least 3
instruments, up to 1,000 new notes; the other models at their authors' sampling settings, musicar-L at temperature
0.9). D = weighted gap to the real continuations of the same files in six statistics of density and instrument use,
lower = closer. It is also the score the project's own checkpoints were picked by, so it favours this model:

| Prompts | musicar-L | musicar-L-caption v1, no caption | [AMT large](https://huggingface.co/stanford-crfm/music-large-800k) | [SkyTNT tv2o-medium](https://huggingface.co/skytnt/midi-model-tv2o-medium) | [Music-Llama](https://huggingface.co/asigalov61/Music-Llama) |
|---|---|---|---|---|---|
| Parameters | 464M | 477M | 780M | 234M | 457M |
| all 96 | 0.144 | 0.179 | **0.097** | 0.280 | 0.561 |
| all 96, first 200 notes | **0.084** | 0.205 | 0.099 | 0.161 | 0.219 |
| no-drums folder, 65 | 0.137 | 0.200 | **0.094** | 0.286 | 0.485 |
| with-drums folder, 31 | 0.246 | **0.199** | 0.371 | 0.316 | 0.846 |
| the first 32 (all from the no-drums folder) | **0.121** | 0.218 | 0.289 | 0.314 | 0.357 |

No system leads every row. In a paired bootstrap over the prompts musicar-L is closer than AMT (the Anticipatory
Music Transformer, [arXiv:2306.08620](https://arxiv.org/abs/2306.08620)) in 26% of the draws over 1,000 notes and 59%
over 200, so the two cannot be ranked on D; it is closer than SkyTNT medium and Music-Llama in every draw. D is a gap
between means, so errors cancel over a wider set: AMT's 0.097 is below both of its groups' values.

**The same files scored with CLaMP 3** ([arXiv:2502.10362](https://arxiv.org/abs/2502.10362)), which played no part
in picking checkpoints. Each file's new notes are compared with the real continuation of the same prompt. Closeness =
cosine of the two embeddings; contrast = closeness minus the mean cosine to the other 95 real continuations; MRR =
reciprocal rank of the own real continuation among the 96:

| System | Closeness | Contrast | MRR | Contrast, first 200 notes | MRR, first 200 notes |
|---|---|---|---|---|---|
| **musicar-L** | **0.715** | **0.317** | **0.811** | **0.305** | **0.899** |
| musicar-L-caption v1, no caption | 0.597 | 0.213 | 0.563 | 0.254 | 0.747 |
| AMT large | 0.648 | 0.247 | 0.640 | 0.261 | 0.799 |
| SkyTNT tv2o-medium | 0.648 | 0.260 | 0.666 | 0.275 | 0.831 |
| Music-Llama | 0.583 | 0.200 | 0.537 | 0.235 | 0.697 |
| the prompt itself, scored as the continuation | 0.645 | 0.258 | 0.669 | 0.292 | 0.891 |
| another prompt's real continuation | 0.385 | -0.014 | 0.043 | -0.010 | 0.042 |

musicar-L is ahead of AMT and SkyTNT medium on closeness and contrast in all of 10,000 bootstrap draws, at both
lengths. The prompt alone scores about as well as AMT and SkyTNT medium, so this score rewards staying in the
prompt's style; over the first 200 notes musicar-L is barely above the prompt itself (MRR 0.899 vs 0.891).

**Continuing solo piano** (96 prompts from the project's held-out split of Aria-MIDI, which Aria may have seen in
training). With one instrument D measures only how close the note rate is to the real one:

| System | Parameters | Notes / s (real 8.31) | D | CLaMP 3 contrast | Contrast, first 200 notes |
|---|---|---|---|---|---|
| musicar-L | 464M | 9.19 | **0.035** | 0.211 | 0.181 |
| [Aria medium](https://huggingface.co/loubb/aria-medium-base) ([arXiv:2506.23869](https://arxiv.org/abs/2506.23869)) | 659M | 9.93 | 0.074 | **0.216** | **0.208** |

musicar-L's note rate is closer to the real one (in 93% of the draws). On CLaMP 3 the two are level over 1,000 notes
(musicar-L ahead in 33% of the draws) and Aria leads over the first 200 (99%).

[Moonbeam](https://huggingface.co/guozixunnicolas/moonbeam-midi-foundation-model) was run on the first 32 prompts only
(D 0.703). Its 1,024-note context is shorter than prompt + continuation, so it ran with a window restart that its
authors did not design; the number says little about the model. All tables, with bootstrap intervals:
[`docs/head2head/`](https://github.com/DmytroHilei/Music_generative_model/blob/transformer-v2/docs/head2head/README.md);
the same results as charts: [findings.png](https://huggingface.co/Dimitri-206265/musicar-L/resolve/main/findings.png).

## Model details

| | |
|---|---|
| Architecture | Decoder-only, 28 pre-norm blocks, width 1152, 18 heads, full attention, RoPE, QK-norm, SwiGLU, RMSNorm. 464.24M parameters: trunk 445.98M, output heads 16.28M, embeddings 1.99M |
| Notes | One sequence position per note, on a 20 ms grid: time since the previous note's onset (512 steps), instrument (129), pitch (128 + start and end of piece), duration (512 steps), velocity (32 levels). Gaps and durations are capped at 10.22 s. All tracks are merged in onset order; a drum note's pitch is the drum sound |
| Output heads | Five heads pick time shift → instrument → pitch → duration → velocity, each seeing the values already chosen |
| Window conditions | The window's instrument set and its notes per second (15 levels), added at every position; both can be "none" |
| Context | 2,048 notes: about 1.5 minutes of band music or 4 of solo piano. Past it the window slides |
| Weights | bfloat16 |

## Training

| Dataset | Share of windows | What it is |
|---|---|---|
| GigaMIDI ([arXiv:2502.17726](https://arxiv.org/abs/2502.17726)) | 0.4 | Multi-track MIDI collected from the web, its training split |
| Aria-MIDI, deduplicated ([arXiv:2504.15071](https://arxiv.org/abs/2504.15071)) | 0.3 | Piano transcribed from recordings |
| [Discover MIDI](https://huggingface.co/datasets/projectlosangeles/Discover-MIDI-Dataset) | 0.3 | A large MIDI collection, deduplicated against GigaMIDI and within itself |

The run saw 8.3B notes, which is about 4.6B different notes seen 1.8 times on average (Aria-MIDI about 4.5 times).
Pitches are transposed by up to ±5 semitones, drums excepted. Both window conditions are dropped in 15% of the
windows.

| | |
|---|---|
| Steps | 126,582 of 65,536 notes (32 windows × 2,048), from scratch |
| Objective | The sum of the five heads' cross-entropies |
| Optimizer | Muon for the blocks' weight matrices, AdamW for the rest; learning rate 10⁻³, weight decay 0.1 |
| Schedule | 1,000 warmup steps, constant, then decay to 0 over the last 20% of the steps |
| Precision | bf16 with fp8 matrix multiplies in the blocks |
| Hardware | One rented RTX 5090, about 41 h; finished 2026-10-05 |
| Config | `config/pretrain/long_450m.py` |

## Limitations

- Control is the prompt, the instrument list and the two window conditions. Nothing else can be asked for.
- Started without a prompt it usually stays with one instrument.
- Past 2,048 notes the window slides and earlier material leaves the context. Time is absolute, with no bars or beats,
  so long pieces lose their form.
- Sampling can run into very dense passages: on the 96 prompts above, 13% of its continuations ran above 40 notes per
  second (real continuations: 11%).
- It repeats itself about as much as real music at temperature 0.9 (14% of new notes inside an exact copy of 16 or
  more chords; real continuations 12%). With temperature 0.85 and top-p 0.9, 14 of 84 continuations of 12 test files
  copied half or more of their prompt; in a second pass at temperature 0.9 without top-p none did.
- Reading a MIDI file has two known faults, in prompts and in the training data alike: note gaps are rounded one by
  one, so timing drifts over a long file (0.4 to 0.7 s over the 12 test files), and instrument changes stored outside
  the note tracks are lost, so such files are read as piano. Pedal is ignored.
- The data lean toward Western popular and classical music in General MIDI. GigaMIDI's quality varies, and Aria-MIDI
  carries transcription errors that the model learns as if they were music.
- Output can reproduce passages from the training data.

## Hardware

A CUDA GPU with 2 GB in bf16 (Ampere or newer; 1.09 GiB peak); older GPUs such as Colab's T4 run in float32 with
about 3 GB. A CPU works with about 3 GB of RAM. One piece at a time, a laptop RTX 5060 writes 127 notes per second
(measured before musicar 0.3.6 made single-note attention faster; not re-measured), the Space's GPU 156, and a laptop
CPU (Ryzen AI 9 HX 370, float32) 14.3. Real multi-instrument music runs at about 24 notes per second, so the GPU
writes about 5× faster than the music plays and the CPU at about 0.6×.

## Files

| File | What it is |
|---|---|
| `model.safetensors` + `config.json` | Weights and model settings (what `musicar.from_pretrained` loads) |
| `model_bf16.pt` | The training checkpoint, for the repository's scripts (`generate.py --checkpoint`, `train.py`) |
| `diagram.png` | The architecture diagram |
| `findings.png` | The project's evidence sheet: the comparison above as charts, training curves |

## License

CC BY-NC-SA 4.0. The training notes are under non-commercial terms (Aria-MIDI CC BY-NC-SA 4.0, Discover MIDI CC
BY-NC-SA, GigaMIDI non-commercial), so the model is released under the same non-commercial, share-alike terms. Check
GigaMIDI's own terms before any reuse.

## Citation

```bibtex
@misc{hilei2026musicar,
  author       = {Dmytro Hilei},
  title        = {musicar: autoregressive symbolic music models},
  year         = {2026},
  howpublished = {\url{https://github.com/DmytroHilei/Music_generative_model}},
  note         = {musicar-L}
}
```

Please also cite GigaMIDI ([arXiv:2502.17726](https://arxiv.org/abs/2502.17726)), Aria-MIDI
([arXiv:2504.15071](https://arxiv.org/abs/2504.15071)) and
[Discover MIDI](https://huggingface.co/datasets/projectlosangeles/Discover-MIDI-Dataset).
