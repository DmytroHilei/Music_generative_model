# Usage

## The web page

[musicar-ivory.vercel.app](https://musicar-ivory.vercel.app) writes a piece from a caption in English or Ukrainian
and plays it while the notes arrive (piano roll, SoundFont playback, MIDI and MP3 download). The model runs on my
laptop GPU, so the page writes new pieces only while the laptop is on; it plays the sample pieces otherwise.

Writing pieces needs approval. Open a
[Request access](https://github.com/DmytroHilei/Music_generative_model/issues/new?template=access-request.yml) issue;
once it is labeled `approved`, open the page, go to Settings and press **Sign in with GitHub** with the same account.
Each browser signs in once and keeps its code; one person can have two pieces in progress at a time. Personal invite
links (`…/?invite=…`) work as well.

## Pretrained models

The four models are on Hugging Face under CC BY-NC-SA 4.0, one repository each, with the weights
(`model_bf16.pt` for the scripts here; `model.safetensors` + `config.json` without pickle) and a model card. The
validation numbers are on different sets and cannot be compared across rows:

| Model | Parameters | Context | Validation (nats / note) | Diagram |
|---|---|---|---|---|
| [musicar-L-caption](https://huggingface.co/Dimitri-206265/musicar-L-caption) | 477M (+ the CLaMP 3 text encoder, 278M) | 2,048 notes, caption (EN / UK), length | captioned GigaMIDI held-out 1.935 (version 2: 1.914, version 1: 1.898) | [png](figures/architecture.png) |
| [musicar-S-caption](https://huggingface.co/Dimitri-206265/musicar-S-caption) | 119M (+ the CLaMP 3 text encoder, 278M) | 2,048 notes, caption (EN / UK), length | captioned GigaMIDI held-out 2.151 | [png](figures/architecture_s.png) |
| [musicar-L](https://huggingface.co/Dimitri-206265/musicar-L) | 464M | 2,048 notes, 129 instruments | clean GigaMIDI 1.679 | [png](figures/base_450m.png) |
| [musicar-S](https://huggingface.co/Dimitri-206265/musicar-S) | 108M | 2,048 notes, 129 instruments | clean GigaMIDI 1.830 | [png](figures/base_108m.png) |

- **musicar-L-caption:** musicar-L after the caption fine-tune: follows a caption in English or Ukrainian and a
  length in seconds. Version 3 (2026-12-27) is the default; version 2 loads with `revision="v2-clamp3"`, version 1
  (`checkpoints/f1_cap`) with `revision="v1-labse"`.
- **musicar-S-caption:** the same fine-tune on the 108M model: a quarter of the size, about 2.5 times as fast on a laptop GPU. On 198 MidiCaps
  test captions it plays the named key in 74% (musicar-L-caption: 80%) and 69% of the named instruments (69%).
- **musicar-L:** multi-instrument with window conditions; the base of musicar-L-caption.
- **musicar-S:** musicar-L's recipe at 108M, on GigaMIDI and Aria-MIDI. Version 1 loads with `revision="v1"`.

Many held-out GigaMIDI songs have another version of the same song in the training data (95 of 200 sampled ones share more than
half of their melody with one), so these losses are lower than on new music.

```bash
hf download Dimitri-206265/musicar-L-caption --local-dir checkpoints/musicar-L-caption
.venv/bin/python generate.py --config caption_v3 --checkpoint checkpoints/musicar-L-caption/model_bf16.pt \
    --text "a calm jazz piano trio" --length-seconds 60 --output samples/calm_jazz.mid

hf download Dimitri-206265/musicar-L --local-dir checkpoints/musicar-L
.venv/bin/python generate.py --checkpoint checkpoints/musicar-L/model_bf16.pt --sample-instruments \
    --max-new-tokens 1000 --output samples/out.mid
```

The diagrams are `architecture.tex`, `architecture_s.tex`, `base_450m.tex` and `base_108m.tex` in [`docs/figures/`](figures) (each pair
shares one source), the cards are in [`docs/model_cards/`](model_cards). Each PNG is the `diagram.png` of its Hugging Face repository.

## Hardware and speed

Measured, one piece at a time, in notes per second:

| Model | Minimum | Laptop RTX 5060 | The Space's GPU (half an RTX Pro 6000) | Laptop CPU (Ryzen AI 9 HX 370, float32) |
|---|---|---|---|---|
| musicar-L-caption | 4 GB GPU in bf16, or about 6 GB of RAM | about 195 (`caption_v3` preset) | about 155 | |
| musicar-S-caption | 3 GB GPU in bf16 | about 520 (`caption_v3` preset) | about 160 | |
| musicar-L | 2 GB GPU (1.09 GiB peak) or about 3 GB of RAM | about 210 | about 240 | 14.3 |
| musicar-S | 1 GB GPU | about 615 | about 550 | about 50 |

By musicar version, on the laptop RTX 5060 (each caption model with its own preset):

| musicar | musicar-L | musicar-L-caption |
|---|---|---|
| before 0.3.5 | 125 | 95 (version 1) |
| 0.3.5 | 125 | 95 (version 2) |
| 0.3.10 | 185 | 145 (version 2) |
| 0.4.7 | 185 | 145 (version 3) |
| 0.4.8 | 210 | 195 (version 3) |

The Space's caption speeds were measured while guidance still ran both copies for the whole piece, so they are lower than now possible.
The first caption on a fresh GPU worker takes about 8 s longer on the Space. Real time needs
about 24 notes per second for multi-instrument music and about 8 for solo piano (the real continuations of the head-to-head). Nothing has been measured on a Raspberry Pi yet.

## The released models without the repo

In the browser: the [musicar Space](https://huggingface.co/spaces/Dimitri-206265/musicar) (all four models on ZeroGPU, a few free GPU minutes a day) and the
[Colab notebook](https://colab.research.google.com/github/DmytroHilei/Music_generative_model/blob/main/notebooks/musicar_colab.ipynb) (a free GPU for longer sessions). From Python or the command line:

```bash
pip install "git+https://github.com/DmytroHilei/Music_generative_model"                 # inference only
pip install "musicar[text] @ git+https://github.com/DmytroHilei/Music_generative_model"  # + the text encoder's packages
```

```python
import musicar
model = musicar.from_pretrained("musicar-S")   # musicar-L, musicar-S, musicar-L-caption, musicar-S-caption, user/repo
musicar.generate(model, n_notes=1000, seed=0).write("x.mid")      # a pretty_midi.PrettyMIDI
musicar.generate(model, prompt="song.mid", instruments=[0, 33, 128], num_samples=4, seed=1)   # a list of 4
caption = musicar.from_pretrained("musicar-L-caption")
musicar.generate(caption, text="a sad slow piano ballad", preset="caption_v3", length_seconds=60, n_notes=2048)
```

The weights come from the Hub (`model.safetensors` + `config.json`, cached by `huggingface_hub`). `generate()` takes
`generate.py`'s sampling, prompt and length options as keywords (`cfg_scale=2.5`); device and dtype go to
`from_pretrained`, `--config` is `preset=`, and the file options (`--output`, `--no-mp3`, `--soundfont`, `--threads`)
are command-line only. Its defaults: a random seed (printed with the run; pass `seed=` to repeat a piece), the preset's
length else 1000 notes, and `instruments="sample"`; `generate.py` keeps seed 42, 512 notes and piano unless
`--sample-instruments`. The command line is installed as `musicar-generate` (= `generate.py`, all options; `--model` =
`--checkpoint`), e.g. `musicar-generate --model musicar-S --max-new-tokens 1000 --output x.mid`; it renders an MP3 next
to the MIDI when fluidsynth, ffmpeg and the soundfont are installed and skips it otherwise (`--no-mp3`). Extra `[text]`:
the text encoder's packages for musicar-L-caption and `--text`. `[train]`, `[serve]` and `[all]` are for a clone of the repo (`pip install -e
".[all]"`, the same packages as `requirements.txt`); `--retrieve` and `--val-prompt` read the repo's data.

## Setup of the repo

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps -e .     # the musicar package
```

MP3 rendering needs `fluidsynth`, `ffmpeg` and a General MIDI soundfont (`fluid-soundfont-gm`).

## Training, sampling, dashboard

```bash
# train
.venv/bin/python train.py config/pretrain/long_450m.py

# sample with a preset
.venv/bin/python generate.py --config caption_v3 \
    --text "A melancholic pop rock song with drums, guitar and bass" \
    --length-seconds 60 --output samples/out.mid

# live dashboard of runs and jobs
.venv/bin/python tools/status.py

# whole-song structure metrics
.venv/bin/python -m musicar.eval.structure_eval --checkpoints checkpoints/a
```

## Generation presets

`generate.py --config NAME` loads `config/generate/NAME.toml`, a file of generate.py options (dashes or underscores),
so the long sampling settings don't have to be typed each time. Presets stack (`--config a --config b`, the later one
wins) and any flag given on the command line overrides them, e.g. `--config s50 --cfg-scale 2 --best-of 8`.
`config/generate` is a link to `musicar/generation/presets/`, so the installed package has them too (`preset="caption_v3"`).

| Preset | For |
|---|---|
| `caption_v3` | musicar-L-caption version 3 |
| `caption_v2`, `f1` | versions 2 and 1 |
| `caption`, `s50` | older pilots, not released |

What each one sets: [`docs/musicar-L-caption.md`](musicar-L-caption.md#all-generation-presets).

```bash
.venv/bin/python generate.py --config f1 --text "A melancholic pop rock song with drums, guitar and bass" \
    --length-seconds 60 --output samples/f1.mid
.venv/bin/python generate.py --config caption --text "..." --num-samples 4 --output samples/caption.mid
.venv/bin/python generate.py --config s50 --text "..." --num-samples 4 --output samples/s50.mid
```

A new preset is one more `.toml` file in `config/generate/`; unknown option names and invalid values are refused.

## Layout

Entry points at the root:

- `train.py` — training (nanoGPT-style configs: `python train.py config/<group>/<run>.py --key=value`)
- `generate.py` — sampling: MIDI + MP3, prompts from files, validation sets or caption retrieval; `--config` presets

`musicar/` — the core package:

| Folder | Contents |
|---|---|
| `model/` | `gpt.py` (transformer, embeddings, cascade heads, KV cache), `checkpoint.py` (paths, loading into a grown model, saving), `rejected.py` (tested-and-rejected options: MoE, future heads, ...) |
| `training/` | `optim.py` (AdamW, AdamW8bit, Muon, LR schedule), `fp8.py` (torchao float8), `memory.py` (selective activation checkpointing, spilling to RAM), `configurator.py` (overrides for train.py) |
| `data/` | `loader.py` (tokenization, memory-mapped token stores, the dataset, window conditions), `midi_io.py` (tokens → MIDI, MIDI → MP3) |
| `text/` | `encoder.py` (the text encoders: CLaMP 3 text tower, LaBSE), `vocab.py` (EN + UK caption vocabulary), `captions.py` (per-file captions) |
| `generation/` | `sampling.py` (KV-cache decoding, CUDA graph, density / instrument / EOS / guidance controls), `piece.py` (generate.py as a library: Generator, note stream), `repetition.py` (the DRY repetition penalty), `retrieval.py` (`--retrieve`), `caption_match.py` (the caption match score), `settings_router.py` (generation settings from the seed song) |
| `serve/` | the app engine (`python -m musicar.serve`): `app.py` (/v1 HTTP API), `jobs.py` (queue, event streams), `tokens.py` (invite tokens: `python -m musicar.serve.tokens add / list / revoke`) |
| `eval/` | evaluations used during training and by the `eval/` scripts |
| `jobstatus.py` | progress files for the dashboard |

Other folders:

| Folder | Contents |
|---|---|
| `config/` | run configs: `pretrain/`, `pilots/`, `f1/`, `smoke.py` (stacks on any of them); `generate/` = generation presets (TOML); `serve/engine.toml` = the app engine's settings ([`config/README.md`](../config/README.md)) |
| `data/` | datasets, token stores and their metadata (see [`data/README.md`](../data/README.md)) |
| `data_prep/` | `sources/` (one script per dataset -> token stores), `stores/` (store operations), `census/` + `dedup/` + `retrain_dataset/` (data census, MinHash, the retrain dataset), `labels/` + `captions/` (label and caption tables), `audio/` (audio -> MIDI), `common/` (shared store / hash code); [`data_prep/README.md`](../data_prep/README.md) |
| `docs/` | experiment results (`experiments.md`), `head2head/` (raw comparison scores), `figures/` (the architecture and findings sheets, per-model diagrams, chart data), `model_cards/` (the Hugging Face model cards) |
| `eval/` | `settings/` (sampling sweeps, settings search), `compare/` (seeded comparisons, text control, sample statistics, the head-to-head with other open models), `probes/` (hidden-state probes, label coverage) |
| `tools/` | `status.py` (dashboard), `sweeps/` (training and decoding sweeps), `checkpoints/` (bf16 export, weight interpolation, checkpoint averaging) |
| `cloud/` | rented-GPU pipeline: `setup/` (instance setup, preflight), `run/` (launch, auto-resume, stop), `sync/` (Hugging Face Hub checkpoints and data), `status/`, `campaigns/` (one folder per job on a rented machine, with its runbook) |
| `bench/` | `hardware/` (training and inference throughput, GPU runners), `models/` (model-quality benchmark runs) |
| `tests/` | CPU tests per package area: `python tests/run.py [filter]` (or `pytest tests/`) |
| `web/` | the chat page (Next.js, deployed on Vercel); `lib/engine.ts` is its only engine client |
| `legacy/` | earlier LSTM and transformer versions |

`checkpoints/`, `logs/`, `samples/`, `results/` and the data caches are not tracked by git.
