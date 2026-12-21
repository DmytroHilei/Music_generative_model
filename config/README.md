# config/

Settings for training runs, generation and the app engine.

## How a training config works

A training config is a Python file of `name = value` lines that `train.py` executes over its own defaults (the
nanoGPT configurator, `musicar/training/configurator.py`). Several files stack left to right, then `--key=value`
arguments override single values:

    python train.py config/pretrain/pretrain.py config/smoke.py --max_iters=10

Later files are often *overlays*: they change a few values of the file before them and only make sense after it
(each file's header names what it is loaded after). The header of every file says what the run was for, how it was
launched and, for older runs, what it found.

## Folders

| Path | What |
|---|---|
| `pretrain/` | Pretraining from scratch: the scaling ladders, the block / optimizer checks and the long runs behind the released models. [README](pretrain/README.md) |
| `pilots/` | Short experiments on the 107M models (about 15 min to 4 h on the laptop GPU): multi-instrument growth, text control, section captions. [README](pilots/README.md) |
| `f1/` | F1, the caption run that made musicar-L-caption, and its follow-ups. [README](f1/README.md) |
| `generate/` | Link to `musicar/generation/presets/`: generation presets for `generate.py --config <name>` (TOML, shipped with the pip package) |
| `serve/engine.toml` | The app engine's settings (`python -m musicar.serve`) |
| `smoke.py` | One-minute sanity run, added after any training config. Its checkpoint folder is deleted when `train.py` exits (`KEEP_SMOKE=1` keeps it) |

## Words used in the file names and headers

| Word | Meaning |
|---|---|
| F1 | The first full text-control run of the 450M model (2026-10-27/28): musicar-L continued with caption, section and length inputs. Its result, after a short caption phase, is musicar-L-caption v1 |
| pilot | A short run on a 107M model that settles one question before a long run |
| caption phase | A short run at block 512 with many piece openings per step, so more steps see a caption at the start of a piece |
| section captions | Captions for each section of a piece (not only its opening), placed where the section starts |
| T2 | The text-input design in use: 16 prefix vectors from a frozen text encoder through a trained adapter |
| WSD | Learning-rate schedule: warmup, a long stable phase, a decay (cooldown) at the end |
| store | A pre-tokenized dataset in `data/cache/<name>` (`csv_path = 'store:...'`) |
| `*_local.py` | The same run on the laptop's local data and memory limits |
