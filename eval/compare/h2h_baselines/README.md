# eval/compare/h2h_baselines/

Adapters that run other labs' open MIDI models on the head-to-head prompts (`eval/compare/head2head.py`). Each adapter
writes `results/head2head/<task>/<system>/<prompt id>_<k>.mid`; `head2head.py score` then scores every system the same
way. Results and method: `docs/head2head/`.

The weights and the authors' code are not in the repo. They go to `checkpoints/baselines/<model>/` (git-ignored),
where the adapters look for them (`common.py`: `BASE`). The laptop copy was deleted after the comparison; set up
only the systems you need.

## Systems

| Adapter | System | Task | Authors' code -> `checkpoints/baselines/...` | Weights -> `checkpoints/baselines/...` | Python |
|---|---|---|---|---|---|
| `amt.py` | Anticipatory Music Transformer large (780M) | continuation | `github.com/jthickstun/anticipation` -> `amt/repo_anticipation` | Hub `stanford-crfm/music-large-800k` -> `amt/` | main `.venv` |
| `aria.py` | Aria medium, continuation fine-tune (659M) | piano continuation | `github.com/EleutherAI/aria` -> `aria/repo_aria`, `github.com/EleutherAI/aria-utils` -> `aria/repo_aria-utils` | `model-gen.safetensors` (from the Aria README) -> `aria/` | main `.venv` |
| `skytnt.py` | SkyTNT midi-model tv2o, `--model large` / `medium` | continuation | `github.com/SkyTNT/midi-model` -> `skytnt_large/repo_midi-model` | Hub `asigalov61/Music-Llama` -> `skytnt_large/pytorch_model.bin`; Hub `skytnt/midi-model-tv2o-medium` -> `skytnt_medium/model.safetensors` | main `.venv` |
| `midi_llm.py` | MIDI-LLM (Llama 3.2 1B) | text | uses `amt/repo_anticipation` for the AMT vocabulary | Hub `slseanwu/MIDI-LLM_Llama-3.2-1B` -> `midi_llm/` | main `.venv` |
| `moonbeam.py` | Moonbeam 839M | continuation | `github.com/guozixunnicolas/moonbeam-midi-foundation-model` -> `moonbeam/repo_moonbeam-midi-foundation-model` | `moonbeam_839M.pt` (from the Moonbeam README) -> `moonbeam/` | `env_moonbeam` |
| `text2midi.py` | Text2midi | text | `github.com/AMAAI-Lab/Text2midi` -> `text2midi/repo_Text2midi` | Hub `amaai-lab/text2midi` -> `text2midi/` | `env_text2midi` |
| `../h2h_clamp3.py` | CLaMP 3 (scorer, not a system) | scoring | `github.com/sanderwood/clamp3` -> `clamp3/repo_clamp3` (reference only, not run) | Hub `sander-wood/clamp3`, the C2 file named in `h2h_clamp3.py` (`WEIGHTS`) -> `clamp3/` | `env_clamp3` |

## Setup

Code and weights, e.g. Text2midi:

    mkdir -p checkpoints/baselines/text2midi
    git clone https://github.com/AMAAI-Lab/Text2midi checkpoints/baselines/text2midi/repo_Text2midi
    HF_HUB_DISABLE_XET=1 hf download amaai-lab/text2midi --local-dir checkpoints/baselines/text2midi

Moonbeam, Text2midi and CLaMP 3 pin library versions that clash with the main `.venv`, so each gets its own venv. It
reuses torch from the main `.venv` through a `.pth` file instead of a second CUDA build:

    python3 -m venv checkpoints/baselines/env_text2midi
    SP=$(checkpoints/baselines/env_text2midi/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
    .venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' > "$SP/main_venv.pth"
    checkpoints/baselines/env_text2midi/bin/pip install -r eval/compare/h2h_baselines/requirements-text2midi.txt

`.pth` paths are appended after the venv's own packages, so its pinned versions win. `env_moonbeam` installs the
authors' requirements and puts their transformers fork (`src/llama_recipes/transformers_minimal`) first on the path
(`moonbeam.py` does that); `env_clamp3` needs transformers and numpy.

## Run

Each adapter's docstring has its command and a smoke variant (`--prompts 1 ...`). The order of a full comparison
(prompts, our systems, the baselines, scoring) is in `eval/compare/head2head.py`.
