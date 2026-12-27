# checkpoints/

Model weights on the local machine. Only this README is tracked; everything else here is git-ignored.
The released models are on the Hugging Face Hub, not here:

| Model | Hub repo | Load |
|---|---|---|
| musicar-L | `Dimitri-206265/musicar-L` | `musicar.from_pretrained('musicar-L')` |
| musicar-L-caption | `Dimitri-206265/musicar-L-caption` (v3; v2 under `v2-clamp3`, v1 under `v1-labse`) | `musicar.from_pretrained('musicar-L-caption')` |
| musicar-S-caption | `Dimitri-206265/musicar-S-caption` | `musicar.from_pretrained('musicar-S-caption')` |
| musicar-S | `Dimitri-206265/musicar-S` (v2; v1 under `v1`) | `musicar.from_pretrained('musicar-S')` |

## Layout

One folder per run, named after the run (`out_dir` of `train.py`). A run folder holds some of:

| File | What it is |
|---|---|
| `ckpt.pt` | Full resumable state: weights, optimizer, iteration (`--init_from=resume`) |
| `pre_cooldown.pt` | The same, saved just before the WSD cooldown starts |
| `model_bf16.pt` | Weights only, bf16. What evaluation, generation and further runs start from |
| `model_bf16_it<N>.pt` | Weights at iteration N (`--save_iters`) |
| `run.env` | Machine settings of a cloud run (`cloud/setup/preflight.py`) |

Large runs are moved to other disks and linked here by symlink, so a folder can point to a disk that is not mounted.
`caption_v2` links into the Hugging Face cache (version 2's released weights); `v3` is version 3 (`r0_pfinhl`, with `caption_table_head.pt` next to it).

## What is kept

- Kept: `model_bf16.pt` of every run that is a base for later runs or a released model, and the weights a generation
  preset points to.
- Deleted right after the run: test checkpoints (sweep arms, smoke runs, profiles) once their numbers are in the logs.
  A deleted run is reproduced from its config and commit, below.
- Smoke runs (`config/smoke.py`) write to a temporary `checkpoints/smoke_*` folder that is removed when `train.py`
  exits (`KEEP_SMOKE=1` keeps it).

## How each run is reproduced

| Folder | What | Reproduce |
|---|---|---|
| `long_450m` | musicar-L pretraining (28x1152, 8.3B notes, rented RTX 5090) | `config/pretrain/long_450m.py` through the cloud runbook (`cloud/README.md`) |
| `f1_plain512_long`, `f1_capphase`, `f1_local` | Stages of the F1 caption run (musicar-L-caption v1) | `config/f1/` (see its README) |
| `v2_A0` | 107M section-caption pilot, base of later text pilots | `config/pilots/section_v2.py` (see `config/pilots/README.md`) |
| `muon_<arm>_s<seed>` | 42M optimizer and block ablations (`base`, `polar`, `normuon`, `cautious`, `rms`, `indep`, `linear`, `learned`, `bf16`, `layernorm`, `gelu`, `no_qknorm`, `adamw_<lr>`) | `python tools/sweeps/muon_ab.py --arms <arm> --seeds <seed>` (recipe `config/pretrain/abl_2048_local.py`, ~25 min per run on an 8 GB laptop GPU) |
| `baselines/` | Other labs' models for the head-to-head | `eval/compare/h2h_baselines/README.md` |

Flags and defaults changed over time: before re-running an old config, check out the commit it was last used at
(`git log -- <config file>`).
