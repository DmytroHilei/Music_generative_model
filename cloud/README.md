# cloud/: training on rented GPUs

Scripts that run training and evaluation on a rented GPU (vast.ai so far) and move data, weights and results through
the Hugging Face Hub. The laptop prepares and ships; the instance sets itself up, runs, uploads and stops itself.

| Path | What |
|---|---|
| `setup/` | `setup_instance.sh` (system packages, uv + Python 3.12 + `requirements-lock.txt`, GPU check, data, logins); `preflight.py` (checks, benchmark, budget, smoke tests, LR probe -> `run.env`) |
| `sync/` | `hub.py` (store list, repo names, sha256 manifests, loads `cloud/secrets.env`); `data.py` (dataset stores: `upload` from the laptop, `download` / `verify` on the instance); `ckpt.py` (checkpoints `push` / `pull` / `loop` / `status`, `results` upload, released `weights`, vast.ai auto-stop) |
| `run/` | What every run uses: `launch.sh` (start or resume detached), `run_resumable.sh` (crash-restart wrapper around train.py), `stop.sh` (graceful stop + final push), `restart_sync.sh` (restart only the Hub sync loop), `f1_ship.sh` / `enc_ship.sh` (laptop -> instance: code, secrets, weights, eval files) |
| `status/` | `status.sh` + `status_tables.py`: one-shot status of a run |
| `campaigns/` | One folder per multi-step job on a rented machine (F1, augmentation search, scaling study, encoder comparison), each with its runbook: [README](campaigns/README.md) |
| `secrets.env.example` | Template for `cloud/secrets.env` (git-ignored): HF token, wandb key, `AUTO_STOP` |

Hardware benchmarks (GH200, H100) are in `bench/hardware/`.

## Runbook: one long training run

The 450M multi-instrument pretraining run (`config/pretrain/long_450m.py`, released as musicar-L) on one rented RTX
5090, paid from a ~EUR 20 budget. Campaigns (`campaigns/`) reuse these steps.
Everything below was rehearsed end to end on the laptop on 2026-10-03 (fresh clone → setup → preflight → launch →
Hub sync → graceful stop → simulated host loss → pull → resume → finish → laptop pull → generate.py), so the
paid hours should go to training only.

```
laptop                               Hugging Face (private)                 vast.ai RTX 5090
──────                               ──────────────────────                 ────────────────
cloud/sync/data.py upload  ──41 GB──►     <you>/music-stores (dataset)  ──►      cloud/setup/setup_instance.sh
                                                                            cloud/setup/preflight.py --hours N
cloud/sync/ckpt.py pull    ◄──────────    <you>/long_450m-ckpt-a / -b   ◄──      cloud/run/launch.sh (train + sync every 60 min)
```

### 0. Once, on the laptop (before renting anything)

1. **Hugging Face login** with a *write* token (done 2026-10-03: user `Dimitri-206265`, fine-grained token with
   repo write; it can create/delete repos, checked):
   `.venv/bin/hf auth login`
2. **Upload the training data** (~41 GB, private dataset repo `<you>/music-stores`). Resumable: if it stops, run the
   same command again; finished stores are skipped and Xet re-sends only missing chunks of a half-uploaded file.
   ```
   .venv/bin/python cloud/sync/data.py upload        # first run hashes ~41 GB (a few minutes), then uploads
   ```
   It ends with `upload verified: all N files on <you>/music-stores`. Without that line, run it again.
   Stores: `gigamidi_train, aria_train, discover_train` (27% subset), `gigamidi_clean_validation, aria_validation,
   discover_validation`, `gigamidi_heldout_validation` (captioned val set; see `cloud/sync/hub.py`), plus their label
   tables from `data/labels` (`labels/`, `gigamidi_train.jsonl` built with
   `data_prep/labels/source/build_labels.py --index-split train` from offsets.npy only) and Ukrainian captions from
   `data/captions` (`captions/`); on the instance `data/labels` and `data/captions` link to them. A store no longer on
   the laptop keeps its entries from the Hub manifest, so the tables can be re-uploaded alone. Free HF accounts get
   100 GB private storage: data 43 GB + at most two checkpoints (~3 GB each) fits.
3. **wandb API key**: wandb.ai/authorize (copy it for step 2.4). Optional: without it, add `--no-wandb` to preflight
   and `EXTRA_ARGS="--wandb_log=False"` to launch.
4. **SSH key** for vast.ai: `ls ~/.ssh/id_ed25519.pub || ssh-keygen -t ed25519`, then paste the `.pub` content into
   vast.ai → Account → SSH Keys.

### 1. Rent the GPU (vast.ai console)

1. Account, add credit (EUR 20 ≈ $22).
2. Search → filters:
   - GPU: **RTX 5090**, 1x · rental type **On-Demand** (not interruptible)
   - **CUDA ≥ 13.0** (driver ≥ 580; the scripts install torch 2.14 + CUDA 13.0 wheels)
   - disk **≥ 150 GB** (data 41 + venv 6 + checkpoints + compile caches)
   - reliability ≥ 99% (≥ 99.5% for community hosts) · internet down ≥ 1000 Mbps
   - CPU ≥ 16 cores, RAM ≥ 32 GB
   - **max duration** of the offer longer than the planned run (hosts set an end date)
   - prefer **Secure Cloud / datacenter** if it costs ≤ ~10% more (a lost host costs ~1.5 GPU-hours to recover)
3. Template/image: any Ubuntu 22.04/24.04 image with SSH launch mode, e.g. the "NVIDIA CUDA" template. The scripts
   bring their own Python 3.12 and packages, so the image's Python/torch don't matter.
4. Note the price per hour P (USD) and your balance B. **Training hours to plan**:
   `H = (B − 2) / P − 1.5` (2 USD reserve for storage/egress, 1.5 h for setup + preflight). Example: B = 22, P = 0.40
   → H ≈ 48.

### 2. On the instance (SSH command from the console: `ssh -p <port> root@<ip>`)

```
tmux new -s run                    # optional, survives SSH drops (the run itself does not need it)
git clone https://github.com/DmytroHilei/Music_generative_model.git music && cd music
git checkout main                  # or the exact commit you tested
cp cloud/secrets.env.example cloud/secrets.env && nano cloud/secrets.env   # HF_TOKEN, WANDB_API_KEY, AUTO_STOP=1
bash cloud/setup/setup_instance.sh       # ~10 min: packages, data download + sha256 verify, accounts
.venv/bin/python cloud/setup/preflight.py --hours H      # ~15-20 min, see below
cloud/run/launch.sh                    # starts training + sync in the background; you can log out
```

`setup_instance.sh` is idempotent: if anything fails, fix it and run it again. It ends with `SETUP OK`.

`preflight.py` ends with `PREFLIGHT OK`. It:
- checks the GPU (fp8 matmul), free disk (≥ 20 GB), the verified data, wandb and Hub logins;
- benchmarks the model for (micro-batch, checkpointed blocks) settings and keeps the fastest that fits with 2 GB
  spare;
- computes `MAX_ITERS = H × 3600 × notes/s × 0.92 / 65,536` (the WSD cooldown is the last 20% of those steps, so it
  finishes inside the budget);
- smoke-tests the real config on the real data: 30 steps with evals and saves, resume, SIGTERM → graceful save
  (exit 143), a checkpoint push + pull through the Hub;
- LR probe: 300 steps at 1e-3 and 2e-3, keeps the better stable one (≈ 12 min);
- writes `checkpoints/long_450m/run.env` (all of the above), which `launch.sh` reads and every Hub push carries.

### 3. While it runs

- **wandb**: project `music-transformer`, run `long_450m` (val = `gigamidi_clean`, `val2` = aria, `discover/*`).
- **Status**: `ssh ... 'cd music && cloud/status/status.sh'`: progress, last evals, wrapper restarts, OOM retries, GPU,
  last Hub push.
- **What runs**: `cloud/run/run_resumable.sh` restarts train.py from the last local checkpoint (every 30 min) after a
  crash, up to 20 times; train.py retries a CUDA OOM step itself (free cache, then eager with activations in RAM);
  `cloud/sync/ckpt.py loop` pushes a newer checkpoint to the Hub every 60 min (alternating `-ckpt-a` / `-ckpt-b`).
- **The end**: train.py exits 0 → wrapper writes `DONE` → the sync loop pushes the final checkpoint and, with
  `AUTO_STOP=1`, stops the instance (GPU billing ends; disk storage is still billed until you destroy it).

### 4. After the run (laptop)

```
.venv/bin/python cloud/sync/ckpt.py status --run long_450m     # the newest checkpoint on the Hub, done: True
.venv/bin/python cloud/sync/ckpt.py pull --run long_450m       # -> checkpoints/long_450m/ (ckpt.pt, model_bf16.pt, ...)
```
Then **destroy the instance** in the vast.ai console (stopped instances still bill for disk). Keep the HF repos until
the checkpoint is safely on the laptop; the data repo can stay for a later run (or `hf repo delete`).

### 5. When something goes wrong

| situation | what to do |
|---|---|
| upload from home interrupted | run `cloud/sync/data.py upload` again |
| `setup_instance.sh` fails (network, missing gcc) | read the last lines, fix, run it again (it resumes) |
| preflight FAILED | the message says which check; nothing has been spent beyond setup time. `logs/preflight_train.log` has the smoke-run output |
| need to stop and resume later / elsewhere | `cloud/run/stop.sh` (SIGTERM → save → final push, no restart), later `cloud/run/launch.sh` on any machine that has the checkpoint |
| host disappeared / instance broken | new instance → steps 2.1–2.4 → `.venv/bin/python cloud/sync/ckpt.py pull` → `cloud/run/launch.sh` (no preflight: run.env comes from the Hub). Lost: ≤ 60 min of training + setup |
| budget will run out before the end | lower `MAX_ITERS` in `checkpoints/long_450m/run.env` (keep it above the current step / 0.8 so the cooldown still runs whole), `cloud/run/stop.sh`, `cloud/run/launch.sh` |
| crash loop (wrapper "giving up") | `tail -200 logs/long_450m.log`; the last Hub checkpoint is safe |
| AUTO_STOP did nothing | vast.ai didn't provide `CONTAINER_ID` / `CONTAINER_API_KEY` in this image: stop the instance in the console yourself |
| finish on the laptop instead | `ckpt.py pull`, then edit `run.env`: `MICRO=1 ACCUM=32 ACT_CKPT=-1` (450M fits 8 GB only like this, ~8.8k notes/s), `cloud/run/launch.sh` |

## Campaigns

F1, the augmentation search, the scaling-study queue and the encoder comparison have their runbooks in
`campaigns/<name>/README.md`. R0 (below) moves there when it finishes.

## R0: caption-path arms (cloud/run/r0_caption.sh, prepared 2026-12-20)

The F1 caption phase (1,200 it from the long run's weights, CLaMP 3, transposition +-5) once per arm, then per arm:
held-out CE at block 2048, text gain per position, the slot-distance probe, text_eval cfg 1 / 2 and the first 200
MidiCaps test captions. Plan and reading: `context/retrain/gh200_retrain.md` "R0". Default arms `c0 c1 c3a c4`
(baseline, slot LoRA with the trunk frozen, encoder top 6, genre / key tables); more with `ARMS=...` (header of the
script). Nothing comes from the laptop's USB disk: the long run's weights are pulled from the Hub (`f1-ckpt-a`, sha256
checked), the tables are built on the instance.

| # | where | command | time |
|---|---|---|---|
| 1 | vast.ai | one RTX 5090 with the filters of section 1, disk ≥ 100 GB; on it `curl -s ipinfo.io/country` (not CN) and `curl -sI https://huggingface.co \| head -1` | |
| 2 | laptop | `ssh -p PORT root@HOST 'git clone -b main https://github.com/DmytroHilei/Music_generative_model.git music'` | 1 min |
| 3 | laptop | `cloud/run/f1_ship.sh secrets -p PORT root@HOST` (HF token, wandb key, AUTO_STOP=1) | seconds |
| 4 | laptop, main checkout | `F1_WEIGHTS=hub cloud/run/enc_ship.sh -p PORT root@HOST` (MidiCaps eval files + `results/caption_head/head.pt`) | uplink |
| 5 | instance | `cd music && DATA_STORES=gigamidi_train,aria_train,gigamidi_clean_validation,aria_validation,gigamidi_heldout_validation bash cloud/setup/setup_instance.sh` | 20-55 min |
| 6 | instance | `mkdir -p logs && PRICE=<offer $/h> setsid nohup bash cloud/run/r0_caption.sh > logs/r0.log 2>&1 < /dev/null &` | ~10 h |
| 7 | instance | `bash cloud/run/r0_caption.sh watch` (dashboard; Ctrl-C leaves the run alone) | |
| 8 | laptop | `hf download <user>/r0-results --local-dir results/r0`, then destroy the instance | |

Time per arm from the 2026-12-09 / 10 encoder runs on a 5090: 1,200 it ~40 min (3,600 it took 2 h), the evals ~1 h 40
(the 200 MidiCaps generations ~1 h 30 of it; `H2H_PROMPTS=100` halves that), so ~2 h 20 per arm, plus ~30 min once
(F1 pull, adapter distillation ~10 min, tables, the micro-batch probe). Progress: the dashboard (`status` once,
`watch [secs]` refreshing: per arm the state, training percent and time left, the last training eval's CE / text /
early / table gains, then the eval numbers as they arrive; GPU, disk, time and cost left), also written every minute to
`results/r0/dashboard.txt` and uploaded with the results; details in `logs/r0.log` and `results/r0/steps.log`. Results
go to `<user>/r0-results` after every arm, and with `AUTO_STOP=1` the instance stops at the end. Starting the script again skips the training of arms whose weights and last step exist (their evals
run again).

Arms from the plain base (`p0 p0l p0s2 pw pf pt pc pcs2 ph`, header of the script): musicar-L from the Hub with a fresh text adapter,
no F1 weights. Step 4 also copies the cleaned captions `data/captions/train/{gigamidi,aria}_train.free.jsonl`. Step 6:
`ARMS="p0 p0l p0s2 pw pf" H2H_PROMPTS=500 MICRO=32 PRICE=<$/h> setsid nohup bash cloud/run/r0_caption.sh ...` (~13 h), then
`ARMS="pc pcs2 ph" PLAIN_EXTRA="<winning options>" PLAIN_ITERS=<length>`. Weights: only the best arm's go to the Hub (`WEIGHTS`).

Arm `c7` (c4 + the Haiku / Qwen free-text captions of the caption sets, `--caption_free`): on the laptop, main
checkout, `python data_prep/labels/census_captions.py --sets results/caption_census* --out <dir>`, copy
`<dir>/gigamidi_train.free.jsonl` and `aria_train.free.jsonl` to the instance's `data/captions/`, then
`ARMS=c7 PRICE=<$/h> setsid nohup bash cloud/run/r0_caption.sh ...` (or the full arm list with `SKIP_DONE=1` in
the same `results/r0`, so the dashboard keeps the finished arms). `logs/HOLD_STOP` on the instance holds the
auto-stop of a run that should leave the instance up for the next one.

