# cloud/campaigns/f1/: F1, the caption run (2026-10-27/28)

F1 continued musicar-L with caption, section and length inputs (config: `config/f1/`, README there). It used the
generic machinery of `cloud/README.md` (setup, preflight, `cloud/run/launch.sh`, Hub sync); the scripts here are the
F1-specific steps around it.

The long run started from `checkpoints/f1_plain512_long` (from the laptop), and after it the caption phase
(`config/f1/f1_cap.py`) and the before / after evals ran on the instance before it stopped. It ran on one vast.ai RTX
5090 (400 W cap) from 2026-10-27 10:25 UTC to ~02:30 local on 2026-10-28: 31,098 steps x 65,536 notes (2.04B notes,
~14 h, 1.58 s/step), then `f1_post.sh`: the caption phase (600 steps at block 512, ~20 min) and the evals. The
caption-phase weights (`checkpoints/f1_cap`) were released on 2026-10-28 as `Dimitri-206265/musicar-L-caption` (card:
`docs/model_cards/musicar-L-caption.md`). Times are for the 84 Mbps 5090 host of 2026-10-27; data is ~24 GB (no
Discover stores).

| # | where | command | time |
|---|---|---|---|
| 1 | laptop | `ssh -p PORT root@HOST 'git clone -b transformer-v2 https://github.com/DmytroHilei/Music_generative_model.git music'` | 1 min |
| 2 | laptop | `cloud/run/f1_ship.sh code -p PORT root@HOST` (uncommitted code + `cloud/secrets.env`) | 1 min |
| 3 | instance | `cd music && DATA_STORES=gigamidi_train,aria_train,gigamidi_clean_validation,aria_validation,gigamidi_heldout_validation bash cloud/setup/setup_instance.sh` | ~55 min |
| 4 | laptop, during 3 | `cloud/run/f1_ship.sh weights -p PORT root@HOST` (1.9 GB, sha256 checked) | uplink |
| 5 | instance | `.venv/bin/python cloud/setup/preflight.py --run f1 --config config/f1/f1.py --hours H --skip-lr-probe` | ~25 min |
| 6 | instance | `bash cloud/campaigns/f1/f1_checks.sh` (real step time -> run.env, length check, caption-phase micro-batch) | ~12 min |
| 7 | instance | `POST_SWEEP=0 POST_RUN="bash cloud/campaigns/f1/f1_post.sh" POST_RUN_DIR=results/f1_post POST_RUN_LIMIT_MIN=120 cloud/run/launch.sh f1` | H h + ~45 min |

Steps 3 and 5-7 in one go, detached (needs step 4 to finish; progress in `logs/f1_all.log`):
`HOURS=18 setsid nohup bash cloud/campaigns/f1/f1_all.sh > logs/f1_all.log 2>&1 < /dev/null &`.
Disk: ~70 GB at the end (data 24, packages 7, LaBSE 2, checkpoints ~30 with the bf16 snapshots); rent 100 GB.

After: `.venv/bin/python cloud/sync/ckpt.py pull --run f1` (the long run) and
`hf download <user>/f1-results --local-dir results/f1_post` (the caption-phase weights, its logs and the evals),
then destroy the instance. The post-run reads `config/f1/f1_cap.py` when it starts, so the file on the instance can
be changed until the long run ends, e.g. after the length check in step 6.

## Scripts

| Script | Where it runs | What |
|---|---|---|
| `f1_all.sh` | instance | Steps 3 and 5-7 in one go: setup with the F1 stores, wait for the weights, preflight, `f1_checks.sh`, launch |
| `f1_checks.sh` | instance | Between preflight and launch: init weights present, the real step time (rewrites `run.env` to fit HOURS), length control after the laptop's caption phase, the caption phase's largest micro-batch |
| `f1_post.sh` | instance | After the long run (launch.sh `POST_RUN`): the caption phase, held-out CE, length control, text gain per position, text_eval before / after; results to `<user>/f1-results` |
| `cloud/run/f1_ship.sh` | laptop | Laptop -> instance: uncommitted code, `cloud/secrets.env`, the init weights. Later campaigns use it too, so it lives in `cloud/run/` |
