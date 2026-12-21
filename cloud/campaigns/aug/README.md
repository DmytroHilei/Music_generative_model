# cloud/campaigns/aug/: augmentation search (2026-11-20)

The data-augmentation and synthetic-data sweep (`tools/sweeps/aug_sweep.py`) on one rented RTX 5090. Reusable for the
next data recipe: the arms live in `aug_sweep.py`, the instance steps in `aug_all.sh`.

One instance session, `cloud/campaigns/aug/aug_all.sh`:
1. setup with the GigaMIDI replay + held-out stores (~2 GB with their label tables; on the Hub data repo since
   2026-11-20, `cloud/sync/data.py upload --stores gigamidi_replay_train --merge`) and musicar-L's weights
   (`WEIGHTS=musicar-L`: `<user>/musicar-L` model_bf16.pt, 929 MB, sha256-checked, into `checkpoints/musicar-L`);
2. a 40-iteration smoke of every training arm;
3. 40M notes of musicar-L continuations of real 128-note openings drawn across 21 genre groups
   (`data_prep/datasets/synth_store.py`) into `data/cache/synth_musicar_l_train`, then uploaded to the Hub data repo
   (`--merge`) so later runs can reuse it;
4. the 42M sweep: fresh, control, 6 augmentation arms and synth25 (a quarter of the windows from the synthetic
   store), 2 seeds each, 18 runs; synth25 runs even if the gate stops the augmentation arms;
5. fresh, control and synth25 at 108M, 6 runs;
6. `results/aug_sweep` (runs.json, `logs/aug_sweep.md`, `logs/aug_sweep_108M.md`, every log, the synthetic store's
   meta.json) to `<user>/aug-results` (private), then with `AUTO_STOP=1` the instance stops.

Measured on the laptop's RTX 5060: a 42M run 41 min at micro-batch 4 (108M: 81 min); generation ~1,050 notes/s at
16 rows. By memory bandwidth, generation should reach ~5-6.5k notes/s at 64 rows on the 5090 (~2 h for 40M notes) and
the runs should be 3-4x faster than on the laptop: about 7-10 h in all.

| # | where | command | time |
|---|---|---|---|
| 1 | vast.ai | one RTX 5090 with the filters of `cloud/README.md` section 1; disk ≥ 40 GB is enough | |
| 2 | instance | `git clone -b transformer-v2 https://github.com/DmytroHilei/Music_generative_model.git music && cd music` | 1 min |
| 3 | instance | `cp cloud/secrets.env.example cloud/secrets.env && nano cloud/secrets.env` (HF_TOKEN, AUTO_STOP=1; WANDB_API_KEY can stay empty) | 1 min |
| 4 | instance | `mkdir -p logs && MICRO=16 setsid nohup bash cloud/campaigns/aug/aug_all.sh > logs/aug_all.log 2>&1 < /dev/null &` | ~7-10 h (estimate) |
| 5 | laptop | `hf download <user>/aug-results --local-dir results/aug_sweep_5090`, then destroy the instance | |

Progress on the instance: `tail -f logs/aug_all.log`, `logs/synth_store.log`, and `cat logs/aug_sweep.md` (rewritten
after every run). If control is less than 0.01 above fresh after the first 4 runs, the augmentation arms stop at the
gate. Starting `aug_all.sh` again skips finished shards and runs and retries failed runs. `SYNTH_NOTES`, `SYNTH_ROWS`
and `TREND` (empty = no 108M step) change steps 3 and 6.

More synthetic data for bigger models later: the same command with a larger `--notes` continues the shards (same
settings only); other prompts (e.g. `--prompt-frac 1` = every replay file, or other stores) need a new `--out`. Then
`cloud/sync/data.py upload --stores <out name>_train --merge` keeps it on the Hub.
