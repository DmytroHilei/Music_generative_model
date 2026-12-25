# Table sweep: which whole-piece tables go into Polyhymnia's pretraining

Polyhymnia (0.76B, v1 tokens) can read whole-piece tables from step 0: genre (18 classifier probabilities), key (24), tempo (24), named
instruments (129), and the five note tables (loudness, pace, register, texture, expression). musicar-L got its tables only in the caption
phase. This sweep asks, at a 108M proxy, whether a table from step 0 beats adding it at the caption phase. On a tie the table stays out
of pretraining, and musicar-train needs less new code. Planned 2026-12-25.

| Arm | Tables in pretraining | Caption phase tables |
|---|---|---|
| T0 | none (the musicar-L route, control) | genre, key, tempo, named |
| T1 | genre | same |
| T2 | genre, key | same |
| T3 | genre, key, tempo, named (V3's four) | same |
| T4 | T3 + the five note tables | same + the note tables |

Every arm: the 108M of `config/pretrain/cap108.py` (14 x 768, 32,768 notes per step, block 2048, short files packed, the five per-note
grid inputs) to its `pre_cooldown.pt` at 36,620 steps = 1.2B notes (`config/table_sweep/pre108.py`), 15% dropout per table, zero = unknown.
Then the m-arms' caption phase (`config/table_sweep/cap.py`): 3,600 it at block 512 from `pre_cooldown.pt`, CLaMP 3 top 2 layers, the
no-Haiku captions (Gemma EN + UK, Qwen, MidiCaps, templates), window captions, the rarer instruments first. A base with fewer tables
grows into the caption phase's layout: the old table columns stay, the new ones start at zero (`musicar/model/checkpoint.py`).

## Readout, the same for every arm

- Base, at `pre_cooldown.pt`: held-out loss per source (GigaMIDI, Galaxy) with the file's own tables and with them zeroed
  (train.py's `tab_gain_none`). The model must still play without them.
- Caption phase: `eval/compare/caption_eval.py` on the 1,828 MidiCaps test captions and the 2,000 rare-instrument captions (EN + UK),
  `f1` preset, the tables from the caption through the 18-genre caption head; T4 also `eval/compare/note_follow.py` (174 captions).
- `run.sh report`: every arm against T0 and against the arm before it, paired over songs with 95% intervals.

## Rules, fixed before the first score

- A table enters pretraining if its arm beats the arm before it, paired, by more than the seed gap (~0.03 key; 0.03 named / match) on key,
  named or match, and no score falls by more than key 0.05 / named 0.03 / exact 0.03 / match 0.03.
- The base loss with the tables zeroed may not be worse than T0's by more than 0.01 nats, on either source.
- The note tables follow the note-tables rule (order +0.05 in EN or UK, no fall in either).
- One seed per arm (no seed-2 arm, for the budget): the noise floor is the known seed gap.

## Data (`data/sweep`, private Hub repo `<user>/music-sweep`, `tools/table_sweep/build.sh`)

| Store | Files | Notes | From |
|---|---|---|---|
| sweepgiga_train | GIGA_TRAIN_FILES | GIGA_TRAIN_NOTES | the final list's `keep_gigamidi` (GigaMIDI v2 parquets on the Hub, by md5): every captioned file that is there + others |
| sweepgalaxy_train | GALAXY_TRAIN_FILES | GALAXY_TRAIN_NOTES | `keep_galaxy` from the local `galaxy_new` sources.zlib: the 8,000 captioned files + a random sample |
| sweepgiga_validation | GIGA_VAL_FILES | GIGA_VAL_NOTES | 4,000 random of `heldout_gigamidi_validation` |
| sweepgalaxy_validation | 5,000 | 5.9M | `heldout_galaxy_validation` |

Not as Polyhymnia: Discover (74% of Polyhymnia's list) is not on the laptop, so the multi-instrument part is GigaMIDI alone. Piano is
about half of the notes, as in Polyhymnia. The 1.2B notes per arm read the UNIQUE_NOTES unique notes about PASSES times (Polyhymnia:
~2.0). The training stores hold none of the held-out songs (`heldout_*`, `pinned_heldout_twins`, `heldout_captioned`, `heldout_extra`,
the MidiCaps test and rare prompts): `build.sh` refuses otherwise, and `tools/table_sweep/labels.py` refuses a Haiku caption row.
Captions: the rows of `data/captions_nohaiku` (by store and file) moved to the sweep stores by the md5 that the caption sets state
(`results/caption_census*/files.jsonl`); rows without a stated md5 are left out.

The genre table is the final list's classifier output (`genre_table.npz`, 18 classes); the caption head is trained again with those 18
classes on the no-Haiku head data (`tools/caption_head/train.py --genres classifier`).

## Known limits

- Generation feeds the grid inputs as "unknown" (the model has no grid dropout, and the sampler writes no beat / bar columns). Every
  arm has the same handicap, so the ranking holds, but the absolute caption scores are below what a grid-aware sampler would give.
- 1.2B notes is ~11 notes per parameter at 108M, short of 27. Enough to rank, not to read off final gains.
- The caption phase reads the sweep stores, not the F1 stores, so these scores are not comparable to V3's.

## Steps (one rental, then the two-ending V3 retrain in the same queue)

| Step | Where | Command |
|---|---|---|
| 1 | laptop | `tools/table_sweep/build.sh` (env in its header), then `python tools/table_sweep/hub_data.py upload --dir <OUT>` |
| 2 | laptop | push this branch; clone + secrets as in `cloud/README.md` "R0", steps 1-3; `cloud/campaigns/v3_nohaiku/ship.sh -p PORT root@HOST` |
| 3 | GPU machine | `setup_instance.sh` as in R0, step 5; then `bash cloud/campaigns/table_sweep/run.sh data` |
| 4 | GPU machine | `bash cloud/campaigns/table_sweep/run.sh smoke`: ms/it, stop / resume, the cost line |
| 5 | GPU machine | `PRICE=0.49 bash cloud/campaigns/table_sweep/run.sh start` (`status`, `report`); the V3 retrain follows, then the instance stops |

Budget guard (fixed): if the smoke speed puts the total over $13, `ARMS="t0 t1 t2 t3"` first (T4 out, -$1.65), then `LONG_ITERS=10000`
for the V3 ending B; ending A (`pfin`, `pfinh`) is never cut.

## Laptop test (2026-12-25)

`SMOKE=1` runs every step with a 2-layer model on the CPU: `tools/table_sweep/build.sh` on a toy sample of the real inputs (320 GigaMIDI +
60 validation files, 200 + 50 Galaxy, 4,000 head texts, `HEAD_ARGS="--epochs 2 --no-prompts"`), then

    systemd-run --user --unit ts-e2e -p MemoryMax=6G -p MemorySwapMax=0 -p WorkingDirectory=$PWD -E SMOKE=1 -E ARMS="t0 t1 t4" \
        -E SWEEP_DIR=<toy data> -E OUT=<out> /bin/bash cloud/campaigns/table_sweep/run.sh fg

All three arms went through pretraining, the base eval, the caption phase (cond_tab 0 -> 195 and 18 -> 195 numbers), the head, caption_eval,
note_follow (T4) and the report.
