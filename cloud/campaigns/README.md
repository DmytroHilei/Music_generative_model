# cloud/campaigns/

One folder per campaign: a multi-step job on one rented machine (setup, training arms, evals, upload, auto-stop),
with its runbook. The machinery they share (setup, preflight, launch / stop, Hub sync, shipping files from the
laptop) is in `cloud/setup/`, `cloud/sync/` and `cloud/run/`; the generic runbook is `cloud/README.md`.

Every script `cd`s to the repo root first and is started from there, e.g.
`setsid nohup bash cloud/campaigns/aug/aug_all.sh > logs/aug_all.log 2>&1 < /dev/null &`.

| Folder | When | What | Outcome | Reuse |
|---|---|---|---|---|
| [`f1/`](f1/README.md) | 2026-10-27/28 | F1: the 450M continued with caption, section and length inputs, then the caption phase and before / after evals | musicar-L-caption v1 | Template for "continue a model on the cloud, then evaluate after the run" |
| [`aug/`](aug/README.md) | 2026-11-20 | Augmentation and synthetic-data search at 42M and 108M | Recipe input for the scaling study | Reusable as is for the next data recipe |
| [`scaling/`](scaling/README.md) | 2026-11-21/22 | Queue runner of the scaling study: one queue of runs with gates, deferral, budget guard, upload and auto-stop | The fitted loss surface of the scaling study | Reusable for any long queue of runs |
| [`encoders/`](encoders/README.md) | 2026-12-09/10 | The caption phase with four text encoders, the key fix, a healing pass | Arm `clamp3_t2_key` = musicar-L-caption v2 | Reproduces v2. For a new encoder search start from R0's `r0_caption.sh`, which grew out of it |
| [`v3_search/`](v3_search/README.md) | 2026-12-24 | Decoding-settings search of the caption model V3 | Setting `3_f1` | Ships the working tree by rsync, no Hub token: a template for GPU evals of one checkpoint |
| [`v3_nohaiku/`](v3_nohaiku/README.md) | 2026-12-24 | V3's caption phase again without Haiku captions | Prepared, not started | Which captioner's text goes in: `ship.sh` |
| [`note_tables/`](note_tables/README.md) | 2026-12-24 | V3's caption phase with five more tables: loudness, pace, register, texture, expression | Prepared, not started | A pair of arms on the 108M base before the big one |
| R0 | 2026-12-20/21 | Caption-path arms (`cloud/run/r0_caption.sh`, runbook in `cloud/README.md` "R0") | Running | Moves to `campaigns/r0/` when it finishes |
