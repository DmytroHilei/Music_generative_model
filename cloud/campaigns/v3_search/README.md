# V3 decoding search

Finds the generation settings of the caption model V3 (`r0_pfinh`) on one rented GPU with 32 GB. What is searched and the winner rule:
the docstring of `tools/sweeps/gen_search_v3.py`. About 3 hours on an RTX 5090. No training data, no Hub or W&B token.

| Step | Where | Command |
|---|---|---|
| 1 | laptop | `cloud/campaigns/v3_search/ship.sh -p PORT root@HOST` (code as on disk, weights, dev captions; ~2 GB) |
| 2 | GPU machine | `cd ~/music && bash cloud/campaigns/v3_search/setup.sh` (packages, GPU check, toy run; ~7 min) |
| 3 | GPU machine | `bash cloud/campaigns/v3_search/run.sh start` (`status`, `stop`; `start` again resumes) |
| 4 | laptop | `cloud/campaigns/v3_search/pull.sh -p PORT root@HOST` (every 5 min into `/data/gen_search_v3/main` until done) |

- When the search ends the machine stops itself once `pull.sh` has the results, or after an hour without it. The disk stays and is billed until
  you destroy the instance. `AUTO_STOP=0 bash ... run.sh start` turns this off.
- Report: `/data/gen_search_v3/main/report.md`; the MIDI files of every setting are next to it.
- Measured on a 5090 (2026-12-24): 96 captions x 40 s in ~90 s at 32 captions per batch (15 GB; 19 GB for 60-s pieces). 48 per batch is
  no faster per caption. Another card: `BATCH=8 LONG_BATCH=3` for 8 GB.
- `remote.sh` (ssh arguments) and `env.sh` (paths) are sourced by the scripts above.
