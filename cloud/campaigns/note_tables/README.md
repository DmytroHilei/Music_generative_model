# Note tables: loudness, pace, register, texture, expression

Five more attribute tables, measured on each training window's own notes (no label files) and filled from the caption's words at
generation, English and Ukrainian (`musicar/text/note_tables.py`). Each pair differs only in these tables.

| Pair | Base | Arms | Time on an RTX 5090 |
|---|---|---|---|
| `small` | 108M | `mt` (V3's four tables), `mn` (+ the five) | ~1 h 50 (arm `ma`, the same length: 54 min with evals) + setup ~50 min |
| `full` | musicar-L | `pfin`, `pn` (+ the five) | ~6 h 30 (V3's `pfin`: 3 h 17) + setup |

| Step | Where | Command |
|---|---|---|
| 1 | laptop | clone + secrets as in `cloud/README.md` "R0", steps 1-3 (the code must be pushed first), then `cloud/campaigns/v3_nohaiku/ship.sh -p PORT root@HOST` |
| 2 | laptop, `small` only | `ssh -p PORT root@HOST mkdir -p music/checkpoints/m108 && scp -P PORT checkpoints/m108/model_bf16.pt root@HOST:music/checkpoints/m108/` |
| 3 | GPU machine | `setup_instance.sh` as in R0, step 5 |
| 4 | GPU machine | `bash cloud/campaigns/note_tables/run.sh small` (or `full`; `status`) |

Reading, fixed before the run: `eval/compare/note_follow.py` (174 captions; one of the arm's evals, `results/note_tables/note_follow/`) and the
495 MidiCaps captions.
- A table stays if its `order` (pieces come out in the asked order, chance 0.5) rises by 0.05 or more in English or Ukrainian and falls in
  neither.
- The five together must not cost more than key 0.05, named 0.03, exact 0.03, match 0.03 (the limits of the V3 search). The instrument table
  cost key 0.07 when it came in.
- One seed: a difference under these limits is a tie, and a table that ties is removed.

V3 itself, the baseline, needs only a GPU with 8 GB:

    .venv-cuda/bin/python eval/compare/note_follow.py --checkpoint /data/musicar_checkpoints/r0_pfinh --out results/note_follow/v3
