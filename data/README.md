# data/

Datasets, token stores and the tables built from them. Scripts that build them: `data_prep/`. Every path below is
relative to the repo root, where all scripts run. Tracked in git: this README, `inventory.csv`, `combined.csv`,
`styles.json`, one `SOURCE.md` per dataset folder and MAESTRO's metadata; everything else is downloaded or built.

```
data/
  README.md, inventory.csv     this file; one row per dataset: source, license, what is here, where the full copy is,
                               which models saw it in training and evaluation
  combined.csv                 MAESTRO + GiantMIDI file list with splits (the first piano runs)
  styles.json                  style vocabulary of the style-conditioned checkpoints: only append, never reorder
  datasets/<name>/             one folder per dataset, as downloaded, with its SOURCE.md and license files; the folder
                               exists (SOURCE.md) even when the data is elsewhere
  cache/<store>/               token stores (tokens.u16, programs.u8, offsets.npy, meta.json); the store name ends in
                               _train / _validation / _test
  labels/source/               <store>.jsonl: labels that came with a dataset (MidiCaps captions + fields, XMIDI emotion /
                               genre, GigaMIDI v2 metadata, Aria genre / composer), one row per store file
  labels/computed/             computed from the notes: <store>.features.npz (key, tempo, density, register, dynamics,
                               instruments), .emb.npz (pooled model vectors), .retrieval.npz (caption index cache),
                               .tables.npz (per-file attribute tables)
  labels/pseudo/               predicted by a model: <store>.pseudo.npz / .json (genre, mood with confidences)
  captions/train/, validation/, test/
                               caption text per store, by the store's split: <store>.uk.jsonl (Ukrainian translations of
                               MidiCaps), .uk.fixed.jsonl (after the rule fixes), .free.jsonl (free-text captions)
  captions/bank/               caption-bank outputs (templates_en.json, uk_labels.json)
```

What a model reads: its config names token stores (`csv_path = 'store:data/cache/<name>'`); the training split is the
`_train` store, evaluation the `_validation` ones; the caption of a file comes from `labels/` + `captions/` of the same
store (`musicar/text/captions.py`). `inventory.csv` says per dataset which released model saw it where.

Paths in code go through `musicar/data/paths.py`, which also reads the flat layout (every table directly in `labels/`
or `captions/`) that the Hub data repo and rented instances use. `tools/data/relayout_data.py` moved a checkout from
the flat layout (2026-12-21).

Not in `data/`: the app engine's tokens and admin key (`~/.local/share/musicar/serve/`), the Ukrainian spell-check
dictionary of the caption fixer (`data_prep/captions/resources/`), the Hub upload staging (a temporary folder; its
manifest goes to `logs/hf_upload_manifest.json`).
