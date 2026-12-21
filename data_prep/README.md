# data_prep/

Scripts that turn downloaded MIDI into what training reads (`data/`, see `data/README.md`). Every script runs from the
repo root as `python data_prep/<folder>/<script>.py`; the header of each says what it reads, what it writes and how to
run it. Shared code imports as `data_prep.<folder>.<module>`, so no `PYTHONPATH` is needed.

In pipeline order:

| Folder | Makes | Status |
|---|---|---|
| `common/` | Shared code: `store.py` (read and write token stores of format v0: `Store`, `StoreWriter`, `write_store`), `hashes.py` (note hashes for deduplication: exact, loose, transposed), `archive.py` (exported stores read straight from a `.tar.zst`), `fast_tokenize.{c,py}` (a C port of the v0 tokenizer, bit-identical to `musicar.data.loader`; `check_fast_tokenize.py` compares the two on real files) | In use |
| `sources/` | One script per dataset: archive -> token stores in `data/cache/` + a file list in `data/datasets/<name>/` (`prepare_gigamidi`, `prepare_aria`, `prepare_discover`, `prepare_extra` for the census's smaller sources, `download_maestro` + `prepare_giantmidi` for the first piano setup) | Stores built (on the Hub data repo); kept to rebuild them |
| `stores/` | Operations on existing stores: `split_store`, `dedupe_val` (evaluation stores without train duplicates), `subset_aria`, `synth_store` (synthetic training data from musicar-L), `census_pool` (the census GigaMIDI pool) | In use |
| `census/` | The data census: per-source tables, hashes, the global deduplication index, manifests, usable notes, the report (`common.py` holds its paths and source order) | Finished 2026-11-19; reproduces the census counts of the scaling study |
| `dedup/` | Near-duplicates with MinHash: `minhash` (estimate on a sample), `minhash_full` (every file), `galaxy_minhash` and `galaxy_pitch_vs` (the Galaxy files against the census) | Finished for dataset v1 |
| `retrain_dataset/` | Dataset v1 of the from-scratch retrain (token format v1, Rust tokenizer): `v1_stream` (stores straight from archives), `final_list` (census + Galaxy after MinHash), `caption_pins` (captioned files kept through every dedup step) | In use |
| `labels/source/` | `data/labels/source/`: labels that came with a dataset (`build_labels`: MidiCaps, XMIDI, GigaMIDI metadata; `aria_labels`; `gigamidi_meta`) | In use |
| `labels/computed/` | `data/labels/computed/`: per-file features from the notes (`song_features`) | In use |
| `labels/pseudo/` | `data/labels/pseudo/`: labels predicted by a model (`pseudo_labels`: genre / mood; `piano_genre` + `piano_probe`: piano genre for the v1 pretraining) | In use |
| `captions/` | `data/captions/`: caption text (`caption_bank`: templates and Ukrainian translations with a local LLM; `fix_uk_captions`: rule fixes, with the spell-check dictionary in `captions/resources/`, git-ignored) | In use |
| `labels/census_captions.py` | `data/captions/<split>/<store>.free.jsonl` from the caption-pilot sets | Moves to `captions/` once the R0 runs that call it here are finished |
| `audio/` | `audio_to_piano`: band recording -> piano / multi-track MIDI (Demucs + transcription; `.venv-audio`) | In use |

Tokenizers: `musicar.data.loader` (token format v0) calls the Rust package `musicar_tok` when it is installed and
falls back to pretty_midi; `retrain_dataset/` and `dedup/galaxy_minhash.py` need `musicar_tok` (v1 tokens, census
kernels). Its source is the `rust/` folder of the musicar-train repo (crates `musicar-tok`, `musicar-census`,
`musicar-tok-py`); build it into the venv with maturin.

Tests: `tests/data_prep/` (the census tools, MinHash, hashes) and `tests/data/` (census pool, Discover sets, synthetic
store); `python tests/run.py data_prep`.
