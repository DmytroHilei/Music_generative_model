# Grader check

Do the audio graders planned for the RL reward (MuQ-Eval A1, Audiobox Aesthetics) score known-good music above
musicar's output, and that above broken music? All MIDI goes through musicar's tokenizer, a 30 s window from the
first note, and the same render (`midi_io.render_mp3`, loudness-normalized) with two soundfonts (FluidR3 GM,
MuseScore General).

| Step | Script | Env |
|---|---|---|
| tiers A (Lakh clean_midi top artists, MAESTRO famous composers, PDMX rated >= 4.5), B (XMIDI), E (corrupted A), F (random) | `build_tiers.py` | `.venv-cuda` (CPU) |
| tiers C (musicar-L-caption v2, caption_v2, held-out MidiCaps captions; Showcase_songs), D (musicar-S version 1, T 1.25) | `gen_musicar.py` | `.venv-cuda` + `logs/gen_search/textpkgs` (GPU) |
| tier P: the C_caption captions + seeds without the preset at T 1.0 / 1.3 (pairs: can a grader pick the better one?) | `gen_pairs.py` | `.venv-cuda` + textpkgs (GPU) |
| scores per clip and soundfont | `score.py` | grader venv (GPU) |
| TuneJury scores (CLAP + MERT head, empty prompt / caption prompt; Apache CLAP-only head) | `score_tunejury.py` | grader venv + `laion_clap`, `torchlibrosa`, `pillow`, ... (GPU) |
| tier means, gate, AUCs, pair accuracy, bias, agreement | `analyze.py` | grader venv |

`run_gpu.sh RUN GRADER_VENV` chains the GPU steps once the GPU is idle. Gate per grader: Spearman with the order
A > B > C > D > E > F above 0.6, original-over-corrupted pair accuracy above 90%, soundfont rank agreement above 0.7.

Grader venv: Python 3.12 venv whose `.pth` adds `.venv-cuda`'s site-packages (torch 2.15 cu132), plus `muq`,
`audiobox_aesthetics`, `torchaudio`, `nnAudio`, `peft`, `accelerate`, `x_clip`, `torch-einops-utils`, `submitit`
installed with `--no-deps`, and einops, librosa, easydict, soundfile, omegaconf, scipy, transformers, scikit-learn.
`score.py` stubs `x_clip.tokenizer` (MuQ's text tower pulls torchvision; only the audio MuQ is used).

Data and weights live on the USB drive (`musicar/grader_check/`: `hf/`, `lakh/`, `soundfonts/`, `src_muqeval/`,
`run1/`). Lakh / PDMX / XMIDI clips are private: no public song data.
