# Comparison with other open models

Every system writes MIDI for one frozen prompt set, and every file is read back from the MIDI and scored the same way,
per note and per second, never per token ([`eval/compare/head2head.py`](../eval/compare/head2head.py); the other models run
through the adapters in [`eval/compare/h2h_baselines/`](../eval/compare/h2h_baselines) with their authors' sampling
settings). One seed per system. These numbers count properties of the notes, not how good the music sounds. Bold =
the best system of a column or row. The continuation tables use musicar-L-caption version 1; versions 2 and 3 were not run
on them.

**Continuation** of the 32 clean GigaMIDI validation prompts (128 notes, ≥ 3 instruments), up to 1,000 new notes
each. D = weighted gap in six row statistics of density and instrument use (takeover, top-instrument share, notes per
second, out-of-band instruments, instrument count, runaway) to the real continuations of the same files, each divided
by the real rows' spread with a floor (lower = closer); runaway = share of rows above 40 notes per second. D is
scored over the first 1,000 new notes and, in the last column, the first 200:

| System | Parameters | Notes / s | Instruments | Out of band | Takeover | Runaway | Copies | D | D, first 200 |
|---|---|---|---|---|---|---|---|---|---|
| real continuation | | 24.0 | 7.7 | 0.15 | 0 | 0.16 | 0.05 | 0 | 0 |
| **musicar-L** | 464M | 23.5 | 6.9 | 0.10 | 0 | 0.13 | 0.14 | **0.121** | **0.090** |
| **musicar-L-caption** v1 (no caption) | 477M | 12.8 | 7.8 | 0.17 | 0 | 0.06 | 0 | 0.218 | 0.198 |
| [AMT large](https://huggingface.co/stanford-crfm/music-large-800k) | 780M | 21.2 | 7.4 | 0.12 | 0.09 | 0.06 | 0.04 | 0.289 | 0.239 |
| [SkyTNT midi-model tv2o-medium](https://huggingface.co/skytnt/midi-model-tv2o-medium) | 234M | 22.9 | 5.3 | 0 | 0.03 | 0.16 | 0.14 | 0.314 | 0.184 |
| [Music-Llama](https://huggingface.co/asigalov61/Music-Llama) (SkyTNT architecture) | 457M | 28.9 | 5.7 | 0.02 | 0.03 | 0.25 | 0.14 | 0.357 | 0.218 |
| [Moonbeam](https://huggingface.co/guozixunnicolas/moonbeam-midi-foundation-model), T 0.9, top-p 0.95 (its README) | 839M | 49.5 | 8.9 | 0.14 | 0.16 | 0.31 | 0.21 | 0.703 | 0.322 |

musicar-L-caption's distance is mostly density: without a requested length it writes shorter, sparser pieces (12.8
vs 24.0 notes per second). AMT lets one instrument take over 9% of the rows; SkyTNT and Music-Llama add almost no new
instruments and use fewer of them. Moonbeam's 1,024-note context is shorter than prompt + continuation, so the
harness restarts its window on the last 768 notes, a scheme its authors did not design; its density already climbs
inside the first window, but the row says little about the model (a second run at its completion example's settings,
temperature 0.6, is in the raw scores). Over the first 200 notes every model is closer to the real continuations;
SkyTNT, Music-Llama and Moonbeam gain most.

**The same continuation on 96 prompts.** The published 32 all come from GigaMIDI's no-drums folder, so 64 prompts were
added, 33 from it and 31 from the with-drums folder, which is the two folders' share of the eligible files. Moonbeam was
not run on these. Each row of the second table is scored against its own real continuations:

| System | Notes / s | Instruments | Out of band | Takeover | Runaway | Copies | D | D, first 200 |
|---|---|---|---|---|---|---|---|---|
| real continuation | 24.5 | 6.9 | 0.12 | 0.02 | 0.11 | 0.12 | 0 | 0 |
| **musicar-L** | 25.1 | 6.0 | 0.07 | 0.02 | 0.13 | 0.14 | 0.144 | **0.084** |
| **musicar-L-caption** v1 (no caption) | 16.4 | 7.1 | 0.13 | 0.02 | 0.05 | 0.01 | 0.179 | 0.205 |
| AMT large | 23.3 | 7.4 | 0.16 | 0.03 | 0.09 | 0.05 | **0.097** | 0.099 |
| SkyTNT tv2o-medium | 25.4 | 4.9 | 0 | 0.03 | 0.18 | 0.15 | 0.280 | 0.161 |
| Music-Llama | 38.2 | 5.0 | 0.02 | 0.04 | 0.38 | 0.12 | 0.561 | 0.219 |

| Prompts | musicar-L | musicar-L-caption | AMT large | SkyTNT medium | Music-Llama |
|---|---|---|---|---|---|
| all 96 | 0.144 | 0.179 | **0.097** | 0.280 | 0.561 |
| the published 32 | **0.121** | 0.218 | 0.289 | 0.314 | 0.357 |
| the new 64 | 0.181 | **0.159** | 0.224 | 0.295 | 0.693 |
| no-drums folder, 65 (most of these have drums) | 0.137 | 0.200 | **0.094** | 0.286 | 0.485 |
| with-drums folder, 31 | 0.246 | **0.199** | 0.371 | 0.316 | 0.846 |
| all 96, first 200 notes | **0.084** | 0.205 | 0.099 | 0.161 | 0.219 |
| the published 32, first 200 | **0.090** | 0.198 | 0.239 | 0.184 | 0.218 |
| the new 64, first 200 | 0.098 | 0.215 | **0.047** | 0.155 | 0.264 |

The published ranking does not hold on the wider set, and no system leads every row. D is a gap between means, so errors
can cancel over a wider set: AMT's 0.097 is below both its 0.289 and its 0.224. In a paired bootstrap over the prompts,
musicar-L is closer than AMT in 26% of the draws (59% at 200 notes) and closer than SkyTNT medium and Music-Llama in all
of them, at both lengths; musicar-L-caption is closer than AMT in 6%, SkyTNT medium in 93% (24% at 200) and Music-Llama
in 100% (54% at 200). These shares are no p-values. musicar-L-caption's gap is density again: 24 notes per second over the
first 200 new notes, 16.4 over 1,000. AMT keeps the prompt's instruments least, which D does not score (0.77 vs real
0.92, musicar-L 0.89).

**A second score for the continuations: CLaMP 3.** D is six row statistics, and it is also the metric our checkpoints
were picked by. [CLaMP 3](https://arxiv.org/abs/2502.10362)'s symbolic encoder gives a score that is neither: each file
is cut after its prompt, and its first 1,000 (or 200) new notes are compared with the real continuation of the same
prompt. Closeness = cosine of the two embeddings; contrast = closeness minus the mean cosine to the other 95 prompts'
real continuations, so a model that sounds like every file gains nothing; MRR = reciprocal rank of the own real
continuation among the 96. "Prompt only" scores the 128-note prompt itself as the continuation; shuffled = another
prompt's real continuation (the floor). First 512-patch segment of each file
([`eval/compare/h2h_clamp3.py`](../eval/compare/h2h_clamp3.py)):

| System | Closeness | Contrast | MRR | Contrast, first 200 | MRR, first 200 |
|---|---|---|---|---|---|
| **musicar-L** | **0.715** | **0.317** | **0.811** | **0.305** | **0.899** |
| **musicar-L-caption** v1 (no caption) | 0.597 | 0.213 | 0.563 | 0.254 | 0.747 |
| AMT large | 0.648 | 0.247 | 0.640 | 0.261 | 0.799 |
| SkyTNT tv2o-medium | 0.648 | 0.260 | 0.666 | 0.275 | 0.831 |
| Music-Llama | 0.583 | 0.200 | 0.537 | 0.235 | 0.697 |
| prompt only | 0.645 | 0.258 | 0.669 | 0.292 | 0.891 |
| shuffled | 0.385 | -0.014 | 0.043 | -0.010 | 0.042 |

musicar-L is ahead of AMT and SkyTNT medium in all of 10,000 paired draws over the prompts, on closeness and contrast,
at both lengths. In each prompt group (the two folders, the published 32, the new 64) it stays ahead of AMT in at least
99.4% of the draws and of SkyTNT medium in at least 78% (with-drums folder, first 200 notes). musicar-L-caption is
behind AMT and SkyTNT medium over 1,000 notes (ahead of AMT in 0.8% of the draws on contrast) and level with AMT over
200 (28%). The prompt alone scores about as well as AMT and SkyTNT medium, so CLaMP 3 rewards staying in the prompt's
style; musicar-L is above it over 1,000 notes in every draw, over 200 in 92% on contrast (level on the published 32).
Copying does not explain the lead: 14% of musicar-L's new pitched notes sit in exact copies of 16 or more chords, real
continuations 12%, SkyTNT medium 15%. The Fréchet distance to the 96 real continuations in the same space puts the same
three on top (musicar-L 110, AMT 130, SkyTNT medium 140 over 1,000 notes), but 96 files in 768 dimensions make it a side
number.

**Piano continuation** of 32 solo-piano prompts from our held-out split of Aria-MIDI (which Aria may have seen in
training), up to 1,000 new notes each. With one instrument, D here only measures how close the note rate is to the real
one (and runaway):

| System | Parameters | Notes / s | Runaway | Ended | D | D, first 200 |
|---|---|---|---|---|---|---|
| real continuation | | 7.95 | 0 | 0 | 0 | 0 |
| **musicar-L** | 464M | 8.95 | 0 | 0.41 | **0.040** | **0.019** |
| [Aria medium](https://huggingface.co/loubb/aria-medium-base) (continuation weights) | 659M | 9.99 | 0.03 | 0.31 | 0.096 | 0.067 |

On 96 prompts (the 32 + 64 new ones) the order holds at both lengths:

| System | Notes / s | Runaway | Ended | D | D, first 200 | Draws closer than Aria |
|---|---|---|---|---|---|---|
| real continuation | 8.31 | 0 | 0 | 0 | 0 | |
| **musicar-L** | 9.19 | 0 | 0.48 | **0.035** | **0.016** | 93% |
| Aria medium | 9.93 | 0.02 | 0.20 | 0.074 | 0.044 | |

CLaMP 3 does not keep this order (the same score as for the continuations above, on the same 96 prompts):

| System | Closeness | Contrast | MRR | Contrast, first 200 | MRR, first 200 |
|---|---|---|---|---|---|
| **musicar-L** | **0.689** | 0.211 | 0.547 | 0.181 | 0.545 |
| Aria medium | 0.658 | **0.216** | **0.578** | **0.208** | 0.682 |
| prompt only | 0.576 | 0.165 | 0.519 | 0.206 | **0.694** |
| shuffled | 0.492 | 0.009 | 0.052 | 0.003 | 0.047 |

Over 1,000 notes musicar-L and Aria are level on contrast (musicar-L ahead in 33% of the draws, on closeness in 99%);
over the first 200 Aria leads (99% on contrast).

**Text to MIDI.** 198 long captions from the [MidiCaps](https://arxiv.org/abs/2406.02255) test set, not used in training or tuning; one piece
per caption, first 40 s, key and tempo estimated from the notes ([`eval/compare/h2h_midicaps.py`](../eval/compare/h2h_midicaps.py)):

| | **v3** | v2 | v1 | MIDI-LLM | Text2midi | real files |
|---|---|---|---|---|---|---|
| Exact key | **80%** | 60% | 4% | 31% | 31% | 61% |
| Tempo | **62%** | 41% | 25% | 39% | 32% | 60% |
| Named instruments | **69%** | 64% | 41% | 66% | 43% | 83% |
| Caption match | **83%** | 76% | 55% | 61% | 55% | 71% |
| Notes per second, at release | 145 | 145 | 95 | | | |
| Notes per second, musicar 0.4.8 | **195** | **195** | 165 | | | |

Speed: one piece at a time on a laptop RTX 5060; not measured for the other systems. Version 2 is in musicar 0.3.10; its first
release (0.3.5) wrote 95.

Short captions, Ukrainian and the sampling ablations: [`docs/musicar-L-caption.md`](musicar-L-caption.md).

Raw scores: [`docs/head2head/`](head2head/README.md).

## Listening side by side

**Side by side.** [musicar-ivory.vercel.app/compare](https://musicar-ivory.vercel.app/compare) plays 12 real openings
(8 multi-instrument, 4 piano) and what musicar-L, AMT large, SkyTNT medium and Aria medium wrote after each, next to the
real continuation. The openings were drawn with a fixed seed from the scored head-to-head prompts, without listening
([`eval/compare/h2h_listen.py`](../eval/compare/h2h_listen.py) `clips`). The same page runs a blind test
(`/compare/index.html?test`): 12 unlabelled pairs per listener, musicar-L against another system or the real piece, and
a result code at the end; `h2h_listen.py tally <file with the codes>` counts the answers per pair with a 95% interval.
The openings and the real continuations are excerpts of up to 38 s from GigaMIDI and Aria-MIDI files, shown only for this
comparison, with a notice on the page; the rights stay with the music's authors.
Style-picked clips (text prompts and continuations, chosen by CLaMP 3, with how they were picked):
[musicar-ivory.vercel.app/samples](https://musicar-ivory.vercel.app/samples).
One page for a compute request: [`docs/compute_request/pitch.md`](compute_request/pitch.md).
