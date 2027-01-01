# Architecture and findings

An autoregressive symbolic-music transformer, pretrained on piano and multi-instrument MIDI (MAESTRO, GiantMIDI,
Aria-MIDI, GigaMIDI, Discover MIDI).

Each position is one note: pitch, velocity, duration and the time since the previous note on a 20 ms grid, plus the
instrument. Cascade output heads predict these one after another. The window can be conditioned on the instrument set
and the notes per second. musicar-L-caption also reads a text caption in English or Ukrainian (the CLaMP 3 text
encoder with its top layers fine-tuned, a learned adapter, and tables of genre, key, tempo and instruments filled from the
caption) and a requested length in seconds.

## Overview

- **Data built:** public MIDI corpora (MAESTRO, GiantMIDI-Piano, Aria-MIDI, GigaMIDI, Discover MIDI) tokenized
  straight from their archives into memory-mapped token stores, ≈ 4.5B unique notes, deduplicated across corpora.
- **Audio → MIDI:** a pipeline that separates a recording into stems (Demucs) and transcribes them to a piano
  reduction or multi-track MIDI (basic-pitch, ADTOF for drums).
- **Models:** from 6M to 450M parameters. The 450M multi-instrument model (musicar-L: RoPE, context 2,048 notes, 129
  instruments, instrument-set and density conditioning) saw 8.3B notes on a rented RTX 5090 (~41 h), about 4.6B
  different notes 1.8 times. musicar-L-caption version 3 adds an 11,600-step caption phase (0.76B notes, ~5 h on the same
  kind of GPU) with the CLaMP 3 text encoder, on free-text captions for 265,555 files; versions 1 and 2 went through a
  2.04B-note fine-tune instead (~14 h). Everything else ran on an
  8 GB laptop GPU (fp8, activation checkpointing, 8-bit optimizer states).
- **Method:** one change per experiment, validation loss per note attribute, generation metrics against the real
  continuation of each prompt, seed checks and listening tests for final choices. Scaling ladders and iso-FLOP curves
  sized the models. The 107M landed at the upper end of its forecast (predicted 5.47–5.72, measured 5.706); a later
  scaling fit gives musicar-L 1.621 on fresh data against the measured 1.641, after 1.8 passes over its data.
- **Selected results:**
  - cascade output heads −0.41 nats/note vs independent heads at 6M (0.34 at 42M);
  - Muon −0.54 vs the best AdamW in pretraining at 42M, but AdamW for small fine-tunes;
  - RMSNorm + SwiGLU + QK-norm −0.75 at 42M over 3 seeds, in short runs (part of it is faster early learning);
  - growing a trained model reached the from-scratch loss in 2.5–4× fewer steps of the new stage;
  - head-to-head with other open MIDI models on the same prompts ([comparison](comparison.md)):
    - continuing 96 real multi-instrument prompts, musicar-L (distance D 0.144) and AMT large (0.097) cannot be
      ranked on D, since the order changes with the prompt subset (on the first 32 prompts 0.121 and 0.289); CLaMP 3
      puts musicar-L ahead of AMT and SkyTNT medium in every bootstrap draw; musicar-L stays closer than SkyTNT medium
      (0.280) and Music-Llama (0.561) on D as well;
    - on solo piano musicar-L's note rate is closer to the real one than Aria's (D 0.035 vs 0.074), while CLaMP 3 has
      the two level over 1,000 notes and Aria ahead over the first 200;
    - from long MidiCaps test captions, musicar-L-caption version 3 plays the asked key in 80% of the pieces (MIDI-LLM and
      Text2midi 31%, version 2 60%) and the asked tempo in 62% (39% and 32%, version 2 41%).
- **Rejected after testing:** mixture of experts, a bigger pitch head, future-prediction heads, velocity augmentation
  (kept in [`musicar/model/rejected.py`](../musicar/model/rejected.py) with their results).

Full results: [`docs/experiments.md`](experiments.md).

## Architecture

![Captioned music model](figures/architecture.png)

The model sheet shows musicar-L-caption version 3: 477M trainable parameters (the 464M base with full attention, the
two caption adapters, the length and the attribute tables) plus the CLaMP 3 text encoder. The sections are numbered in reading order:

- **1–4: the model.** Captions go through the CLaMP 3 text encoder (its top 2 layers trained with the model) and a
  small learned-query adapter, and become a few vectors inside the note sequence. Each note also gets the instrument
  and two length levels (seconds left, share played). The trunk is 28 pre-norm blocks over compound note tokens. The
  cascade heads pick Δt, instrument, pitch, duration and velocity one after another, each seeing the values already
  chosen.
- **5: the sequence:** where the file and section caption vectors go, and the length levels of each note.
- **6: generation** with the `caption_v3` preset (the other presets differ, see [Generation presets](usage.md#generation-presets)): what the
  caption and the length turn into, classifier-free guidance 4 on the first 32 notes, and the rules of each head: runaway guard, tempo
  lock and gap caps on Δt; the caption's limits, the instrument lock and the push on the instrument; the DRY repetition penalty and the
  end (EOS floor, ramp and stop) on the pitch.
- **7–8: glossary and references.**

## What was found and tested

![What was found and tested](figures/findings.png)

The second sheet holds the evidence behind each part. Its caption results are version 1's:

- **1: the head-to-head** with other open MIDI models ([comparison](comparison.md)).
- **2: the caption fine-tune (F1) and its caption phase**, version 1: the F1 curve, what the 600-step caption phase changed (+0.016 nats per note,
  caption following F at guidance 2 from 0.82 to 1.03, 120-s lengths 44% → 56% within 20%), length control, the
  decoding-settings search and the style hold.
- **3: the section-caption recipe.** Change-aware captions, half of the windows spliced from another file, the
  caption repeated every 64 notes and caption words from section statistics take the 107M pilot's switch score from
  0.06 to 0.98. A counterfactual loss was tested and left out (0.85 with splice and repeat, at 1.8× the step time).
- **4: training curves** behind the design choices: trunk block, base pretraining, output heads (the chain is worth
  0.34 nats per note at 42M) and a grouped-query attention conversion (worked at 107M, broke the 450M, so the caption
  fine-tune kept full attention).
- **5–6: training stages and the audio → MIDI pipeline** (source separation, then transcription per stem).
- **7–8: glossary and references.**

Both sheets are TikZ / pgfplots: [`docs/figures/architecture.tex`](figures/architecture.tex) and
[`docs/figures/findings.tex`](figures/findings.tex) (PDF and SVG next to them).
[`docs/figures/curves_data.py`](figures/curves_data.py) rebuilds the chart data from the run logs and results,
then `pdflatex architecture.tex` and `pdflatex findings.tex` in `docs/figures/`.
