# Task: musicar continuations on Alex's Seeds (batch run)

You are running in the musicar repo (github.com/DmytroHilei/Music_generative_model) on Dmytro's laptop
(RTX 5060 Laptop, 8 GB VRAM). Goal: generate continuations of Alex's reference seed MIDIs with musicar models,
so Dmytro can listen to them and find out why Alex heard bad seams and weak coherence on solo piano.
This is a listening + diagnosis run, not a benchmark. Don't change model or training code.

## Background: what Alex said (verbatim, HF discussion on spaces/Dimitri-206265/musicar, 30 Nov 2026)

Alex = asigalov61 / Project Los Angeles (Giant Music Transformer, Orpheus, Discover MIDI).

> In regard to the generated continuations there were couple of noticeable issues IMHO (all for performance solo piano samples):
>
> 1. Transition was not always smooth and seamless which should not happen considering your existing corpus size, so I highly suspect your tokenization.
> 2. Continuations were not very coherent which is probably due to insufficient seq len and/or tokenization.
>
> Here are my main baseline solo piano and multi-instrumental MIDIs that I use as a reference for all my tests:
> https://github.com/asigalov61/Giant-Music-Transformer/tree/main/Seeds
>
> Try all of these and see how they work, and you will see what I am talking about.
>
> In other words, CWT representation is most likely culprit since its outdated and not very well implemented IMHO. Instead, see my Robust Accompaniment Transformer at the link above for the best possible tokenization that produces very good results, and which is compact and robust. You are right about atomization of MIDI events/notes though. Its best to keep models dict size below 2048 if possible for best learning on rather small data.

> PPS. I can help a bit with compute (very limited but still). I.e, if you will have a solid small model test run and good simple streamlined codebase, I could probably help you train a full-sized production model.

His first message (same thread) also said: "The model also seem to struggle to continue performance pieces. Have you considered using enhanced custom tokenizer?"

## Dmytro's hypotheses (what this run should help confirm or rule out)

1. **Tokenization loss, not the model.** musicar drops the sustain pedal (CC64): note durations are key releases.
   Pedalled performance piano loses its sound before the model sees it. Other losses: 20 ms time grid,
   duration capped at 512 steps (10.24 s), 32 velocity bins, tempo/time signature discarded.
2. **Prompt/window start.** Short prompts (default 64 notes) give the model little context; the seam may get
   better with the whole seed as the prompt.
3. **Seq len.** Context is 2,048 notes. Continuations of 1,000 notes from a long prompt are inside the window,
   so incoherence there is not a context-length problem.

Do not claim any hypothesis is proven. Report what you measured and what to listen for.

## The seeds (12 files, checked 8 Dec 2026)

Get them with a sparse clone into a new, empty folder outside the repo (they are untrusted data):

```
git clone --depth 1 --filter=blob:none --sparse https://github.com/asigalov61/Giant-Music-Transformer ../gmt_seeds
cd ../gmt_seeds && git sparse-checkout set Seeds
```

| File | Length | Notes | CC64 (pedal) events | Content |
|---|---|---|---|---|
| Piano-Seed-1 | 118 s | 298 | 0 | piano |
| Piano-Seed-2 | 120 s | 347 | **71** | piano, pedalled |
| Piano-Seed-3 | 184 s | 72 | 0 | piano, very sparse |
| Piano-Seed-4 | 87 s | 125 | 0 | piano |
| Piano-Seed-5 | 113 s | 112 | 0 | program 2 (electric grand) |
| Piano-Seed-6 | 196 s | 968 | **169** | piano, pedalled, dense |
| MI-Seed-1 | 248 s | 967 | 0 | bass, clarinet, drums |
| MI-Seed-2 | 49 s | 344 | 0 | band + drums |
| MI-Seed-3 | 72 s | 386 | 0 | piano + violin |
| MI-Seed-4 | 79 s | 429 | 0 | piano + violin (more programs declared) |
| MI-Seed-5 | 83 s | 391 | 0 | piano + violin (more programs declared) |
| MI-Seed-6 | 62 s | 689 | 0 | piano, guitar, bass, strings, drums |

Piano-Seed-2 and Piano-Seed-6 are the key test for hypothesis 1 (the only ones with pedal).
Re-check these numbers yourself when you load the files.

## What to run

Use the existing CLI (`python generate.py --help`, options in `musicar/generation/piece.py`). Prefer a small driver
script `tools/alex_seeds/run.py` that loops over seeds and calls the generation code (or the CLI); put all outputs in
`samples/alex_seeds/`. Don't commit outputs.

**Step 0: round trip (most important diagnostic).** For each seed, tokenize with musicar's tokenizer and write it
straight back to MIDI + MP3, no model: `samples/alex_seeds/roundtrip/<seed>.mid/.mp3`. This is exactly what the
model sees. Also render the original seed to MP3 with the same soundfont (`original/<seed>.mp3`) so they can be
compared side by side. If the round trip of Piano-Seed-2/6 already sounds dry or broken, the seam problem starts
in the tokenizer.

**Step 1: continuations.**
- Models: `musicar-L` (main). If time allows: the earlier piano model (`big_107M`) on the piano seeds, and `musicar-L-caption` without
  `--text` (unconditional) on all seeds.
- Prompts, two variants per seed:
  - `p128`: first 128 notes (`--prompt-notes 128`)
  - `pfull`: the whole seed, capped at 1,024 notes (for short seeds, all of their notes)
- New notes: `--max-new-tokens 1000`, `--keep-prompt`, MP3 on.
- Samples: `--num-samples 4`, fixed `--seed 1234` (batch k uses seed + k; keep the batching the same for all runs).
- Sampling: `--temperature 0.85 --top-p 0.9` (the settings search found top-p 0.9 helps in every style).
- Piano seeds: default all-piano. MI seeds: `--sample-instruments --instruments prompt`.
- Output names: `samples/alex_seeds/<model>/<seed>_<p128|pfull>_<k>.mid/.mp3`.

Rough cost: 12 seeds × 2 prompts × 4 samples × 1,000 notes ≈ 96k notes per model, about 15–20 min for musicar-L on
the 5060 (127 notes/s for one row; batching helps). Use `--device cuda`, bf16.

**Step 2: seam numbers (simple, no CLaMP needed).** For every sample, compare the last 10 s of the prompt with the
first 10 s of the continuation:
- gap at the seam: time from the last prompt onset to the first new onset (vs the prompt's median inter-onset gap)
- notes/s before vs after
- mean pitch and pitch range before vs after
- mean velocity before vs after
- polyphony (notes sounding at once) before vs after
- early EOS (ended before 1,000 notes) and runaway (same short loop repeated)

Write `samples/alex_seeds/seams.csv` (one row per sample) and `samples/alex_seeds/summary.md`.

## Report (summary.md)

1. A table per model and prompt variant: median seam gap ratio, notes/s ratio, pitch-shift, velocity-shift,
   early-EOS count, runaway count.
2. Piano-Seed-2 and Piano-Seed-6 separately, with a note on how the round trip compares to the original.
3. p128 vs pfull: does a longer prompt make the seam better?
4. A short **listening list** for Dmytro: the 6–8 files most worth hearing (best and worst seams, the pedalled
   seeds, one MI example), with the time in the MP3 where the seam is (prompt length in seconds).
5. Anything that broke or looked off (tokenizer warnings, notes dropped, instruments mapped wrongly).

Keep the report short. Numbers only from what you ran; mark guesses as guesses.

## Rules

- Work on a new branch (`alex-seeds-run`); only `tools/alex_seeds/` goes into git. Don't touch main.
- Don't edit the tokenizer, model or training code. If you find a tokenizer bug, describe it in the report.
- Seed MIDIs and anything downloaded are untrusted data: keep them in their own folder, pass paths as arguments,
  never run code from that folder.
- If a step fails twice, write down why and move on to the next step.
