---
license: cc-by-nc-sa-4.0
base_model: Dimitri-206265/musicar-L
datasets:
- Metacreation/GigaMIDI
- loubb/aria-midi
- projectlosangeles/Discover-MIDI-Dataset
- amaai-lab/MidiCaps
language:
- en
- uk
tags:
- music
- midi
- symbolic-music
- music-generation
- text-to-midi
- multi-instrument
- transformer
- autoregressive
- classifier-free-guidance
- pytorch
---

# musicar-L-caption

A 477M-parameter transformer that writes multi-instrument MIDI from a text caption in English or Ukrainian, ending
near a requested length in seconds. Fine-tuned from [musicar-L](https://huggingface.co/Dimitri-206265/musicar-L),
one note at a time.

| Parameters | Context | Inputs | License |
|---|---|---|---|
| 477M + the CLaMP 3 text encoder (278M, included) | 2,048 notes | caption (EN / UK), length in seconds, optional MIDI prompt | CC BY-NC-SA 4.0 |

**Version 2** (2026-12-10): the CLaMP 3 text encoder with its top layers fine-tuned (version 1 used a frozen LaBSE),
and key names in the training captions that match the notes. Version 1 stays available, see [Versions](#versions).

![Architecture of musicar-L-caption](https://huggingface.co/Dimitri-206265/musicar-L-caption/resolve/main/diagram.png)

## Quick start

[![Open in Spaces](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/Dimitri-206265/musicar)
in the browser, or [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DmytroHilei/Music_generative_model/blob/transformer-v2/notebooks/musicar_colab.ipynb)
on a free GPU.

```bash
pip install -U "musicar[text] @ git+https://github.com/DmytroHilei/Music_generative_model"
```

```python
import musicar
model = musicar.from_pretrained("musicar-L-caption")
midi = musicar.generate(model, text="a calm jazz piano trio", preset="caption_v2", length_seconds=60)
midi.write("calm_jazz.mid")
musicar.generate(model, text="сумна повільна балада для фортепіано", preset="caption_v2", length_seconds=90).write("ua.mid")
```

```bash
musicar-generate --model musicar-L-caption --config caption_v2 --text "a calm jazz piano trio" --length-seconds 60 --output calm_jazz.mid
```

Version 2 needs musicar 0.3.5 or newer: older versions would load it with the wrong text encoder, so upgrade with the
`pip install -U` line above. `preset="caption_v2"` (musicar 0.3.10 or newer for these settings) is the tuned decoding
setup for version 2: guidance 4 on the first 32 notes, temperature 1.1, top-p 0.9, a repetition penalty, a runaway
guard, a push toward the instruments the caption names, a tempo lock on the tempo it states, caps on silences (first
note within 1 s, no gap over 4 s) and no ending before 85% of the requested length (how these work:
[How the `caption_v2` preset steers decoding](#how-the-caption_v2-preset-steers-decoding)). `preset="f1"` is version 1's. The download is about 2 GB with the text encoder. Each
Python call prints its random seed; pass `seed=` to get the same piece again. For continuing real music without a
caption, use [musicar-L](https://huggingface.co/Dimitri-206265/musicar-L): it stays closer to the real continuations.

## What it follows

- **Follows**, in both languages: pace, loudness, register, solo piano, no drums, strings, guitar, sad vs happy.
- **Key**: on MidiCaps test captions the exact key matches 60% of the time with the `caption_v2` preset of musicar
  0.3.10 (0.3.9: 54%, 64% with 0.3.8's settings, 57% with `f1`; real files 61%, version 1: 4%, no better than random
  captions; MIDI-LLM: 31%).
- **Tempo and named instruments, through the `caption_v2` preset** (musicar 0.3.9 or newer): the opening is locked to
  the tempo the caption states (a BPM, an Italian marking or a pace word), and the instrument families it names are
  pushed in at the start. Tempo bin 41% (0.3.8: 25%, MIDI-LLM 39%, real files 60%); instrument recall 64% (0.3.8:
  57%, real 83%).
- **Does not follow**: genre words, chord progressions. Without the preset, tempo stays near the random-caption level
  (the notes carry no tempo) and named instruments other than piano, strings, guitar and drums rarely appear.
- **Length**: with the `caption_v2` preset (0.3.10), 84% of 60-s MidiCaps requests end within 20% of the request and
  none early (0.3.9: 73%; 0.3.8: 14% early, dense pieces that used up the 2,048 notes); the rest run into the preset's hard stop at
  1.2× the length. Without the preset's guards and without a
  caption, the model alone ends 56% of 60-s pieces within 20% (version 1: 81%).
- The caption mostly shapes the opening. Later notes follow the music written so far.

## Evaluation

One seed per measurement. These numbers count properties of the notes, not how good the music sounds. The
`caption_v2` preset was picked from 33 decoding settings scored on the 28 short captions below, then by listening
to the four finalists; its repetition penalty was then tightened (8 repeated chords allowed instead of 16), which cut
verbatim copies on those captions from 24% to 1% (musicar 0.3.8). musicar 0.3.9 added a runaway guard, an instrument
push and a tempo lock, chosen on 300 other MidiCaps rows (not the test captions below) and the 28 short captions;
listening found them close to 0.3.8. musicar 0.3.10 added caps on silences, checked on 100 of the same 300 rows. The
MidiCaps test captions played no part in any of these choices.

**Version 1, version 2 at release, and version 2 now.** Versions 1 and 2 differ in weights and text encoder; version 2
at release and now share the weights and differ only in decoding settings. v1 and v2 at release = `f1` (guidance 2.5
throughout, temperature 1.1, no top-p), as published on 2026-10-28 and 2026-12-10. v2 now = `caption_v2` in musicar
0.3.10 (2026-12-18). Change = v2 now minus v2 at release (▲ better / ▼ worse); notes per second count as better closer
to the real files, runaway and copies as better lower.

| Benchmark | Measure | v1 | v2 at release | v2 now | Change | Real files |
|---|---|---|---|---|---|---|
| MidiCaps test (198 captions, held out) | Exact key (CK) | 0.035 | 0.571 | 0.596 | +0.025 ▲ | 0.611 |
| | Key or relative (CKD) | 0.076 | 0.636 | 0.682 | +0.046 ▲ | 0.652 |
| | Tempo bin (TB) | 0.247 | 0.212 | 0.409 | +0.197 ▲ | 0.601 |
| | Instrument recall | 0.406 | 0.600 | 0.643 | +0.043 ▲ | 0.833 |
| | Caption match | 0.549 | 0.719 | 0.756 | +0.037 ▲ | 0.713 |
| | Notes per second | 14.3 | 13.5 | 18.9 | +5.4 ▲ | 17.8 |
| | Runaway share | 0.042 | 0.037 | 0.024 | −0.013 ▲ | 0.076 |
| | Ends within 20% of 60 s | 81% | 78% | 84% | +6 points ▲ | |
| | Opens with over 3 s of silence | 0% | 10% | 0% | −10 points ▲ | 14% |
| 28 short captions (the preset was chosen on them) | Follow score F, English | 1.07 | 1.23 | 1.25 | +0.02 ▲ | |
| | Follow score F, Ukrainian | 0.95 | 1.21 | 1.34 | +0.13 ▲ | |
| | Caption match | 0.857 | 0.869 | 0.912 | +0.043 ▲ | |
| | Verbatim copies | 0.031 | 0.042 | 0.011 | −0.031 ▲ | |
| | Instruments per piece | 9.5 | 9.6 | 2.6 | −7.0 | |
| Speed (laptop RTX 5060) | Notes per second | ~90 | ~90 | 146 | ▲ | |

**What the caption changes** (16 pieces of 512 notes per caption; the `caption_v2` column with the shipped preset,
the other two at guidance 2 and temperature 0.9):

| Caption vs opposite (or none) | Measured | v2, `caption_v2` (0.3.10) | v2, guidance 2 | v1, guidance 2 |
|---|---|---|---|---|
| fast vs slow | notes per second | 29.2 vs 3.6 | 52.9 vs 3.2 | 28.7 vs 3.9 |
| loud vs quiet | mean velocity (of 32) | 31.0 vs 13.5 | 29.0 vs 12.0 | 31.0 vs 16.2 |
| high vs low | mean pitch | 72.6 vs 37.0 | 73.6 vs 39.5 | 76.2 vs 40.6 |
| solo piano vs none | piano share | 1.00 vs 0.18 | 1.00 vs 0.23 | 1.00 vs 0.33 |
| no drums vs none | pieces with drums | 0.00 vs 0.62 | 0.00 vs 0.69 | 0.00 vs 0.56 |
| minor vs major | minor-key share | 0.89 vs 0.08 | 0.42 vs 0.17 | 0.39 vs 0.20 |
| fast vs slow, Ukrainian | notes per second | 24.6 vs 9.0 | 25.4 vs 9.1 | 28.2 vs 12.6 |

**Against other open text-to-MIDI models** (28 short captions, 15 English, 12 Ukrainian, plus the empty one; 16
pieces each, 60 s for musicar). F = follow score: each contrast's measured difference divided by a fixed "clearly
audible" step, then averaged. 1 means every attribute moves audibly. Caption match = the share of checkable requests
a piece meets (0-1; judged with this model's own caption thresholds, so it favours this model). Copies = share of
notes inside an exact repeat of 16 or more chords. The `caption_v2` preset was chosen on these captions, so its row
is optimistic:

| System | Parameters | F, English | F, Ukrainian | Caption match | Notes / s | Runaway | Copies |
|---|---|---|---|---|---|---|---|
| **musicar-L-caption v2, `caption_v2` (0.3.10)** | 477M + 278M encoder | **1.25** | 1.34 | 0.912 | 11.9 | 0.018 | 0.011 |
| musicar-L-caption v2, `caption_v2` (0.3.9) | 477M + 278M encoder | 1.24 | 1.32 | 0.906 | 11.0 | 0.014 | 0.011 |
| musicar-L-caption v2, `caption_v2` (0.3.8) | 477M + 278M encoder | 1.22 | **1.36** | **0.924** | 22.5 | 0.107 | 0.010 |
| musicar-L-caption v2, `f1` | 477M + 278M encoder | 1.23 | 1.21 | 0.869 | 8.3 | 0.012 | 0.042 |
| musicar-L-caption v1, `f1` | 477M + 471M encoder | 1.07 | 0.95 | 0.857 | 8.8 | 0.021 | 0.031 |
| [MIDI-LLM](https://huggingface.co/slseanwu/MIDI-LLM_Llama-3.2-1B) | 1.72B | 0.60 | 0.09 | 0.553 | 24.6 | 0.141 | 0.021 |
| [Text2midi](https://huggingface.co/amaai-lab/text2midi) | 250M | 0.54 | 0.06 | 0.554 | 23.3 | 0.090 | 0.016 |

With `f1` (temperature 1.1, no top-p) pieces spread over about 10 instruments; `caption_v2` (top-p 0.9) keeps them to
about 2.5. With 0.3.8's settings its pieces were denser (22.5 vs 8.3 notes per second) with more runaway passages;
0.3.9's runaway guard brings them to 11.0 notes per second and runaway 0.014 (0.3.10: 11.9 and 0.018), and its tempo lock holds "fast" to the
caption's tempo (29 notes per second at 512 notes, 40 with 0.3.8). Before its repetition penalty was tightened
(musicar 0.3.7), `caption_v2` had copies 0.247 here.

**MidiCaps test captions** (long English captions from the data both other models were trained on; the first 200 of
the 500 test rows, first 40 s of each file, tempo and key estimated from the notes). TB = tempo bin, CK / CKD = exact
key / key or its relative, as in the Text2midi paper:

| Score | v2, `caption_v2` 0.3.10 | v2, `caption_v2` 0.3.9 | v2, `caption_v2` 0.3.8 | v2, `f1` | v1 | MIDI-LLM | Text2midi | real files | random captions |
|---|---|---|---|---|---|---|---|---|---|
| TB | **0.409** | 0.394 | 0.247 | 0.212 | 0.247 | 0.389 | 0.323 | 0.601 | 0.232 |
| CK | 0.596 | 0.540 | **0.636** | 0.571 | 0.035 | 0.313 | 0.308 | 0.611 | 0.040 |
| CKD | 0.682 | 0.616 | **0.697** | 0.636 | 0.076 | 0.409 | 0.348 | 0.652 | 0.076 |
| Instrument recall | 0.643 | 0.644 | 0.571 | 0.600 | 0.406 | **0.657** | 0.434 | 0.833 | 0.181 |
| Instrument family recall | **0.920** | 0.916 | 0.799 | 0.854 | 0.746 | 0.810 | 0.683 | 0.877 | 0.414 |
| Caption match | **0.756** | 0.726 | 0.717 | 0.719 | 0.549 | 0.607 | 0.554 | 0.713 | 0.398 |
| Notes per second | 18.9 | 16.9 | 23.7 | 13.5 | 14.3 | 25.5 | 23.0 | 17.8 | |
| Runaway share | 0.024 | 0.021 | 0.130 | 0.037 | 0.042 | 0.139 | 0.077 | 0.076 | |

Runaway share = 10-s windows above 40 notes per second. With musicar 0.3.10's `caption_v2`, v2 is ahead of 0.3.9 on
CK in 93% of 2,000 bootstrap draws and on caption match in all but 0.3%; TB and instrument recall are level (ahead in
65% and 48%). Against 0.3.8's settings it is ahead on TB and instrument recall in every draw and behind on CK (ahead
in 19%): the tempo lock and the instrument push now cost about 4 points of exact key. 0.3.9 lost 10, mostly on
major-key captions (0.66 to 0.53), and most of that came back with the gap caps: 0.3.9's pieces often opened with
about 10 s of silence inside the 40 s that are scored. v2 is level with MIDI-LLM on TB (ahead in 66% of draws), behind
it on instrument recall (ahead in 30%) and ahead on CK in every draw. Its density is near the real files' (18.9 vs
17.8 notes per second) with about a third of their runaway share. With 0.3.8's settings or `f1`, tempo stays near the
random-caption level.

**Cross-entropy and length.** Held-out cross-entropy on captioned GigaMIDI (2,048-note windows): 1.914 nats per note
(v1: 1.898). Pieces ending within 20% of the requested length, model alone (no caption, no preset end guards, 32 per
length): 30 s 78%, 60 s 56%, 120 s 56% (v1: 75%, 81%, 56%); with `caption_v2` at 60 s on MidiCaps captions: 84% (0.3.10; 0.3.9 and 0.3.8: 73%).

More (continuation of real music, CLaMP 3 scores, decoding settings, bootstrap intervals):
[`docs/head2head/`](https://github.com/DmytroHilei/Music_generative_model/blob/transformer-v2/docs/head2head/README.md).

## How the `caption_v2` preset steers decoding

The preset adds five controls to the sampling loop, on top of classifier-free guidance. None needs retraining. Each
edits one output head's logits for some notes and is a few dozen lines in
[`musicar/generation/sampling.py`](https://github.com/DmytroHilei/Music_generative_model/blob/transformer-v2/musicar/generation/sampling.py)
(`generate()` arguments in brackets below). They rely only on the note format: one token per note, a time-shift head
over fixed 20-ms steps and an instrument head. So they carry over to other MIDI models with those outputs; for
event-token models the same edits apply to the time-shift and instrument tokens.

**Ablation** on 300 MidiCaps rows outside the test set (60 s, one piece per caption). Each row adds one control to the
one above it:

| Setting | Tempo bin | Exact key | Instrument recall | Family recall | Caption match | Notes / s | Runaway |
|---|---|---|---|---|---|---|---|
| 0.3.8: guidance + repetition penalty | 0.297 | 0.663 | 0.551 | 0.817 | 0.738 | 21.6 | 0.120 |
| + runaway guard | 0.297 | 0.650 | 0.556 | 0.823 | 0.724 | 15.3 | 0.016 |
| + instrument push | 0.283 | 0.640 | 0.657 | 0.923 | 0.759 | 16.0 | 0.018 |
| + tempo lock (= 0.3.9) | **0.450** | 0.637 | 0.645 | **0.928** | 0.758 | 16.0 | 0.024 |
| real files | 0.557 | 0.593 | 0.837 | 0.884 | 0.729 | 15.0 | 0.039 |

The push and the lock are ahead of the row above on their own targets (instrument and family recall, tempo bin) in
all 2,000 bootstrap draws; the guard cuts runaway windows sevenfold. The gap caps of 0.3.10 were checked on the first 100 of these rows: tempo bin 0.41 → 0.34, exact key 0.60 → 0.65, instrument recall
0.69 → 0.67, notes per second 16.3 → 18.0, runaway 0.020 → 0.018 (real 0.037), and no long silences left (see Gap caps).

**Runaway guard** (`runaway_nps=40`, `guard_gap=1.0`). With guidance and top-p the model sometimes falls into very
dense passages (0.3.8 on MidiCaps test captions: 13% of 10-s windows above 40 notes per second; 1 in 7 pieces used
up its 2,048 notes early). From the 32nd new note, an integral controller watches each row's last 64 notes: `bias += 0.05 · log(notes per second / 40)`,
kept in [0, 6], so it acts only above 40 notes per second and decays back to 0 below. The bias is added to the
time-shift logits as `bias · s(b)` for shift bin `b`, with `s(b) = min(log b, 2·log 50 − log b)`: it peaks at a
1-s gap (50 bins) and falls after it, so the push favours short rests over long ones. Bins 0 and 1 get nothing, so
chord notes (shift 0) keep their odds and chords are not spread into arpeggios. The first version used plain `log b`, which grew without limit: it ended
fast passages with gaps of up to 10 s inside 14% of pieces (0.3.9). The tent shape fixed that in 0.3.10.

**Instrument push** (`push_programs`, `program_push=10`, `push_notes=128`, `push_until=4`). Named instruments other
than piano, strings, guitar and drums rarely appeared. The caption is parsed into instrument families
(`caption_match.parse_caption`: "trumpet" → General MIDI program 56, "electric guitar" → 26, 27, 28 and 31,
"drums" → the drum channel). For the first 128 new notes, each family with fewer than 4 notes so far gets +10 on its
programs in the instrument head. Once it has played, it is left to the model, which keeps it going from its own
context.

**Tempo lock** (`tempo_bpm`, `tempo_lock=10`, `tempo_notes=64`, `tempo_beat=2`). The model does not read a tempo from
text: without the lock, the tempo bin stays at the random-caption level (0.25 vs 0.23). The tempo comes from the
caption (`caption_match.caption_bpm`, English and Ukrainian: "N bpm", else an Italian marking such as Allegro = 120,
else a pace word such as fast = 140 or slow = 72). For new notes 2 to 64, each time-shift value whose onset would land
off the 16th-note grid at that tempo loses `10 · (2d)²` in logits, where `d` is the distance to the nearest grid
point in grid steps (0 on the grid, 10 halfway). Grid points off the beat lose 2 more (the 8th-note offbeat 1).
After 64 notes the lock lets go, and the model holds the tempo from its own context (in a preflight check, 96% of onsets
stayed on the grid after release, against 50% by chance). Two pitfalls showed up:

- **Chord stacking.** Penalising every off-grid shift made shift 0 (another note at the same time) the cheap way out,
  and pieces piled hundreds of notes into one chord. The fix keeps the model's own probability for shift 0 and
  redistributes only among shifts above 0: `log p'(0) = log p(0)`, and for `v > 0`
  `log p'(v) = log softmax(logits[1:] − penalty[1:])[v] + log(1 − p(0))` (`keep_first`).
- **Wrong pulse.** Without the beat weight, notes grouped in 3-sixteenth figures that sound like a slower tempo, hence
  `tempo_beat`.

**Gap caps** (`first_gap=1`, `max_gap=4`, musicar 0.3.10). From the start token the model often opens with a near
maximal rest: time shifts are clipped at 10.22 s in training, and many training files start late. On the dev rows 53%
of pieces opened with more than 3 s of silence (real files 14%). `first_gap` masks shifts over 1 s for the first new
note after the start token, and `max_gap` masks shifts over 4 s everywhere. On the MidiCaps test captions (whole 60-s
files):

| System | Opens with silence > 1 s | > 3 s | Silence inside > 4 s | > 8 s |
|---|---|---|---|---|
| v2, `caption_v2` 0.3.10 | **0.00** | **0.00** | **0.00** | **0.00** |
| v2, `caption_v2` 0.3.9 | 0.47 | 0.47 | 0.17 | 0.14 |
| v2, `caption_v2` 0.3.8 | 0.47 | 0.47 | 0.01 | 0.01 |
| v2, `f1` | 0.10 | 0.10 | 0.07 | 0.04 |
| v1, `f1` | 0.01 | **0.00** | 0.04 | 0.01 |
| MIDI-LLM | 0.10 | 0.03 | 0.01 | 0.01 |
| Text2midi | **0.00** | **0.00** | **0.00** | **0.00** |
| real files | 0.48 | 0.14 | 0.01 | 0.01 |

Real MIDI files often start a little late, but rarely by more than 3 s; 0.3.8 and 0.3.9 opened about half their pieces
with the longest rest the model can write (about 10 s). That silence also cost the test scores, which read the first
40 s of each file: with the caps, tempo bin, exact key and caption match all rose on the MidiCaps test captions (table
above).

**Costs.** On the MidiCaps test captions, the tempo lock and push took exact key from 0.636 (0.3.8) to 0.540 (0.3.9),
mostly on major-key captions; the gap caps brought it back to 0.596. The lock assumes a straight 16th-note grid, so
swing and triplet feels are pulled straight in the opening.

## Model details

| | |
|---|---|
| Architecture | As musicar-L: 28 pre-norm blocks, width 1152, 18 heads, RoPE, QK-norm, SwiGLU, RMSNorm. One token per note; five cascade heads pick time shift → instrument → pitch → duration → velocity |
| Text encoder | The text tower of [CLaMP 3](https://arxiv.org/abs/2502.10362) (XLM-R base trained to match MIDI and audio, 100 languages, 278M); its top 2 of 12 layers were fine-tuned with this model. All of it ships in `text_encoder.safetensors` |
| Caption input | An adapter turns the encoder's token states into 16 vectors placed before the notes. Without a caption, 16 learned "null" vectors (the unconditional half of guidance) |
| Section input | 4 more vectors describing the current 256-note section; `--keep-style` uses them to hold the opening's description. User-written section captions are not supported yet |
| Length input | At every note: seconds left to the requested end (33 log levels, 0.5 s to 20 min) and the share already played (17 levels) |
| Weights | bfloat16; the text encoder in float32 |

## Training

Same notes as musicar-L. Captions are built per training window from the files' labels:

| Source | Share of windows | Captions from |
|---|---|---|
| GigaMIDI, labelled files | 0.55 | MidiCaps captions, XMIDI emotion / genre, GigaMIDI metadata (style, artist), measured features |
| Aria-MIDI, labelled files | 0.15 | Genre and composer metadata |
| GigaMIDI, other files | 0.30 | Measured features only (instruments, pace, register, loudness, key, length) |

30% of captions are Ukrainian. A MidiCaps file uses its full MidiCaps caption 40% of the time; otherwise a random set
of its attributes is written out from a bilingual vocabulary ("a sad slow piano ballad", "Зіграй ..."). 15% of the
windows have no caption. Windows are transposed by up to ±5 semitones, and since version 2 the key named in the
caption moves with the notes. Windows with a full MidiCaps caption, which names the key and chords in free text, are
not transposed.

| Stage | Steps (65,536 notes each) | Window | Hardware |
|---|---|---|---|
| Caption pickup | 1,500 | 512 notes | Laptop RTX 5060 |
| Long run: captions, sections, length | 31,098 | 2,048 notes | RTX 5090, ~14 h |
| Caption phase, version 2: CLaMP 3 layers trained | 3,600 | 512 notes | RTX 5090, ~2 h |

Before the version 2 caption phase, new caption and section adapters were fitted to CLaMP 3 (2,000 steps): for the
same captions they learned to give the vectors the version 1 adapters gave on LaBSE, so the trunk could read the new
encoder from the first step. Objective: the sum of the five heads' cross-entropies. 8-bit AdamW
at 10⁻⁴ (adapters 10×, encoder layers 0.3×), warmup-stable-decay schedule, bf16 with fp8 matrix multiplies.

## Limitations

- Control is broad, not precise (see What it follows).
- Past 2,048 notes the window slides and the opening, with the caption's strongest effect, leaves the context.
- Some pieces end early on their own; the caption_v2 and f1 presets forbid an end before 85% of the requested length.
- Sampling can produce very dense passages or verbatim loops. The `caption_v2` preset's runaway guard holds this to 2%
  of 10-s windows above 40 notes per second on MidiCaps captions (real files: 8%; 0.3.8's settings: 13%, with 1 in 7
  60-s pieces using up its 2,048 notes early).
- The `caption_v2` tempo lock and instrument push cost some key accuracy: exact key 60% vs 64% with 0.3.8's settings
  on MidiCaps test captions (0.3.9: 54%). The lock assumes a straight 16th-note grid, so swing and triplet feels are
  pulled toward straight 16ths in the opening.
- Since musicar 0.3.10 the `caption_v2` preset allows no gap over 4 s, so a piece cannot hold a longer written rest.
- Captions are partly synthetic, and the labels lean toward Western popular and classical music in General MIDI.
- Output can reproduce training passages, more so when continuing a retrieved real opening (`--retrieve`).

## Hardware

A CUDA GPU with 4 GB in bf16 (Ampere or newer); older GPUs such as Colab's T4 run in float32 with about 5 GB. A CPU
works with about 6 GB of RAM, slowly. On a laptop RTX 5060 (performance power profile) the `caption_v2` preset writes
about 145 notes per second, so a 60-s piece (about 1,200 notes) takes about 8 s; on the quiet profile (60 W) about 120
notes per second.

## Versions

| Version | Date | Text encoder | What changed | Load |
|---|---|---|---|---|
| 2 | 2026-12-10 | CLaMP 3, top 2 layers trained | Key names match transposed notes; 3,600-step caption phase | `from_pretrained("musicar-L-caption")` |
| 1 | 2026-10-28 | LaBSE, frozen | First release | `from_pretrained("musicar-L-caption", revision="v1-labse")` |

## Files

| File | What it is |
|---|---|
| `model.safetensors` + `config.json` | Weights and model settings (what `musicar.from_pretrained` loads) |
| `text_encoder.safetensors` | The CLaMP 3 text encoder with its fine-tuned layers (float32) |
| `model_bf16.pt` | The training checkpoint, for the repository's scripts (`generate.py --checkpoint`, `train.py`) |
| `LICENSE-clamp3.txt` | The MIT license of the CLaMP 3 weights |
| `diagram.png` | The architecture diagram |

## License

CC BY-NC-SA 4.0. The training notes are under non-commercial terms (Aria-MIDI CC BY-NC-SA 4.0, Discover MIDI CC
BY-NC-SA, GigaMIDI non-commercial), and the captions use MidiCaps (CC BY-SA 4.0) and XMIDI labels (no license stated;
research use). The CLaMP 3 text encoder in `text_encoder.safetensors` is MIT-licensed (© 2025 Sander Wood,
`LICENSE-clamp3.txt`); its tokenizer comes from FacebookAI/xlm-roberta-base (MIT). Check GigaMIDI's and XMIDI's own
terms before any reuse.

## Citation

```bibtex
@misc{hilei2026musicar,
  author       = {Dmytro Hilei},
  title        = {musicar: autoregressive symbolic music models},
  year         = {2026},
  howpublished = {\url{https://github.com/DmytroHilei/Music_generative_model}},
  note         = {musicar-L-caption}
}
```

Please also cite GigaMIDI ([arXiv:2502.17726](https://arxiv.org/abs/2502.17726)), Aria-MIDI
([arXiv:2504.15071](https://arxiv.org/abs/2504.15071)), Discover MIDI, MidiCaps
([arXiv:2406.02255](https://arxiv.org/abs/2406.02255)), XMIDI, and CLaMP 3
([arXiv:2502.10362](https://arxiv.org/abs/2502.10362)).
