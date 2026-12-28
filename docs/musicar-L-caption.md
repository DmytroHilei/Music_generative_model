# musicar-L-caption: measurements and details

The long version of the [model card](model_cards/musicar-L-caption.md). Raw scores: [`head2head/`](head2head/README.md).

## What it follows

- **Follows**, in both languages: pace, loudness, register, minor and major, solo piano, no drums, strings, guitar.
- **Key**: on MidiCaps test captions the exact key matches 80% of the time (version 2: 60%, MIDI-LLM: 31%). Real files reach
  only 61%, because the key is estimated from the notes and real songs change key. If a caption asks for minor or major
  without naming a key, each piece gets a random key in that mode; `seed=` repeats it.
- **Tempo**: 62% land in the asked tempo bin (version 2: 41%, MIDI-LLM: 39%, real files: 60%).
- **Named instruments**: 69% appear (version 2: 64%, MIDI-LLM: 66%, real files: 83%).
- **Length**: 93.5% of 60-s MidiCaps requests end within 20% of the request and none early (version 2: 84%); the rest stop at
  1.2× the length. Without a caption and the preset's guards, the model alone does so for 72% of 60-s pieces (32 pieces).
- **Does not follow** chord progressions. Genre words fill a genre table, but how well the music follows them was not
  measured.
- The caption mostly shapes the opening. Later notes follow the music written so far.

## Evaluation

One seed per measurement. These numbers count properties of the notes, not how good the music sounds. Version 2 =
`caption_v2` in musicar 0.3.10, version 3 = `caption_v3`. The `caption_v3` settings were chosen on 300 other MidiCaps captions
with an earlier build of version 3; the 28 short captions served as a check there, and the minor / major handling was added after a
test on them, so the short-caption numbers are optimistic for every version. The MidiCaps test captions played no part in any choice.

Change = version 3 minus version 2 (▲ better / ▼ worse; notes per second and copies count as better closer to the real files).
Shares in the text are of 2,000 paired bootstrap draws.

| Benchmark | Measure | v1 | v2 | v3 | Change | Real files |
|---|---|---|---|---|---|---|
| MidiCaps test (198 captions, held out) | Exact key (CK) | 0.035 | 0.596 | **0.803** | +0.207 ▲ | 0.611 |
| | Key or relative (CKD) | 0.076 | 0.682 | **0.854** | +0.172 ▲ | 0.652 |
| | Tempo bin (TB) | 0.247 | 0.409 | **0.621** | +0.212 ▲ | 0.601 |
| | Instrument recall | 0.406 | 0.643 | **0.686** | +0.043 ▲ | 0.833 |
| | Instrument family recall | 0.746 | **0.920** | 0.914 | −0.006 ▼ | 0.877 |
| | Caption match | 0.549 | 0.756 | **0.829** | +0.073 ▲ | 0.713 |
| | Notes per second | 14.3 | **18.9** | 14.5 | −4.4 ▼ | 17.8 |
| | Runaway share | 0.042 | 0.024 | **0.003** | −0.021 ▲ | 0.076 |
| | Ends within 20% of 60 s | 81% | 84% | **93.5%** | +9.5 points ▲ | |
| 28 short captions | Follow score F, English | 1.07 | **1.25** | 1.23 | −0.02 ▼ | |
| | Follow score F, Ukrainian | 0.95 | **1.34** | 1.30 | −0.04 ▼ | |
| | Caption match | 0.857 | 0.912 | **0.943** | +0.031 ▲ | |
| | Verbatim copies | 0.031 | 0.011 | **0.147** | +0.136 ▲ | 0.120 |
| | Instruments per piece | 9.5 | 2.6 | 2.5 | −0.1 | |
| Speed (laptop RTX 5060) | Notes per second, at release | 95 | 145 | 145 | | |
| | Notes per second, musicar 0.4.8 | 165 | 195 | 195 | | |

Speeds: one piece at a time, each version with its own preset. Version 1 is slower because its preset keeps guidance on for the
whole piece, versions 2 and 3 for the first 32 notes. In its first release (0.3.5) version 2 used that preset too and wrote 95.

On MidiCaps captions version 3 is ahead of version 2 on key, tempo and caption match in every draw and on instrument recall in
96%. Its pieces are sparser than the real files. On short captions the two follow about equally well.

**Repeats.** Copies = share of notes inside an exact repeat of 16 or more chords. Real songs repeat too: over the first 60 s of
489 MidiCaps songs the share is 0.120. Version 3 is near that on short captions (0.147, up to about 0.4 on vague ones such as "a
deep, low-pitched piece") and below it on detailed ones (0.019 against 0.117 over 40 s). Version 2's stricter penalty keeps
copies near zero.

**Blind listening.** One listener (the author), 25 captions, three unlabelled pieces per caption, each the best of 4 by the
automatic caption score: version 2, this model, and a second version 3 build with a shorter caption phase.

| | v2 | v3 (this model) | v3, shorter phase |
|---|---|---|---|
| Liked best | 8 | 8 | 9 |
| Fits the caption best | 7 | 11 | 7 |
| Marked as stuck in a loop | 3 | 0 | 0 |

With 25 captions none of these gaps is beyond chance.

**What the caption changes** (16 pieces of 512 notes per caption; "preset" = the version's shipped preset, "guidance 2" = no
preset, temperature 0.9):

| Caption vs opposite (or none) | Measured | v3, preset | v3, guidance 2 | v2, preset | v2, guidance 2 |
|---|---|---|---|---|---|
| fast vs slow | notes per second | 24.5 vs 3.0 | 21.3 vs 2.8 | 29.2 vs 3.6 | 52.9 vs 3.2 |
| loud vs quiet | mean velocity (of 32) | 30.3 vs 12.2 | 30.2 vs 14.1 | 31.0 vs 13.5 | 29.0 vs 12.0 |
| high vs low | mean pitch | 71.6 vs 41.8 | 72.5 vs 41.5 | 72.6 vs 37.0 | 73.6 vs 39.5 |
| solo piano vs none | piano share | 1.00 vs 0.32 | 1.00 vs 0.54 | 1.00 vs 0.18 | 1.00 vs 0.23 |
| no drums vs none | pieces with drums | 0.00 vs 0.25 | 0.00 vs 0.25 | 0.00 vs 0.62 | 0.00 vs 0.69 |
| minor vs major | minor-key share | 0.92 vs 0.00 | 1.00 vs 0.07 | 0.89 vs 0.08 | 0.42 vs 0.17 |
| fast vs slow, Ukrainian | notes per second | 22.6 vs 4.4 | 17.8 vs 5.2 | 24.6 vs 9.0 | 25.4 vs 9.1 |

**Against other open text-to-MIDI models** (28 short captions, 15 English, 12 Ukrainian, plus the empty one; 16
pieces each, 60 s for musicar). F = follow score: each contrast's measured difference divided by a fixed "clearly
audible" step, then averaged. 1 means every attribute moves audibly. Caption match = the share of checkable requests
a piece meets (0-1; judged with this model's own caption thresholds, so it favours this model):

| System | Parameters | F, English | F, Ukrainian | Caption match | Notes / s | Runaway | Copies |
|---|---|---|---|---|---|---|---|
| **musicar-L-caption v3, `caption_v3`** | 477M + 278M encoder | 1.23 | 1.30 | **0.943** | 9.5 | **0.005** | 0.147 |
| musicar-L-caption v2, `caption_v2` | 477M + 278M encoder | **1.25** | **1.34** | 0.912 | 11.9 | 0.018 | 0.011 |
| musicar-L-caption v1, `f1` | 477M + 471M encoder | 1.07 | 0.95 | 0.857 | 8.8 | 0.021 | 0.031 |
| [MIDI-LLM](https://huggingface.co/slseanwu/MIDI-LLM_Llama-3.2-1B) | 1.72B | 0.60 | 0.09 | 0.553 | 24.6 | 0.141 | 0.021 |
| [Text2midi](https://huggingface.co/amaai-lab/text2midi) | 250M | 0.54 | 0.06 | 0.554 | 23.3 | 0.090 | 0.016 |

**MidiCaps test captions** (long English captions from the data both other models were trained on; the first 200 of
the 500 test rows, first 40 s of each file, tempo and key estimated from the notes). TB = tempo bin, CK / CKD = exact
key / key or its relative, as in the Text2midi paper:

| Score | v3 | v2 | v1 | MIDI-LLM | Text2midi | real files | random captions |
|---|---|---|---|---|---|---|---|
| TB | **0.621** | 0.409 | 0.247 | 0.389 | 0.323 | 0.601 | 0.232 |
| TB or a neighbouring bin | **0.773** | 0.662 | 0.616 | 0.636 | 0.636 | 0.727 | 0.646 |
| CK | **0.803** | 0.596 | 0.035 | 0.313 | 0.308 | 0.611 | 0.040 |
| CKD | **0.854** | 0.682 | 0.076 | 0.409 | 0.348 | 0.652 | 0.076 |
| Instrument recall | **0.686** | 0.643 | 0.406 | 0.657 | 0.434 | 0.833 | 0.181 |
| Instrument family recall | 0.914 | **0.920** | 0.746 | 0.810 | 0.683 | 0.877 | 0.414 |
| Instrument Jaccard | 0.530 | 0.507 | 0.235 | **0.542** | 0.227 | 0.694 | 0.096 |
| Caption match | **0.829** | 0.756 | 0.549 | 0.607 | 0.554 | 0.713 | 0.398 |
| Notes per second | 14.5 | 18.9 | 14.3 | 25.5 | 23.0 | 17.8 | |
| Runaway share | **0.003** | 0.024 | 0.042 | 0.139 | 0.077 | 0.076 | |

Runaway share = 10-s windows above 40 notes per second. Version 3 is ahead of both other models on tempo, key, family recall
and caption match in every draw. On instruments it cannot be separated from MIDI-LLM (ahead on recall in 84% of draws, on
Jaccard in 31%). On tempo it is level with the real files. Scores above the real files' (key, caption match) mean the music
is more clear-cut than real songs, not better.

**Cross-entropy and length.** Held-out cross-entropy on captioned GigaMIDI (2,048-note windows): 1.935 nats per note (v2: 1.914,
v1: 1.898), so its note prediction is slightly worse than the earlier versions'. Pieces ending within 20% of the requested
length, model alone (no caption, no end guards, 32 per length): 30 s 66%, 60 s 72%, 120 s 59% (v2: 78%, 56%, 56%).

More (continuation of real music, CLaMP 3 scores, decoding settings, bootstrap intervals):
[`docs/head2head/`](https://github.com/DmytroHilei/Music_generative_model/blob/main/docs/head2head/README.md).

## How the presets steer decoding

`caption_v3` and `caption_v2` use the same controls with different strengths:

| | `caption_v3` | `caption_v2` |
|---|---|---|
| Guidance | 4 on the first 32 notes, then none | same |
| Temperature, top-p | 1.1, 0.96 | 1.1, 0.9 |
| Repetition penalty (DRY on chords) | 1, after 16 repeated chords | 3, after 8 |
| Instrument push | 5 | 10 |
| Tempo lock | 4 | 10 |
| Holds the opening's style (`keep_style`) | no | yes |
| End-of-piece push near the requested length (`eos_ramp`) | 1 | 0.5 |
| Runaway guard, gap caps, no end before 85% of the length | same | same |

Version 3 reads tempo, key and instruments itself, so it needs less push. On 300 MidiCaps captions outside the test set, the
`caption_v3` settings brought an earlier build of version 3 closer to the real files than `caption_v2` did, and pieces ending
within 15% of the requested length rose from 42% to 83%. The measurements below were made with version 2.

The presets add five controls to the sampling loop, on top of classifier-free guidance. None needs retraining. Each
edits one output head's logits for some notes and is a few dozen lines in
[`musicar/generation/sampling.py`](https://github.com/DmytroHilei/Music_generative_model/blob/main/musicar/generation/sampling.py)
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

**Instrument push** (`push_programs`, `program_push=10` in `caption_v2`, `push_notes=128`, `push_until=4`). Named instruments other
than piano, strings, guitar and drums rarely appeared. The caption is parsed into instrument families
(`caption_match.parse_caption`: "trumpet" → General MIDI program 56, "electric guitar" → 26, 27, 28 and 31,
"drums" → the drum channel). For the first 128 new notes, each family with fewer than 4 notes so far gets +10 on its
programs in the instrument head. Once it has played, it is left to the model, which keeps it going from its own
context.

**Tempo lock** (`tempo_bpm`, `tempo_lock=10` in `caption_v2`, `tempo_notes=64`, `tempo_beat=2`). Version 2 does not read a tempo
from text: without the lock, the tempo bin stays at the random-caption level (0.25 vs 0.23). The tempo comes from the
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
| v3, `caption_v3` | **0.00** | **0.00** | **0.00** | **0.00** |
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

**Costs**, on version 2. On the MidiCaps test captions, the tempo lock and push took exact key from 0.636 (0.3.8) to 0.540 (0.3.9),
mostly on major-key captions; the gap caps brought it back to 0.596. The lock assumes a straight 16th-note grid, so
swing and triplet feels are pulled straight in the opening.

## Model details

| | |
|---|---|
| Architecture | As musicar-L: 28 pre-norm blocks, width 1152, 18 heads, RoPE, QK-norm, SwiGLU, RMSNorm. One token per note; five cascade heads pick time shift → instrument → pitch → duration → velocity |
| Text encoder | The text tower of [CLaMP 3](https://arxiv.org/abs/2502.10362) (XLM-R base trained to match MIDI and audio, 100 languages, 278M); its top 2 of 12 layers were fine-tuned with this model. All of it ships in `text_encoder.safetensors` |
| Caption input | An adapter turns the encoder's token states into 16 vectors placed before the notes. Without a caption, 16 learned "null" vectors (the unconditional half of guidance) |
| Attribute tables | New in version 3: a vector of genre (10 classes), key (24), tempo (24 bins) and instruments (128 + drums), added to the notes. A small network next to the weights reads genre and key from the caption, a parser reads tempo and instruments. What the caption leaves out stays "unknown" |
| Section input | 4 more vectors describing the current 256-note section; `--keep-style` uses them to hold the opening's description. User-written section captions are not supported yet |
| Length input | At every note: seconds left to the requested end (33 log levels, 0.5 s to 20 min) and the share already played (17 levels) |
| Weights | bfloat16; the text encoder in float32 |

## Training

Same notes as musicar-L. Captions are built per training window from the files' labels and, for version 3, from free-text
captions:

| Source | Share of windows | Captions from |
|---|---|---|
| GigaMIDI, labelled files | 0.55 | MidiCaps captions, XMIDI emotion / genre, GigaMIDI metadata (style, artist), measured features |
| Aria-MIDI, labelled files | 0.15 | Genre and composer metadata |
| GigaMIDI, other files | 0.30 | Measured features only (instruments, pace, register, loudness, key, length) |

**Free-text captions (version 3).** Language models running locally wrote captions from each file's computed features and labels
(they never heard the music): Gemma 4 E4B for 236,909 GigaMIDI and 12,361 Aria-MIDI files, Qwen for 14,646 and 1,639. A file
that has one uses it 75% of the time. The Ukrainian ones are machine translations. The captions themselves are not published.

30% of captions are Ukrainian. A MidiCaps file uses its full MidiCaps caption 40% of the time when no free-text caption is
drawn; otherwise a random set of its attributes is written out from a bilingual vocabulary ("a sad slow piano ballad",
"Зіграй ..."). 15% of the windows have no caption. Windows are transposed by up to ±5 semitones, and since version 2 the key
named in the caption moves with the notes. In version 3 captions describe the window's own notes instead of the whole file, name
less common instruments first, and files with less common instruments are drawn up to twice as often.

| Stage | Steps (65,536 notes each) | Window | Hardware | Versions |
|---|---|---|---|---|
| Caption pickup | 1,500 | 512 notes | Laptop RTX 5060 | 1, 2 |
| Long run: captions, sections, length | 31,098 | 2,048 notes | RTX 5090, ~14 h | 1, 2 |
| Caption phase, version 2: CLaMP 3 layers trained | 3,600 | 512 notes | RTX 5090, ~2 h | 2 |
| Caption phase, version 3: CLaMP 3 layers and attribute tables | 11,600 | 512 notes | RTX 5090, ~5 h | 3 |
| Healing pass, version 3 | 300 | 8,192 notes | RTX 5090, ~30 min | 3 |

**Healing pass.** The caption phase trains on 512-note windows, and long pieces pay for it: the held-out loss over 2,048 notes was
1.985 nats per note after it. 300 steps with the same captions in 8,192-note windows (learning rate 3·10⁻⁵ after a 20-step
warmup) bring it to 1.935. The price is a little caption following: on 495 MidiCaps captions with version 1's preset the exact key
goes from 0.879 to 0.834 and the caption match from 0.858 to 0.821.

Version 3 starts again from musicar-L, not from version 2. Version 2 continued version 1's long run: before its caption phase, new
adapters were fitted to CLaMP 3 (2,000 steps) to give the vectors the version 1 adapters gave on LaBSE. Objective: the sum of
the five heads' cross-entropies. 8-bit AdamW at 10⁻⁴ (adapters 10×, encoder layers 0.3×), warmup-stable-decay schedule, bf16 with
fp8 matrix multiplies.

## Limitations

- Control is broad, not precise (see What it follows).
- The preset uses a 2,048-note window. Past it the opening, with the caption's strongest effect, leaves the context.
- Very vague captions ("a deep, low-pitched piece") give pieces that repeat a lot: up to 40% of the notes lie in exact repeats.
  On average the share is close to real songs'.
- Pieces are sparser than real ones (14.5 against 17.8 notes per second on MidiCaps captions) and use few instruments on short
  captions (about 2.5).
- About 1 piece in 650 was written so quietly that it cannot be heard (version 2: 7 in 648).
- The tempo lock assumes a straight 16th-note grid, so swing and triplet feels are pulled toward straight 16ths in the opening.
- The preset allows no gap over 4 s, so a piece cannot hold a longer written rest.
- The caption's key is met more often than its instruments: about 3 in 10 named instruments do not appear.
- Captions are mostly machine-written, and the labels lean toward Western popular and classical music in General MIDI.
- Output can reproduce training passages, more so when continuing a retrieved real opening (`--retrieve`).

## Version 1 on MidiCaps

Version 1 was at the floor on key because training windows were transposed by up to ±5 semitones while the caption
kept the file's key, so the named key was right in about 1 window in 11. Version 2 moves the key name with the notes,
uses the CLaMP 3 text encoder with trained top layers and ran 3,600 caption steps; the three were not separated (the
key fix alone, on the frozen LaBSE at 1,200 steps, gave 0.091).

**Version 1 on all the drawn rows**, with [CLaMP 3](https://arxiv.org/abs/2502.10362) scores; versions 2 and 3 have
not been run on these. 5 of the 500 later turned out to share notes with the replay store, so 495 are scored. real = the true
files against their own targets (ceiling); shuffled = against another prompt's (floor). MRR = how well a caption
finds its own piece among 100 others; Fréchet = distance of the files to real ones in CLaMP 3's space
([`eval/compare/h2h_clamp3.py`](../eval/compare/h2h_clamp3.py)):

| Score | musicar-L-caption v1 | MIDI-LLM | Text2midi | real | shuffled |
|---|---|---|---|---|---|
| TB: tempo in the asked bin | 0.244 | **0.400** | 0.345 | 0.608 | 0.248 |
| TBT: or a neighbouring bin | 0.620 | **0.640** | **0.640** | 0.739 | 0.600 |
| CK: exact key | 0.042 | **0.317** | 0.309 | 0.586 | 0.051 |
| CKD: or the relative major / minor | 0.075 | **0.420** | 0.378 | 0.636 | 0.099 |
| Instrument recall | 0.425 | **0.664** | 0.426 | 0.809 | 0.167 |
| Family recall | 0.728 | **0.812** | 0.685 | 0.856 | 0.392 |
| Instrument Jaccard | 0.250 | **0.554** | 0.221 | 0.671 | 0.093 |
| Caption match (our thresholds) | 0.526 | **0.609** | 0.557 | 0.711 | 0.388 |
| CLaMP 3 MRR | 0.122 | **0.276** | 0.156 | 0.469 | 0.052 |
| CLaMP 3 Fréchet (lower = closer) | 193 | **112** | 154 | 33 | |
| Runaway (10-s windows) | **0.036** | 0.148 | 0.072 | 0.059 | |

Version 1 is last on tempo, key, caption match and CLaMP 3, and at the floor on tempo bins and key; on instruments it
is level with Text2midi and behind MIDI-LLM. Text2midi's 3 unusable files score 0. On the short English prompts above
CLaMP 3 gives the opposite order (MRR 0.321 vs 0.239 MIDI-LLM, 0.257 Text2midi).

Four other decoding settings were tried with version 1 on 100 more eligible test captions, the next ones after the
500, with the `f1` preset on the same 100 as the paired control (MRR here among 99 other captions):

| musicar-L-caption v1, 100 spare captions | TB | CK | CKD | Instrument recall | Caption match | CLaMP 3 MRR | Runaway |
|---|---|---|---|---|---|---|---|
| f1 preset | 0.24 | 0.06 | 0.10 | 0.46 | 0.548 | 0.118 | 0.050 |
| top-p 0.9 | 0.20 | 0.06 | 0.09 | 0.42 | 0.512 | 0.141 | 0.163 |
| keep-style and lock-instruments off | 0.25 | 0.04 | 0.09 | 0.47 | 0.545 | 0.090 | 0.035 |
| guidance 4.0 (preset 2.5) | 0.18 | 0.05 | 0.09 | 0.49 | 0.543 | 0.123 | 0.057 |
| `--retrieve gigamidi_replay_train` | **0.26** | **0.20** | **0.27** | 0.47 | **0.607** | **0.150** | **0.030** |
| real | 0.55 | 0.63 | 0.66 | 0.87 | 0.742 | 0.454 | 0.037 |
| shuffled | 0.23 | 0.06 | 0.17 | 0.20 | 0.388 | 0.042 | |

The three decoding settings leave tempo and key at the shuffled floor: decoding could not fix them, and for key the
cause was in training (above). `--retrieve` raises the exact key from 0.06 to 0.20 and caption match from 0.548 to
0.607 (each above the preset in 99.9% of the draws) and leaves tempo where it was: the key comes with the real
opening the caption picks, which the model continues.

## All generation presets

| | `caption_v3` | `caption_v2` | `f1` | `caption` | `s50` |
|---|---|---|---|---|---|
| **For** | songs from a caption with musicar-L-caption v3 | songs from a caption with musicar-L-caption v2 | songs from a caption with musicar-L-caption v1 | songs from a caption, borrowed opening | songs from a caption (older pilot) |
| **Checkpoint** | `checkpoints/v3` (the Hub release) | `checkpoints/caption_v2` (the Hub's `v2-clamp3`) | `checkpoints/f1_cap` (the Hub's `v1-labse`) | `checkpoints/multi_control` (not released) | `checkpoints/forget_s50_v2` (not released) |
| **Model** | musicar-L-caption v3 (CLaMP 3 text encoder, attribute tables) | musicar-L-caption v2 (CLaMP 3 text encoder) | musicar-L-caption v1 (LaBSE text encoder), 477M | 450M multi-instrument with instrument-set conditioning, 464M | 107M caption pilot (section arm s50), 119M |
| **Starts from** | the start token | the start token (the app: optionally a real opening) | the start token | a real 128-note GigaMIDI opening picked by the caption | the start token |
| **Caption** | as `caption_v2`; also fills the genre, key, tempo and instrument tables | read by the model, guidance 4 on the first 32 notes, then none | read by the model, guidance 2.5 | picks the opening and ranks the candidates; the model has no text input | read by the model, guidance 3 |
| **Temperature** | 1.1, top-p 0.96 | 1.1, top-p 0.9 | 1.1 | 0.85 (default) | 0.9 |
| **Candidates** | 1 | 1 | 1 | best 1 of 4 by caption match | best 1 of 4 by caption match |
| **Repetition** | DRY 1 on pitch-class chords, 16 repeated chords allowed | DRY 3 on pitch-class chords, 8 repeated chords allowed | DRY 3 on pitch-class chords | DRY 3 on pitch-class chords | DRY 3 on pitch-class chords |
| **Length** | as `f1`, with a stronger push to end near the length (`eos_ramp` 1) | as `f1` | `--length-seconds` (model input), no end before 85% of it, at most 2,048 notes | 1,500 notes | 1,500 notes |
| **Other** | as `caption_v2`, with instrument push 5 and tempo lock 4; no style hold | as `f1`; runaway guard at 40 notes/s; instrument push +10 on the families the caption names (first 128 notes, until 4 notes each); tempo lock 10 on the caption's tempo (16th grid, first 64 notes, beat 2); first note within 1 s, no gap over 4 s (0.3.10) | stops a row at 1.2× the length | instruments sampled | instruments sampled |
| **Chosen by** | V3 decoding search 2026-12-24 on 300 MidiCaps dev captions, on an earlier v3 build: distance to real songs 0.309 -> 0.240, ends within 15% of the length 0.42 -> 0.83 | gen_search v2 2026-12-11 + listening: b04, J 1.054 (cfg 4 throughout 1.000, opposite-caption null 0.987, `f1`'s guidance 0.958); DRY allowed 8 (0.3.8): verbatim copies 0.24 -> 0.01; guard + push + tempo lock (0.3.9, 300 MidiCaps dev captions): tempo bin 0.30 -> 0.45, instrument recall 0.55 -> 0.65, runaway 0.12 -> 0.02; gap caps (0.3.10, 100 dev captions): opening silence > 3 s 53% -> 0%, gaps > 4 s inside 14% -> 0% | gen_search 2026-10-28: b19, J 0.786 (b20 0.709, b14 0.560; F1 without the caption phase 0.295, gated out) | listening, 2026-10-24 | cfg 1 / 2 / 3 comparison, 2026-10-24 |

DRY = the repetition penalty of `musicar/generation/repetition.py` (multiplier 3; a passage may repeat 16 chords
verbatim, then the penalty grows 1.15× per further chord). J = F − 0.25 Q, the decoding-settings search score of
`tools/sweeps/gen_search.py`: F = caption following, Q = distance to real songs plus runaway and copy penalties
(results in `results/gen_search/f1/`). Starting `f1` from a retrieved opening (`--retrieve gigamidi_replay_train`) scored J 0.992
vs 0.805 from the start token in the same check on version 1; the app has it as the "Real opening" switch (not
measured on versions 2 and 3).
