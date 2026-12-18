# Caption pilot: Haiku vs a local Qwen

Six captions per file (EN + UK x short / medium / long) from computed facts, by two captioners with the same prompt
(`prompt.md`), the same schema (`schema.json`) and the same batches of 10 files. Outputs in `results/caption_pilot/`
(git-ignored).

## Steps (from the repo root)

```bash
# 1. facts for 5,000 files (the first 1,000 = the pilot); ~15 min, reads ~50 MB from the Hub store repo
tools/caption_pilot/prepare.sh

# 2a. Haiku via Claude Code on the Max subscription (ANTHROPIC_API_KEY is removed for these calls)
tools/caption_pilot/run_haiku.sh 1000                  # 3 batches at a time; ~50 min for 1,000 files
tools/caption_pilot/run_haiku.sh 1000 --parallel 1     # one at a time; ~2.4 h

# 2b. Qwen4-35B-A3B from ~/models/qwen4: start the captioning server in one terminal (thinking off, no tools,
#     2 slots; stop your chat server first, only one fits in 8 GB) ...
tools/caption_pilot/serve_qwen.sh
#     ... and run in another; 2 requests at a time, ~1.9 h for 1,000 files
tools/caption_pilot/run_qwen.sh 1000

# 3. automatic checks + blind review page
tools/caption_pilot/check.sh                           # summary.md, review.html (40 files)
xdg-open results/caption_pilot/review.html             # pick A / B per file, then "Download picks"
tools/caption_pilot/check.sh --picks ~/Downloads/caption_picks.json
```

All run scripts resume: rerun the same command after Ctrl-C, a crash or a usage limit (Haiku stops by itself when the
CLI reports a limit). Logs: `results/caption_pilot/{haiku,qwen}.log`; failed batches in `*.errors.jsonl`, retried one
file at a time at the end of each run. `caption.py --dry-run` prints the first request.

## Census sets (after the pilot)

```bash
OUT=results/caption_census3 N=45000 tools/caption_pilot/prepare_night.sh   # facts; needs the USB drive (census_work)
DIR=results/caption_census3 tools/caption_pilot/run_night.sh               # Haiku; pauses at the 5-hour cap
```

`prepare_night.sh` excludes the files of every other `results/caption_census*` set and refuses a folder that already
has captions. Ids restart at 00000 in each set: join sets on `store` + `file` of `files.jsonl`. The facts step is a
download, not a CPU job: `facts()` takes ~2 ms per file, the rest is two Hub range reads per file, and the Hub allows
5,000 of them per 5 minutes (~8 files/s, ~30,000 files per hour).

Piano sets, from the USB drive only (no Hub reads): `prepare_piano.py`.

```bash
P=tools/caption_pilot/prepare_piano.py; D=results/caption_census3
.venv/bin/python $P aria --out $D --n 14000 --exclude results/caption_pilot/files.jsonl   # labelled Aria files
.venv/bin/python $P galaxy-store                    # Galaxy sample as whole files + features (once, ~20 min)
.venv/bin/python $P galaxy --out $D --n 8000        # appended; genre = the piano probe's guess at >= 0.8
```

Aria files are balanced by the square root of the genre's size, at most 40 per composer. Galaxy files carry the
probe genre only where it is confident (source and probability in `files.jsonl`), and only files with no earlier
near-copy at 0.5 in either dedup pass are picked. A folder whose `prepare.log` has no `exit` line is still growing:
the Haiku run waits for new rows.

Captioned files are pinned in the final lists: `data_prep/census/caption_pins.py --sets results/caption_*` writes
`pinned_captioned.txt` next to them and `final_list.py` then keeps those files under any rule (rerun it after each
caption run).

Several folders in one go: `run_all.sh` runs Haiku over every `results/caption_census*` folder in name order
(or the folders given), skips finished ones, leaves a folder another run is on to that run, and comes back to a
folder that is still growing. `STOP_AT` is off unless set.

```bash
tools/caption_pilot/run_all.sh                                   # everything that is prepared
tools/caption_pilot/detached.sh caption-haiku tools/caption_pilot/run_all.sh     # the same with the lid closed
```

Lid closed or terminal closed: start either command through `detached.sh` (a user service that blocks the lid
switch and sleep until the run ends, then lets the laptop suspend), with the charger plugged in:

```bash
DIR=results/caption_census3 tools/caption_pilot/detached.sh caption-haiku tools/caption_pilot/run_night.sh
tail -f results/caption_census3/haiku.log        # progress
systemctl --user stop caption-haiku              # stop; the same start command resumes
```

## Qwen server

`serve_qwen.sh` = your `~/models/qwen4/start_server.sh` split (`-ngl 99 --n-cpu-moe 34`, q8_0 KV) with
`--reasoning-budget 0`, no `--tools`, 64K context in 2 slots of 32K (a 10-file request is ~10-13k tokens). The
script also sends `chat_template_kwargs.enable_thinking = false` and a JSON schema. Other servers: set `QWEN_URL`,
`QWEN_MODEL`, `QWEN_BACKEND=ollama` (see run_qwen.sh). `thinking_chars` in `qwen.jsonl` should stay 0.

## What was measured in the tests (2026-12-16)

- Haiku through Claude Code always thinks: ~1.6k thinking tokens per file in a 10-file batch, and neither
  `--effort low`, `MAX_THINKING_TOKENS=0`, `alwaysThinkingEnabled: false` nor a "don't overthink" prompt line
  removed it. Qwen runs with thinking off, so the comparison is "Haiku with thinking vs Qwen without".
- Haiku: 8.5 s per file one batch at a time; ~530 visible output tokens per file; API-price equivalent ~$0.012
  per 10 files (not billed on Max; it counts against the 5-hour and weekly limits).
- Qwen4-35B-A3B UD-IQ4_XS (serve_qwen.sh, 30 test files): thinking off, ~410 output tokens per file, prompt
  455 tok/s, decode 47.5 tok/s; 9.9 s per file with one request, 6.7 s per file with two (QWEN_PARALLEL=2), so
  ~1.9 h per 1,000 files. Its Ukrainian had Latin pieces in ~20% of short / long captions ("solo", "poco",
  "passage", "дуet", "трio") and a Russian "с"; English looked clean. Test output: results/caption_pilot/qwen_test.jsonl.

## Choices made in the facts (change in prepare.py)

- Tempo is left out: the onset-based tempo estimate is within 8% of MidiCaps' tempo on only ~60% of files, at any
  confidence cutoff.
- Key only above the caption builder's confidence median (so ~half the files have no key).
- Sections: 256-note chunks described with the section-caption attributes (instruments, drums, rhythm, dynamics,
  register, texture), equal neighbours merged, at most 6 sections. They are not verse / chorus boundaries.
- Genre / mood: every label of the file (MidiCaps tagger, GigaMIDI styles, XMIDI, Aria); the prompt tells the
  captioner to drop noisy ones.
- MidiCaps test rows excluded; train splits only.
