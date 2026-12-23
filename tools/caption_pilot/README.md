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
#     4 slots; stop your chat server first, only one fits in 8 GB) ...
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

Captioned files are pinned in the final lists: `data_prep/retrain_dataset/caption_pins.py --sets results/caption_*` writes
`pinned_captioned.txt` next to them and `final_list.py` then keeps those files under any rule (rerun it after each
caption run).

Several folders in one go: `run_all.sh` runs Haiku over every `results/caption_census*` folder in name order
(or the folders given), skips finished ones, leaves a folder another run is on to that run, and comes back to a
folder that is still growing. `STOP_AT` is off unless set.

```bash
tools/caption_pilot/run_all.sh                                   # everything that is prepared
tools/caption_pilot/detached.sh caption-haiku tools/caption_pilot/run_all.sh     # the same with the lid closed
```

## Haiku and Qwen on the same folders

`run_qwen_all.sh` is the Qwen twin of `run_all.sh`: it starts the Qwen server itself (and stops it at the end),
goes through the folders in name order and writes `qwen.jsonl` / `qwen.log` next to Haiku's files. The two runs can
work at the same time or in turns. There is no lock: a batch that is being written is invisible to the other run, so
where the two meet in a folder the batches in flight at that moment (at most 4 of Qwen's, 10 of Haiku's) can be
captioned by both; everything else is captioned once:

- each run counts the other's rows as done, at the start and again before every batch (`caption.py --also-done`);
- Qwen takes a folder from the front; Haiku takes a folder Qwen is on from the back (`--reverse`), so they meet;
- Qwen leaves a folder to a Haiku run that is going through it from the front.

```bash
tools/caption_pilot/detached.sh caption-qwen tools/caption_pilot/run_qwen_all.sh   # Qwen, every prepared folder
tools/caption_pilot/detached.sh caption-all tools/caption_pilot/run_all.sh         # Haiku, whenever you want it too
tail -f results/caption_census3/qwen.log         # progress; folder order in results/caption_qwen_all.log
systemctl --user stop caption-qwen               # stop (also stops the server); the same start command resumes
```

A file's captions are in `haiku.jsonl` or in `qwen.jsonl` (`captioner` field); read both when joining a set.
Qwen runs with `--uk-cyrillic`: the output grammar lets only Ukrainian letters, digits and punctuation into the
Ukrainian captions, plus the Latin pieces of the batch's facts: chord symbols, the note names of the register and
artist names that have no Cyrillic form. Without it 27 of the first 69 solo-piano files had Latin pieces in a
Ukrainian caption ("soli фортепіано", "passage"); Haiku: 4 of 401, all artist names.
The first version of the grammar (until 2026-12-19 14:08) only shut out Latin and Russian-only letters and did not
allow artist names whose Ukrainian form is Latin. In set 4 that gave Chinese or Devanagari characters in 61 of
2,681 files ("у стилі 皇后" for Queen) and mangled band names or note names built from chord symbols in 32 more
("Gайтвейш", "між Ab4 та Ab5" for A4-A5). Those rows and every row of a file with a Latin artist name were taken
out and captioned again (228 in set 4, 34 in set 3).

Haiku with a part of the Max usage kept free for other work: set `FIVE_MAX` (and / or `WEEK_DAY_RESERVE`) in front of
the start. `run_all.sh` then runs `usage_hold.sh` next to the queue: it reads the usage once a minute (`usage.py`:
the `rate_limit_event` the CLI prints for one tiny Haiku request) and holds the queue with
`results/caption_all.pause` while a level is reached. During a hold no new requests are sent, the ones in flight
finish, and the queue goes on by itself when the hold ends.

- `FIVE_MAX=60`: hold at 60% of the 5-hour window until the window resets, so 40 points of every window stay free.
  Haiku alone at 10 requests at once uses ~13 points per hour (at most ~65 in a window): at 60 it loses ~8% of its
  time, and any other use of the account moves the hold earlier.
- `WEEK_DAY_RESERVE=10`: hold while the weekly usage is at or above 100 - 10 x days left until the weekly reset
  (`WEEK_MAX`, default 90, caps the line). The line rises 10 points a day; Haiku gets what the other work leaves
  under it. Haiku costs ~0.35 weekly points per 1,000 files (~16 points for a set of 45,000).
- No usage reading 5 times in a row: held until the next good reading.
- By hand: `touch results/caption_all.pause` holds (only while no `usage_hold.sh` runs, which would remove it),
  `touch results/caption_all.stop` ends the queue cleanly.

```bash
ON_AC=1 FIVE_MAX=60 WEEK_DAY_RESERVE=10 tools/caption_pilot/detached.sh caption-all \
    tools/caption_pilot/run_all.sh results/caption_census5
grep -E 'HOLD|GO' results/caption_usage.log      # the holds so far
```

Haiku up to a level of the 5-hour usage, then no more (the earlier way): start `usage_stop.sh` after the run. One
point below the level it creates `results/caption_all.stop`. `run_all.sh` then sends no new requests, lets the ones
in flight finish and ends; it does not start again when the window resets. Log: `results/caption_usage.log`.

```bash
ON_AC=1 tools/caption_pilot/detached.sh caption-all tools/caption_pilot/run_all.sh
systemd-run --user --unit=caption-all-usage --collect --working-directory="$PWD" -E "PATH=$PATH" \
    tools/caption_pilot/usage_stop.sh 90
```

Charger only: `ON_AC=1` in front of a `detached.sh` start. The run is refused on battery and stopped about 30 s
after the charger is unplugged (a desktop notification says so). It does not restart by itself; the same command
resumes it. A folder argument limits the run to that folder:

```bash
ON_AC=1 tools/caption_pilot/detached.sh caption-qwen tools/caption_pilot/run_qwen_all.sh results/caption_census4
```

A stop loses only the batches in flight (Qwen: up to 40 files, ~3 min of work); a last output line cut short by
the kill is removed at the next start.

Lid closed or terminal closed: start either command through `detached.sh` (a user service that blocks the lid
switch and sleep until the run ends, then lets the laptop suspend), with the charger plugged in:

```bash
DIR=results/caption_census3 tools/caption_pilot/detached.sh caption-haiku tools/caption_pilot/run_night.sh
tail -f results/caption_census3/haiku.log        # progress
systemctl --user stop caption-haiku              # stop; the same start command resumes
```

## Qwen server

`serve_qwen.sh` = your `~/models/qwen4/start_server.sh` split (`-ngl 99 --n-cpu-moe 34`, q8_0 KV) with
`--reasoning-budget 0`, no `--tools`, 64K context in 4 slots of 16K (a 10-file request is ~10-13k tokens; the pilot
ran with 2 slots of 32K) and `--cache-ram 0` (the RAM prompt cache filled its 8 GB in the pilot and is never hit:
the shared system prompt is reused from the slot itself). Log: `results/caption_qwen_server.log`. The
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

Speed test 2026-12-19 (same server, 4 slots, power profile "performance", 40 / 80 pilot files):

| requests at once | s per file | files per hour | output tokens/s (all slots) |
|---|---|---|---|
| 2 | 7.26 | 496 | 54 |
| 4 | 5.95 | 605 | 66 |

Decoding is 94% of the time (pilot server log: 13,484 s of decoding, 907 s of prompt reading), so the speed is
output tokens per second over ~380 output tokens per file: Ukrainian 214, English 120, JSON 44. English-only
captions would take ~2.5 s per file. VRAM 6.3 of 8.2 GB at this split.

## Choices made in the facts (change in prepare.py)

- Tempo is left out: the onset-based tempo estimate is within 8% of MidiCaps' tempo on only ~60% of files, at any
  confidence cutoff.
- Key only above the caption builder's confidence median (so ~half the files have no key).
- Sections: 256-note chunks described with the section-caption attributes (instruments, drums, rhythm, dynamics,
  register, texture), equal neighbours merged, at most 6 sections. They are not verse / chorus boundaries.
- Genre / mood: every label of the file (MidiCaps tagger, GigaMIDI styles, XMIDI, Aria); the prompt tells the
  captioner to drop noisy ones.
- MidiCaps test rows excluded; train splits only.

## Rule pass (no LLM)

```bash
tools/caption_pilot/lt_server.sh start                 # LanguageTool 6.6 on localhost:8099 (Java; ~/.local/share/languagetool)
.venv/bin/python tools/caption_pilot/clean.py --sets results/caption_census*      # -> <captioner>.clean.jsonl + .clean.md
tools/caption_pilot/lt_server.sh stop
.venv/bin/python data_prep/labels/census_captions.py --sets results/caption_census* --out data/captions --clean
```

`clean.py` fixes misspellings and calques, checks Ukrainian grammar with LanguageTool and every caption against its facts,
drops a wrong sentence of a long caption, and writes a template from the facts where that is not enough. The originals are
not changed. Qwen's Ukrainian is always written from the facts (`--template-uk`, default qwen). `.clean.md` has the counts,
reasons and samples; rerun the pass when a set grows. Rules: `clean_rules.py`, templates: `fact_templates.py`, tests:
`tests/text/test_caption_clean.py`.

## Second prompt and the set around rarer instruments (2026-12-23)

`prompt_v2.md` (`PROMPT=tools/caption_pilot/prompt_v2.md` in front of `run_all.sh` / `detached.sh`): exact instrument names
instead of family words, "leads" only for the largest share, no "pitched instruments", fixed Ukrainian wordings; `ensemble`
in the facts names the characteristic instruments first and the captions follow it. On 30 fresh files, rarer instruments
named in English: short 0.37 -> 0.57, medium 0.89 -> 0.93; on 30 crowded files medium 0.51 -> 0.68; 15-40% more tokens.

`prepare_rare.py` builds `results/caption_census8`: 40,000 files of sets 6-7, the instruments with the fewest captions first.
Leave the files in its `files.jsonl` (`from`) out when sets 6-7 are captioned later.

`prepare_rare_giga.py` builds `results/caption_census9` the same way from the rest of GigaMIDI (438,608 files that pass the rules, are in
the final training list and in no caption set); it reads the tokens from the Hub store by range. No genre label on most of them.

`MEM=6G` in front of `detached.sh` caps the run's system RAM.
