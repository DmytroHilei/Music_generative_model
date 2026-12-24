# V3 without Haiku captions

V3's caption phase (`pfin` 7,200 it, then `pfinh` 300 it at 8,192 notes) again with the same base, options and tables, but no text written by Claude
Haiku: not in the captions and not in the caption -> table head. MidiCaps texts, Qwen captions and templates stay.
About 5 h and $2.50 on an RTX 5090 at $0.49/h (V3: setup ~50 min, `pfin` 3 h 17, `pfinh` ~50 min).

| | V3 | here |
|---|---|---|
| free-text captions, GigaMIDI files | 133,682 (Haiku 119,036, Qwen 14,646) | 14,646 (Qwen) |
| free-text captions, Aria files | 14,000 (Haiku 12,412, Qwen 1,588) | 1,639 (Qwen) |

The files without a free caption fall back to MidiCaps texts and templates, as in V3.

| Step | Where | Command |
|---|---|---|
| 1 | laptop | clone + secrets as in `cloud/README.md` "R0", steps 1-3 (the code must be pushed first) |
| 2 | laptop | `cloud/campaigns/v3_nohaiku/ship.sh -p PORT root@HOST` (evaluation files, `data/captions_nohaiku`; stops if a Haiku row is in them) |
| 3 | GPU machine | `setup_instance.sh` as in R0, step 5 |
| 4 | GPU machine | `bash cloud/campaigns/v3_nohaiku/run.sh start` (`status`) |

Rule, fixed before the run: `pfinh` here against V3's `pfinh`, the same 495 MidiCaps captions, raw `f1` preset, paired. Haiku is not needed if no score
falls by more than key 0.05, named 0.03, exact 0.03, match 0.03 (the limits of the V3 search). One seed each; seeds differ by ~0.03 key.

Rebuild of `data/captions_nohaiku` (git-ignored):

    .venv/bin/python data_prep/labels/census_captions.py --sets results/caption_census{,2,3,4,5} --out data/captions_nohaiku/train --clean \
        --captioners qwen --exclude /data/polyhymnia_captions/rare_test.json /data/polyhymnia_captions/rare_dev.json
    .venv/bin/python tools/caption_head/build_data.py --out DIR --captioners qwen --files short=20000,medium=20000,long=12000,template=20000,midicaps=20000
    # then tools/caption_head/embed.py and train.py on DIR; DIR/head.pt -> data/captions_nohaiku/head.pt
