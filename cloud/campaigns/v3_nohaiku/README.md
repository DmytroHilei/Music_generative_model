# V3 without Haiku captions

V3's caption phase (`pfin` 7,200 it, then `pfinh` 300 it at 8,192 notes) again with the same base, options and tables, but no text written by Claude
Haiku: not in the captions and not in the caption -> table head. MidiCaps texts, Qwen captions and templates stay; Gemma 4 E4B captions
(English, Ukrainian by the tuned translator, tools/caption_pilot/run_english.sh + run_ukrainian.sh) take Haiku's place, on all nine sets.
About 5 h and $2.50 on an RTX 5090 at $0.49/h (V3: setup ~50 min, `pfin` 3 h 17, `pfinh` ~50 min).

**Two endings (2026-12-25).** `pfin` keeps its full state at 5,040 it (`--save_state_iters`, where its 7,200-it schedule starts the
30% cooldown). After `pfinh`, `pfinl` resumes that copy with `LONG_ITERS` = 11,600: constant LR to 8,120, then its own cooldown, the
same LR at every step as an unbroken 11,600-it run (`tests/training/test_branch_state.py`); the data order after the branch differs
(a resume reseeds). `pfinhl` heals it as `pfinh` heals `pfin`. Ending A (`pfin`, `pfinh`) runs first, so a budget cut only shortens
ending B (`LONG_ITERS`). About +3 h 50 for `pfinl` + `pfinhl` at V3's 1.64 s/it.

Rule for ending B, fixed before the run: `pfinhl` replaces `pfinh` only if named or match rise by more than the seed gap (0.03), paired on the
same captions, with no score falling beyond the limits above, and the held-out loss at 4,096-8,192 notes is not worse than `pfinh`'s.

**Result (2026-12-27): the release is `pfinhl` (ending B), against this rule.** 495 captions, raw `f1`, paired, `pfinhl` - `pfinh`: named +0.023
(+0.007 to +0.039), match +0.019 (+0.001 to +0.038), both under the 0.03 bar; key +0.032 (-0.012 to +0.077); loss at 4,096-8,192 notes +0.013
(+0.010 to +0.015). The rule keeps `pfinh`. Chosen after it by the user: under the shipped preset `pfinhl` leads on key, tempo, instruments, match
and length (tempo bin 0.621 against 0.556, ahead in 97% of the draws; the other gaps are within chance), pieces stop at 2,048 notes, and in a blind test (25 captions, best of 4, one listener,
`eval/compare/blind_listen.py`) `pfinh` / `pfinhl` / V2 were liked best 9 / 8 / 8 times and fitted the caption best 7 / 11 / 7 times. Both endings pass
the Haiku rule below.

| | V3 | here |
|---|---|---|
| free-text captions, GigaMIDI files | 133,682 (Haiku 119,036, Qwen 14,646) | 251,555 (Gemma 236,909, Qwen 14,646) |
| free-text captions, Aria files | 14,000 (Haiku 12,412, Qwen 1,588) | 14,000 (Gemma 12,361, Qwen 1,639) |

The files without a free caption fall back to MidiCaps texts and templates, as in V3. Left out here and not in V3: the 2,300 held-out songs
of `data_prep/retrain_dataset/caption_split.py` (`rare_test.json`, `rare_dev.json`), also where sets 6 / 7 hold them under other ids.

| Step | Where | Command |
|---|---|---|
| 1 | laptop | clone + secrets as in `cloud/README.md` "R0", steps 1-3 (the code must be pushed first) |
| 2 | laptop | `cloud/campaigns/v3_nohaiku/ship.sh -p PORT root@HOST` (evaluation files, `data/captions_nohaiku`; stops if a Haiku row is in them) |
| 3 | GPU machine | `setup_instance.sh` as in R0, step 5 |
| 4 | GPU machine | `bash cloud/campaigns/v3_nohaiku/run.sh start` (`status`; `ARMS="pfin pfinh"` for ending A alone) |

Rule, fixed before the run: `pfinh` here against V3's `pfinh`, the same 495 MidiCaps captions, raw `f1` preset, paired. Haiku is not needed if no score
falls by more than key 0.05, named 0.03, exact 0.03, match 0.03 (the limits of the V3 search). One seed each; seeds differ by ~0.03 key.

Rebuild of `data/captions_nohaiku` (git-ignored):

    for s in 1 2 3 4 5 6 7 8 9; do d=results/caption_census$([ $s = 1 ] || echo $s)
        ln -sfn /data/gemma_captions/set$s/gemma_uk.jsonl $d/; ln -sfn /data/gemma_captions/set$s/gemma_uk.clean.jsonl $d/; done
    X="/data/polyhymnia_captions/rare_test.json /data/polyhymnia_captions/rare_dev.json"
    .venv/bin/python data_prep/labels/census_captions.py --sets results/caption_census{,2,3,4,5,6,7,8,9} --out data/captions_nohaiku/train --clean \
        --captioners qwen gemma_uk --exclude $X
    .venv/bin/python tools/caption_head/build_data.py --out DIR --captioners qwen gemma_uk --clean --exclude $X \
        --files short=20000,medium=20000,long=12000,template=20000,midicaps=20000
    # then tools/caption_head/embed.py and train.py on DIR (as in /data/caption_head_nohaiku2/full.sh); DIR/head.pt -> data/captions_nohaiku/head.pt
