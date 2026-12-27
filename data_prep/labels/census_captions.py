# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Merge the free-text captions of the caption sets (tools/caption_pilot: results/caption_census*, Haiku / Qwen / Gemma) into
<out>/<store>.free.jsonl, the files musicar.text.captions.StoreCaptions reads with free_share > 0 (train.py
--caption_free). One row per file: {"file": index in the store, "en": {short, medium, long}, "uk": {...}, "by":
captioner, "set": set folder}.

Join: each set's files.jsonl maps its ids to store + file (ids restart at 00000 in every set). A file with captions of
several captioners keeps the first in CAPTIONERS order (or --captioners order), a file in two sets the first set's (name order). Dropped: rows with an empty
or missing short / medium / long in either language, and files whose md5 is in the MidiCaps evaluation pool
(results/head2head/midicaps/eligible.json: the 500 head-to-head prompts are drawn from it), so no training caption
describes an evaluation file.

    python data_prep/labels/census_captions.py --sets results/caption_census* --out data/captions [--clean]

--clean reads <captioner>.clean.jsonl, the output of the rule pass (tools/caption_pilot/clean.py); it stops when a set
lacks the file and prints how many captions the file does not have.
--exclude rare_test.json rare_dev.json leaves the held-out songs of data_prep/retrain_dataset/caption_split.py out, by store
file: a song held out in one set stays out when another set has it under another id (sets 6 / 7 share 40k files with set 8).
--captioners qwen gemma_uk merges only those captioners' rows (no Haiku text: cloud/campaigns/v3_nohaiku).
gemma_uk = Gemma 4 E4B English + its Ukrainian translation (tools/caption_pilot/run_english.sh, run_ukrainian.sh); its files
are written to /data/gemma_captions/set<N> and linked into the sets:
    for s in 1 2 3 4 5 6 7 8 9; do d=results/caption_census$([ $s = 1 ] || echo $s)
        ln -sfn /data/gemma_captions/set$s/gemma_uk.jsonl $d/; ln -sfn /data/gemma_captions/set$s/gemma_uk.clean.jsonl $d/; done
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

LANGS = ('en', 'uk')
LENGTHS = ('short', 'medium', 'long')
CAPTIONERS = ('haiku', 'qwen', 'gemma_uk')  # preference order


def complete(row):
    return all(isinstance(row.get(lang), dict) and all(isinstance(row[lang].get(n), str) and row[lang][n].strip()
                                                       for n in LENGTHS) for lang in LANGS)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sets', nargs='+', required=True, help='caption set folders (files.jsonl + haiku / qwen / gemma_uk.jsonl)')
    p.add_argument('--out', default='data/captions')
    p.add_argument('--eligible', default='results/head2head/midicaps/eligible.json',
                   help='MidiCaps evaluation pool (md5 list); "" = no exclusion')
    p.add_argument('--clean', action='store_true', help='read the rule pass (<captioner>.clean.jsonl)')
    p.add_argument('--exclude', nargs='*', default=[], help='prompt files of caption_split.py: their songs are left out')
    p.add_argument('--captioners', nargs='+', default=list(CAPTIONERS), choices=CAPTIONERS,
                   help='whose captions to merge, in preference order')
    a = p.parse_args()
    held = {(q['set'], q['set_id']) for f in a.exclude for q in json.loads(Path(f).read_text())['prompts']}
    eval_md5 = set(json.loads(Path(a.eligible).read_text())['md5']) if a.eligible else set()
    files_of = {}  # set name -> id -> files.jsonl row
    for d in sorted(Path(s) for s in a.sets):
        files_of[d.name] = {r['id']: r for r in map(json.loads, (d / 'files.jsonl').read_text().splitlines())}
    held_files = {(files_of[s][i]['store'], files_of[s][i]['file']) for s, i in held if i in files_of.get(s, {})}
    rows = defaultdict(dict)  # store -> file -> row
    n = Counter()
    for d in sorted(Path(s) for s in a.sets):
        files = files_of[d.name]
        for by in a.captioners:
            path = d / f'{by}.jsonl'
            if not path.exists():
                continue
            if a.clean:
                raw, path = path, d / f'{by}.clean.jsonl'
                if not path.exists():
                    raise SystemExit(f'{path} is missing: run tools/caption_pilot/clean.py --sets {d} --captioners {by}')
                n_raw, n_clean = (sum(1 for _ in q.open()) for q in (raw, path))
                if n_clean < n_raw:                     # captions written after the rule pass, or rows it left out
                    print(f'{path}: {n_raw - n_clean} rows of {raw.name} are not in it')
            for line in path.read_text().splitlines():
                r = json.loads(line)
                f = files.get(r['id'])
                if f is None:
                    n['id not in files.jsonl'] += 1
                    continue
                if (d.name, r['id']) in held or (f['store'], f['file']) in held_files:
                    n['evaluation song (--exclude)'] += 1
                    continue
                if not complete(r):
                    n['incomplete'] += 1
                    continue
                if f.get('md5') and f['md5'] in eval_md5:
                    n['MidiCaps evaluation file'] += 1
                    continue
                if f['file'] in rows[f['store']]:
                    n['already captioned (kept the first)'] += 1
                    continue
                rows[f['store']][f['file']] = dict(file=f['file'], en={k: r['en'][k].strip() for k in LENGTHS},
                                                   uk={k: r['uk'][k].strip() for k in LENGTHS}, by=by, set=d.name)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for store, by_file in sorted(rows.items()):
        path = out / f'{store}.free.jsonl'
        path.write_text(''.join(json.dumps(by_file[f], ensure_ascii=False) + '\n' for f in sorted(by_file)))
        by = Counter(r['by'] for r in by_file.values())
        print(f'{path}: {len(by_file)} files ({", ".join(f"{k} {v}" for k, v in sorted(by.items()))})')
    for k, v in n.items():
        print(f'dropped, {k}: {v}')


if __name__ == '__main__':
    main()
