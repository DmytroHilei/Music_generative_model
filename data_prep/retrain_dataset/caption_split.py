# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Splits the captioned files of the final list into training and evaluation (Polyhymnia).

    .venv/bin/python data_prep/retrain_dataset/caption_split.py --pins <dir>/pinned_captioned.jsonl \
        --final-list <usb>/v1/final_list_<date> --pitch-full <usb>/v1/dedup/pitch_full.npz --out <dir>

A captioned file can become an evaluation file when
  - it is from the --from sets: no model has been trained on their captions
  - it is a training file of the list now, and no other file of the whole collection is a near-copy of it (similarity
    >= --alone, by notes and by pitch alone), so nothing else has to leave the training list
  - its Haiku captions passed the rule pass without a template, it lasts 20 s - 5 min, and has a rarer instrument
Drawn like the caption sets 8 / 9: always next a file with the instrument that has the fewest evaluation files so far, but never
more than --max-share of an instrument's captioned files. Every other captioned file stays in training.

Writes into --out:
  heldout_captioned.txt        md5s for final_list.py --heldout-extra (add them to the Galaxy ones: it takes one file)
  pinned_captioned_train.txt   md5s for final_list.py --pin
  rare_test.json, rare_dev.json  prompts in the head-to-head's format; one caption per song, English / Ukrainian and short /
                               medium / long in turn. Shuffled: the first N songs are a fair smaller test
  train.captions.jsonl         md5, en, uk, by, set of the training files (cleaned captions)
  split.md                     counts per instrument
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools' / 'caption_pilot')]
from rare_facts import COMMON, sh  # noqa: E402
from musicar.text.captions import PITCH_CLASS  # noqa: E402

LEVELS = ('short', 'medium', 'long')


def lines(path):
    with open(path, encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def alone(rows, links, t):
    """Mask over `rows`: files without a link >= t in either direction. links = [(est, ref)] over all files."""
    free = np.ones(len(rows), bool)
    for est, ref in links:
        near = (est >= t) & (ref >= 0)
        linked = near.copy()
        linked[ref[near]] = True
        free &= ~linked[rows]
    return free


def draw(songs, captioned, n, max_share, rng):
    """n keys of songs {key: set of rarer instruments}, the instrument with the fewest drawn songs next."""
    by = defaultdict(list)
    for k in sorted(songs):
        for name in songs[k]:
            by[name].append(k)
    for v in by.values():
        rng.shuffle(v)
    room = {name: int(max_share * captioned[name]) for name in by}
    count, taken = Counter(), []
    seen = set()
    while len(taken) < n:
        live = [x for x in by if by[x] and count[x] < room[x]]
        if not live:
            break
        k = by[min(live, key=lambda x: (count[x], x))].pop()
        if k in seen or any(count[x] >= room[x] for x in songs[k]):
            continue
        seen.add(k)
        taken.append(k)
        count.update(songs[k])
    return taken


def prompt(i, tag, md5, row, facts, src):
    lang, level = ('en', 'uk')[i % 2], LEVELS[i // 2 % 3]
    key = None
    if facts.get('key'):
        tonic, mode = facts['key'].split()
        key = PITCH_CLASS[tonic] + 12 * (mode == 'minor')
    return dict(id=f'{tag}{i:04d}', name=f'{tag}{i:04d}', md5=md5, lang=lang, level=level, caption=row[lang][level],
                key=key, tempo=facts.get('tempo_bpm'), seconds=facts['seconds'], programs=[],
                instruments=[x['name'] for x in facts['instruments'] if sh(x) >= 5], genre=facts.get('genre') or [],
                set=src[0], set_id=src[1], captions=dict(en=row['en'], uk=row['uk']))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pins', type=Path, required=True, help='caption_pins.py pinned_captioned.jsonl of every caption set')
    p.add_argument('--final-list', type=Path, required=True)
    p.add_argument('--pitch-full', type=Path, required=True)
    p.add_argument('--sets-root', type=Path, default=ROOT / 'results')
    p.add_argument('--from', dest='source', nargs='+', default=['caption_census8', 'caption_census9'])
    p.add_argument('--test', type=int, default=2000)
    p.add_argument('--dev', type=int, default=300)
    p.add_argument('--alone', type=float, default=0.5)
    p.add_argument('--max-share', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=1224)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    where, order = {}, {}                                   # md5 -> (set, id); the first set that has the file keeps it
    for r in lines(a.pins):
        where.setdefault(r['md5'], (r['set'], r['id']))
    z, pz = np.load(a.final_list / 'files.npz'), np.load(a.pitch_full)
    md5s = np.array(sorted(where), 'S32')
    table = z['md5']
    rows = np.flatnonzero(np.isin(table, md5s))
    row_md5 = [m.decode() for m in table[rows]]
    ok = z['in_lists'][rows] & (z['split'][rows] == 0) & alone(rows, [(z['best_est'], z['best_ref']), (pz['best_est'], pz['best_ref'])], a.alone)
    fair = {m for m, x in zip(row_md5, ok) if x}
    del table, z, pz

    sets = sorted({s for s, _ in where.values()})
    ids = defaultdict(dict)
    for m, (s, i) in where.items():
        ids[s][i] = m
    captioned, songs, n = Counter(), {}, Counter()
    facts_of, cap_of = {}, {}
    for s in sets:
        d = a.sets_root / s
        want = s in a.source
        facts = {r['id']: r['facts'] for r in lines(d / 'facts.jsonl') if r['id'] in ids[s]}
        for f in facts.values():
            captioned.update({x['name'] for x in f['instruments'] if sh(x) >= 5} - COMMON)
        if not want:
            continue
        for r in lines(d / 'haiku.clean.jsonl'):
            m = ids[s].get(r['id'])
            if m is None:
                continue
            f = facts[r['id']]
            rare = {x['name'] for x in f['instruments'] if sh(x) >= 5} - COMMON
            n['captioned, in the sets to draw from'] += 1
            if m not in fair:
                n['- has a near-copy or is not in the training list'] += 1
            elif 'template' in r['clean'].values():
                n['- a caption was replaced by a template'] += 1
            elif not 20 <= f['seconds'] <= 300:
                n['- shorter than 20 s or longer than 5 min'] += 1
            elif not rare:
                n['- no rarer instrument'] += 1
            else:
                songs[m], facts_of[m], cap_of[m] = rare, f, r
    n['can be drawn'] = len(songs)
    rng = random.Random(a.seed)
    taken = draw(songs, captioned, a.test + a.dev, a.max_share, rng)
    rng.shuffle(taken)
    dev, test = taken[:a.dev], taken[a.dev:]
    for name, tag, part in (('rare_test', 'r', test), ('rare_dev', 'd', dev)):
        rows_out = [prompt(i, tag, m, cap_of[m], facts_of[m], where[m]) for i, m in enumerate(part)]
        (a.out / f'{name}.json').write_text(json.dumps(dict(seed=a.seed, rows=len(part), prompts=rows_out), indent=1, ensure_ascii=False))
    held = set(taken)
    (a.out / 'heldout_captioned.txt').write_text(''.join(f'{m}\n' for m in sorted(held)))
    (a.out / 'pinned_captioned_train.txt').write_text(''.join(f'{m}\n' for m in sorted(set(where) - held)))

    done = Counter()
    with (a.out / 'train.captions.jsonl.part').open('w', encoding='utf-8') as out:
        for s in sets:
            seen = set()
            for by in ('haiku', 'qwen'):                    # a file with both keeps the Haiku captions
                path = a.sets_root / s / f'{by}.clean.jsonl'
                for r in lines(path) if path.exists() else ():
                    m = ids[s].get(r['id'])
                    if m is None or m in held or m in seen:
                        continue
                    seen.add(m)
                    out.write(json.dumps(dict(md5=m, en=r['en'], uk=r['uk'], by=by, set=s), ensure_ascii=False) + '\n')
                    done[s, by] += 1
    (a.out / 'train.captions.jsonl.part').replace(a.out / 'train.captions.jsonl')

    c = {k: Counter(x for m in part for x in songs[m]) for k, part in (('test', test), ('dev', dev))}
    md = ['# Captioned files: training and evaluation', '', f'{len(where):,} captioned files in the list. Evaluation: {len(test):,} test + {len(dev)} dev. '
          f'Training: {len(where) - len(held):,}, {sum(done.values()):,} of them with cleaned captions.', '',
          *(f'- {k}: {v:,}' for k, v in n.items()), '', '| instrument | captioned | test | dev | left for training |', '|---|---|---|---|---|']
    for x in sorted(captioned, key=lambda x: captioned[x]):
        md.append(f"| {x} | {captioned[x]:,} | {c['test'][x]} | {c['dev'][x]} | {captioned[x] - c['test'][x] - c['dev'][x]:,} |")
    md += ['', '| training captions | captioner | files |', '|---|---|---|', *(f'| {s} | {by} | {v:,} |' for (s, by), v in sorted(done.items()))]
    (a.out / 'split.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md[:14]))


if __name__ == '__main__':
    main()
