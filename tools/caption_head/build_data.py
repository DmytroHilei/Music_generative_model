# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Training texts for the caption -> table head (musicar/text/table_head.py), with their key / genre targets.

Sources:
  caption   Haiku / Qwen / Gemma captions of the caption sets (results/caption_census*/{haiku,qwen,gemma_uk}.jsonl, with
            --clean the rule pass <captioner>.clean.jsonl), EN + UK, short /
            medium / long; targets = what the text itself names (parse_keys / parse_genres), checked against the facts
            the captioner was given (the share that agrees is printed)
  template  the sets' rendered template captions (reference.jsonl template_en / template_uk)
  midicaps  MidiCaps captions of the files that have one (reference.jsonl midicaps), EN
  synth     short user-style prompts built here, with the intended key / genre known by construction: lower case,
            abbreviations (Em, F#m, E flat), genres outside the head's classes (target: no genre), 'a minor key'
            without a tonic (target: no key), EN + UK
  noisy     copies of some of the above with typos (table_head.noisy), same targets
Held out: 5% of the captioned files (by set and id) and 2,000 synthetic prompts, each also as a typo'd copy.
--exclude rare_test.json rare_dev.json (data_prep/retrain_dataset/caption_split.py) leaves those songs out, by store file; a file
in two sets is used once.

    python tools/caption_head/build_data.py --out ../../results/caption_head    (results/ of the main checkout)
Writes <out>/texts.jsonl: {text, source, lang, kind, split, key (-1 = none), genres [...], facts_key}.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from musicar.text.table_head import ARIA_GENRES, KEY_NAMES, key_name_to_index, noisy, parse_genres, parse_keys  # noqa

# --------------------------------------------------------------------------------------------------- synthetic prompts
LETTERS = ('C', 'D', 'E', 'F', 'G', 'A', 'B')
PC = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
UK_NOTE = {'C': 'до', 'D': 'ре', 'E': 'мі', 'F': 'фа', 'G': 'соль', 'A': 'ля', 'B': 'сі'}
GENRES_EN = {'ambient': ['ambient', 'new age'], 'blues': ['blues'], 'classical': ['classical', 'baroque', 'romantic-era'],
             'folk': ['folk'], 'jazz': ['jazz', 'swing'], 'pop': ['pop'], 'ragtime': ['ragtime'],
             'rock': ['rock', 'metal', 'punk rock'], 'soundtrack': ['soundtrack', 'film score']}
GENRES_UK = {'ambient': ['ембієнт'], 'blues': ['блюз'], 'classical': ['класична музика', 'бароко'], 'folk': ['фолк'],
             'jazz': ['джаз'], 'pop': ['поп'], 'ragtime': ['регтайм'], 'rock': ['рок', 'метал'],
             'soundtrack': ['саундтрек']}
OTHER_EN = ['electronic', 'country', 'hip-hop', 'techno', 'reggae', 'lo-fi', 'house', 'trance', 'funk']
OTHER_UK = ['електроніка', 'кантрі', 'хіп-хоп', 'техно', 'реггі', 'фанк']
MOOD_EN = ['calm', 'sad', 'happy', 'dark', 'energetic', 'dreamy', 'epic', 'gentle', 'melancholic', 'uplifting']
MOOD_UK = ['спокійний', 'сумний', 'веселий', 'темний', 'енергійний', 'мрійливий', 'епічний', 'ніжний']
INSTR_EN = ['piano', 'guitar', 'strings', 'violin', 'organ', 'synth', 'flute', 'cello', 'drums and bass']
INSTR_UK = ['фортепіано', 'гітара', 'струнні', 'скрипка', 'орган', 'синтезатор', 'флейта', 'віолончель']
PAT_EN = ['{g} piece in {k}', 'a {m} {g} tune in {k}', '{k} {i} piece', 'something {m} for {i}', '{g} with {i}, {k}',
          'write a {g} song', '{m} {i} in {k}', 'give me some {g} in {k} please', '{i} solo, {k}, {m}', '{g}',
          '{k}', 'a {m} piece', '{g} ballad for {i} in {k}', 'short {g} loop in {k}', '{m} {g}']
PAT_UK = ['{g} у {kl}', '{m} твір для {i} у {kl}', '{i}, {k}', 'щось {m} на {i}', '{g} з {i}, {k}', 'напиши {g}',
          '{k}', '{g}', '{m} {g}', 'п\'єса в {kl} для {i}']
NO_KEY_EN = ['in a minor key', 'in a major key', 'minor tonality', 'major mode', 'in some minor key']
NO_KEY_UK = ['у мінорній тональності', 'в мажорі', 'мінорний лад']


def key_spelling_en(rng):
    """(text, key index) in one of many user spellings."""
    letter = rng.choice(LETTERS)
    acc = rng.choice(['', '', '', '#', 'b'])
    if (letter, acc) in (('E', '#'), ('B', '#'), ('C', 'b'), ('F', 'b')):
        acc = ''
    minor = rng.random() < 0.5
    k = (PC[letter] + {'': 0, '#': 1, 'b': -1}[acc]) % 12 + (12 if minor else 0)
    acc_txt = {'': [''], '#': ['#', '♯', ' sharp', '-sharp'], 'b': ['b', '♭', ' flat', '-flat']}[acc]
    a = rng.choice(acc_txt)
    l = letter if rng.random() < 0.7 else letter.lower()
    mode = 'minor' if minor else 'major'
    forms = [f'{l}{a} {mode}', f'{l}{a}-{mode}', f'{l}{a} {mode[:3]}']
    if a in ('', '#', 'b'):
        forms.append(f'{letter}{a}m' if minor else f'{letter}{a}maj')
    return rng.choice(forms), k


def key_spelling_uk(rng):
    """(nominative, locative, key index)."""
    letter = rng.choice(LETTERS)
    acc = rng.choice(['', '', '', 'дієз', 'бемоль'])
    if (letter, acc) in (('E', 'дієз'), ('B', 'дієз'), ('C', 'бемоль'), ('F', 'бемоль')):
        acc = ''
    minor = rng.random() < 0.5
    k = (PC[letter] + {'': 0, 'дієз': 1, 'бемоль': -1}[acc]) % 12 + (12 if minor else 0)
    note = UK_NOTE[letter] + (rng.choice(['-', ' ']) + acc if acc else '')
    mode = 'мінор' if minor else 'мажор'
    sep = rng.choice([' ', '-']) if not acc else ' '
    return f'{note}{sep}{mode}', f'{note}{sep}{mode}і', k


def synth_prompt(rng):
    """One user-style prompt: (text, lang, key or -1, [genres])."""
    uk = rng.random() < 0.35
    key = -1
    genres = []
    if uk:
        pat = rng.choice(PAT_UK)
        kn, kl, k = key_spelling_uk(rng)
        if rng.random() < 0.1 and '{k' in pat:
            kn = kl = rng.choice(NO_KEY_UK)
            k = -1
        r = rng.random()
        if r < 0.65:
            g = rng.choice(sorted(GENRES_UK))
            gt, genres = rng.choice(GENRES_UK[g]), [g]
        else:
            gt = rng.choice(OTHER_UK)
        text = pat.format(g=gt, k=kn, kl=kl, m=rng.choice(MOOD_UK), i=rng.choice(INSTR_UK))
    else:
        pat = rng.choice(PAT_EN)
        kt, k = key_spelling_en(rng)
        if rng.random() < 0.1 and '{k}' in pat:
            kt, k = rng.choice(NO_KEY_EN), -1
        r = rng.random()
        if r < 0.65:
            g = rng.choice(sorted(GENRES_EN))
            gt, genres = rng.choice(GENRES_EN[g]), [g]
        else:
            gt = rng.choice(OTHER_EN)
        text = pat.format(g=gt, k=kt, m=rng.choice(MOOD_EN), i=rng.choice(INSTR_EN))
    if '{k' in pat:
        key = k
    if '{g}' not in pat:
        genres = []
    if rng.random() < 0.3:
        text = text.lower()
    elif rng.random() < 0.3:
        text = text[:1].upper() + text[1:]
    return text, 'uk' if uk else 'en', key, genres


# ---------------------------------------------------------------------------------------------------------- captions
def held_out(set_name, fid):
    return int(hashlib.md5(f'{set_name}/{fid}'.encode()).hexdigest()[:8], 16) % 100 < 5


def row(text, source, lang, kind, split, facts_key=-1, key=None, genres=None):
    ks = parse_keys(text) if key is None else ([key] if key >= 0 else [])
    gs = parse_genres(text) if genres is None else genres
    return dict(text=text, source=source, lang=lang, kind=kind, split=split, key=ks[0] if ks else -1,
                genres=[g for g in gs if g in ARIA_GENRES], facts_key=facts_key)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default='/home/dmytro-hilei/pythonProjects/MusicAutoregresiveModel/results')
    p.add_argument('--out', required=True)
    p.add_argument('--files', default='short=30000,medium=15000,long=5000,template=15000,midicaps=10000',
                   help='captioned files used per kind (train + held out)')
    p.add_argument('--captioners', nargs='+', default=['haiku', 'qwen'], help='whose captions to use (haiku, qwen, gemma_uk)')
    p.add_argument('--clean', action='store_true', help='read <captioner>.clean.jsonl (tools/caption_pilot/clean.py)')
    p.add_argument('--exclude', nargs='*', default=[], help='prompt files of caption_split.py: their songs are left out')
    p.add_argument('--synth', type=int, default=40000)
    p.add_argument('--noisy', type=float, default=0.3, help='share of train texts that also get a typo copy')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    rng = random.Random(a.seed)
    budget = {k: int(v) for k, v in (x.split('=') for x in a.files.split(','))}
    sets = sorted(Path(a.results).glob('caption_census*'))
    store_file = {d.name: {r['id']: (r['store'], r['file']) for r in map(json.loads, open(d / 'files.jsonl'))} for d in sets}
    held = {store_file[q['set']][q['set_id']] for f in a.exclude for q in json.loads(Path(f).read_text())['prompts']}
    files, n_held, seen = [], 0, set()
    for d in sets:
        facts = {json.loads(l)['id']: json.loads(l)['facts'] for l in open(d / 'facts.jsonl')}
        ref = {json.loads(l)['id']: json.loads(l) for l in open(d / 'reference.jsonl')}
        caps = {}
        for src in a.captioners:
            path = d / (f'{src}.clean.jsonl' if a.clean else f'{src}.jsonl')
            if path.exists():
                for line in open(path):
                    r = json.loads(line)
                    if 'en' in r and r['id'] not in caps:
                        caps[r['id']] = (src, r)
        for fid, (src, r) in caps.items():
            if store_file[d.name].get(fid) in held:
                n_held += 1
                continue
            if store_file[d.name].get(fid) in seen:            # the same file in two sets (6 / 7 and 8): once
                continue
            seen.add(store_file[d.name].get(fid))
            files.append((d.name, fid, src, r, facts.get(fid, {}), ref.get(fid, {})))
    rng.shuffle(files)
    print(f'{len(files):,} captioned files ({n_held:,} left out by --exclude)')

    out, agree = [], Counter()
    for kind, n in budget.items():
        for set_name, fid, src, r, f, ref in files[:n]:
            split = 'eval' if held_out(set_name, fid) else 'train'
            fk = key_name_to_index(f.get('key'))
            if kind in ('short', 'medium', 'long'):
                for lang in ('en', 'uk'):
                    t = (r.get(lang) or {}).get(kind)
                    if t:
                        out.append(row(t, src, lang, kind, split, fk))
                        if out[-1]['key'] >= 0 and fk >= 0:
                            agree[(lang, out[-1]['key'] == fk)] += 1
            elif kind == 'template':
                for lang in ('en', 'uk'):
                    t = ref.get(f'template_{lang}')
                    if t:
                        out.append(row(t, 'template', lang, kind, split, fk))
            elif kind == 'midicaps' and ref.get('midicaps'):
                out.append(row(ref['midicaps'], 'midicaps', 'en', kind, split, fk))
    for i in range(a.synth + 2000):
        text, lang, key, genres = synth_prompt(rng)
        out.append(row(text, 'synth', lang, 'synth', 'eval' if i >= a.synth else 'train', key=key, genres=genres))
    extra = []
    for r in out:
        if r['split'] == 'eval' or rng.random() < a.noisy:
            extra.append(dict(r, text=noisy(r['text'], rng.uniform(0.02, 0.08), rng), kind=r['kind'] + '_noisy'))
    out += extra
    for lang in ('en', 'uk'):
        n = agree[(lang, True)] + agree[(lang, False)]
        print(f'{lang}: the key a caption names equals the facts key in {agree[(lang, True)] / max(n, 1):.1%} of {n:,}')
    c = Counter((r['split'], r['kind']) for r in out)
    for k in sorted(c):
        print(k, c[k])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    with open(Path(a.out) / 'texts.jsonl', 'w') as fo:
        for r in out:
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{len(out):,} texts -> {a.out}/texts.jsonl; with a key {sum(r["key"] >= 0 for r in out):,}, '
          f'with a genre {sum(bool(r["genres"]) for r in out):,}')
    for r in rng.sample([r for r in out if r['source'] == 'synth'], 12):
        print('  synth:', r['text'], '|', KEY_NAMES[r['key']] if r['key'] >= 0 else '-', r['genres'])


if __name__ == '__main__':
    main()
