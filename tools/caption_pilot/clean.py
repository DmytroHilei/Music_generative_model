# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Rule pass over the free-text captions, no LLM: fixes what is unambiguous, drops a wrong sentence of a long caption, and
writes a template from the facts (fact_templates.py) where neither works. The originals stay as they are.

    tools/caption_pilot/lt_server.sh start                                  # LanguageTool on localhost:8099
    .venv/bin/python tools/caption_pilot/clean.py --sets results/caption_census*          # -> <set>/<captioner>.clean.jsonl
    tools/caption_pilot/lt_server.sh stop

Per caption:
  1. phrase fixes and misspellings (clean_rules.py): 'рідкісні ноти' -> 'розріджені ноти', 'барочний' -> 'бароковий',
     Latin letters inside Cyrillic words, 'в сі-бемолі мінорі' -> 'в сі-бемоль мінорі'
  2. Ukrainian spelling and grammar: LanguageTool. The speller sees every word form once; a form it rejects that is
     neither a known music term nor fixable rejects the sentence. Of the grammar rules a few edit, the agreement and
     case rules reject (minus their known false alarms), the style rules are off.
  3. facts (both languages): instruments, key, BPM, time signature, length, invented genre, foreign words
  A rejected sentence is dropped from a long caption when the first sentence and >= 30 words remain, else the caption is
  replaced by the template. A caption with a word three times in a row is replaced by the template too.
The Ukrainian of --template-uk captioners (default qwen: 28% of its files have clean Ukrainian, and wrong word senses pass
any rule) is written from the facts for every file.

Output rows: id, en, uk, captioner, clean = {'uk.long': 'fixed' | 'sentence dropped' | 'template'} (changed captions only).
Next to them <captioner>.clean.md: counts per caption kind, reasons, samples. data_prep/labels/census_captions.py --clean
reads these files.
"""
import argparse
import collections
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

import clean_rules as R  # noqa: E402
import fact_templates  # noqa: E402

URL = f"http://localhost:{os.environ.get('LT_PORT', 8099)}/v2/check"
LEVELS = ('short', 'medium', 'long')
MIN_WORDS = dict(short=2, medium=6, long=25)     # below: filler ("placeholder", "x", "Tiny") or a cut-off caption
MIN_WORDS_UK = dict(MIN_WORDS, long=17)         # the same text takes fewer words
SPLIT = re.compile(r'(?<=[.!?])\s+(?=[A-ZА-ЯІЇЄҐ0-9])')
REPEAT = re.compile(r'(?<!\w)(\w{3,})(?:[ ,]+\1(?!\w)){2,}', re.I)     # a word three times in a row ('легкої, легкої, легкої')
GRAMMAR = ','.join(sorted(R.LT_FIX | R.LT_REJECT))


def languagetool(texts, rules):
    """[[(rule, offset, length, replacements)] per text] of the enabled Ukrainian rules. Offsets are in code points (the
    server counts UTF-16 units; the captions hold no character beyond the BMP, others are cut by the caller)."""
    body = urllib.parse.urlencode(dict(language='uk-UA', text='\n\n'.join(texts), enabledRules=rules, enabledOnly='true'))
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, body.encode()), timeout=120) as r:
                matches = json.load(r)['matches']
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    out, start, k = [[] for _ in texts], 0, 0
    ends = []
    for t in texts:
        ends.append((start, start + len(t)))
        start += len(t) + 2
    for m in sorted(matches, key=lambda m: m['offset']):
        while k + 1 < len(texts) and m['offset'] >= ends[k + 1][0]:
            k += 1
        out[k].append((m['rule']['id'], m['offset'] - ends[k][0], m['length'], [x['value'] for x in m['replacements'][:2]]))
    return out


def spell(words):
    """The lower-case forms the speller rejects."""
    words = sorted(words)
    chunks = [words[i:i + 300] for i in range(0, len(words), 300)]
    with ThreadPoolExecutor(6) as pool:
        res = pool.map(lambda c: languagetool(c, 'MORFOLOGIK_RULE_UK_UA'), chunks)
    return {w for c, r in zip(chunks, res) for w, m in zip(c, r) if m}


def dictionary(texts):
    """(rejected forms, {rejected form: replacement or None}) over all word forms of the texts."""
    forms = {w.lower() for t in texts for w in R.WORD_UK.findall(t)}
    parts = {p for w in forms if '-' in w for p in w.split('-') if p}
    bad = spell(forms | parts)
    todo = {w: list(R.candidates(w)) for w in forms if not R.known(w, bad)}
    tried = {p for cs in todo.values() for c in cs for w in c.split() for p in {w, *w.split('-')} if p}
    bad |= spell(tried - forms - parts)
    return bad, {w: next((c for c in cs if c != w and all(R.known(p, bad) for p in c.split())), None) for w, cs in todo.items()}


def words(t, fixes, facts):
    """Replace the fixable forms of t; (text, a form is left that nothing explains)."""
    left = False

    def one(m):
        nonlocal left
        w = m.group()
        if w.lower() not in fixes:
            return w
        name = w[:1].isupper() and m.start() > 0
        if name and facts.composer:                     # the composer's or artist's name, as the captioner spelled it
            return w
        to = fixes[w.lower()]
        if to is None:
            left = left or w.lower()[:5] not in facts.composer
            return w
        return R.like(w, to)
    return R.WORD_UK.sub(one, t), left


def repair(caps, lang, facts, fixes, rejects_of):
    """{level: (text or None for a template, status, reasons)} of one file's captions in one language. rejects_of(texts):
    [(text, [(offset, rule)])] = the grammar step."""
    fixed = {}
    for lv in LEVELS:
        t = re.sub(r'[\U00010000-\U0010ffff]', '', caps[lv]).strip()
        t = R.phrases(t, lang)
        fixed[lv] = words(t, fixes, facts)[0] if lang == 'uk' else t
    least = MIN_WORDS_UK if lang == 'uk' else MIN_WORDS
    filler = {lv for lv in LEVELS if len(fixed[lv].split()) < least[lv] or fixed[lv].endswith(('...', '…'))}
    grammar = rejects_of([fixed[lv] for lv in LEVELS]) if lang == 'uk' else [(fixed[lv], []) for lv in LEVELS]
    out = {}
    for lv, (t, rejects) in zip(LEVELS, grammar):
        def reasons(s, start):
            why = R.problems(s, lang, facts)
            if lang == 'uk':
                if words(s, fixes, facts)[1]:
                    why.append('unknown word')
                why += ['grammar'] if any(start <= o < start + len(s) for o, _ in rejects) else []
            return why
        if lv in filler or len(filler) > 1:             # two of three are filler: the third is a false start too
            out[lv] = None, 'template', ['filler']
            continue
        if REPEAT.search(t):                            # the translator's or captioner's loop
            out[lv] = None, 'template', ['repeated word']
            continue
        why = reasons(t, 0)
        if not why:
            out[lv] = t, None if t == caps[lv] else 'fixed', []
            continue
        keep, pos, first_ok = [], 0, False
        for i, s in enumerate(SPLIT.split(t)):
            pos = t.index(s, pos)
            if not reasons(s, pos):
                keep.append(s)
                first_ok = first_ok or i == 0
            pos += len(s)
        short = ' '.join(keep)
        if lv == 'long' and first_ok and len(keep) >= 2 and len(short.split()) >= 30 and not R.problems(short, lang, facts):
            out[lv] = short, 'sentence dropped', why
        else:
            out[lv] = None, 'template', why
    return out


def chunk(job):
    rows, facts_of, fixes, template_uk = job
    done = []
    for r in rows:
        facts = R.Facts(json.loads(facts_of[r['id']])['facts'])
        res = {}
        for lang in ('en', 'uk'):
            if lang == 'uk' and template_uk:
                res[lang] = {lv: (None, 'template', ['captioner']) for lv in LEVELS}
            else:
                res[lang] = None
        done.append((r, facts, res))
    if not template_uk:                                 # one grammar request for the chunk
        texts = [words(R.phrases(re.sub(r'[\U00010000-\U0010ffff]', '', r['uk'][lv]).strip()), fixes, facts)[0]
                 for r, facts, _ in done for lv in LEVELS]
        checked = dict(zip(texts, (R.grammar(t, m) for t, m in zip(texts, languagetool(texts, GRAMMAR)))))
    out = []
    for r, facts, res in done:
        row, status, why = dict(id=r['id'], en={}, uk={}, captioner=r.get('captioner')), {}, {}
        for lang in ('en', 'uk'):
            got = res[lang] or repair(r[lang], lang, facts, fixes, lambda ts: [checked[t] for t in ts])
            template = None
            for lv in LEVELS:
                text, st, reasons = got[lv]
                if text is None:
                    template = template or fact_templates.captions(facts.f, random.Random(f"{r['id']}{lang}"), lang)
                    text = template[lv]
                row[lang][lv] = text
                if st:
                    status[f'{lang}.{lv}'] = st
                    why[f'{lang}.{lv}'] = reasons
        out.append((dict(row, clean=status), why, {k: r[k.split('.')[0]][k.split('.')[1]] for k in status}))
    return out


def clean_set(folder, by, a):
    src = folder / f'{by}.jsonl'
    rows = []
    with src.open() as fh:
        for i, line in enumerate(fh):
            if i >= a.offset and (i - a.offset) % a.every == 0 and not (a.limit and len(rows) >= a.limit):
                r = json.loads(line)
                rows.append({k: r.get(k) for k in ('id', 'en', 'uk', 'captioner')})
                if by in a.template_uk and not r.get('uk'):   # caption.py --langs en
                    rows[-1]['uk'] = dict.fromkeys(LEVELS, '-')
    rows = [r for r in rows if all(isinstance((r.get(g) or {}).get(lv), str) and r[g][lv].strip() for g in ('en', 'uk') for lv in LEVELS)]
    ids = {r['id'] for r in rows}
    facts = {}
    with (folder / 'facts.jsonl').open() as fh:
        for line in fh:
            fid = line[8:line.index('"', 8)]
            if fid in ids:
                facts[fid] = line
    template_uk = by in a.template_uk
    fixes = {}
    if not template_uk:
        _, fixes = dictionary([R.phrases(r['uk'][lv]) for r in rows for lv in LEVELS])

    def job(i):                                         # with only the fixes its own words need
        rs = rows[i:i + 20]
        own = {} if template_uk else {w: fixes[w] for r in rs for lv in LEVELS for x in R.WORD_UK.findall(R.phrases(r['uk'][lv]))
                                      if (w := x.lower()) in fixes}
        return rs, {r['id']: facts[r['id']] for r in rs}, own, template_uk

    def results(pool):                                  # in order, at most 4 jobs per worker in flight
        waiting = collections.deque()
        for i in range(0, len(rows), 20):
            waiting.append(pool.submit(chunk, job(i)))
            if len(waiting) >= 4 * a.workers:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()
    n, reasons, samples, files = collections.Counter(), collections.Counter(), collections.defaultdict(list), collections.Counter()
    rng = random.Random(1)
    dst = folder / f'{by}.clean{a.tag}.jsonl'
    tmp = dst.with_name(dst.name + '.part')
    with ProcessPoolExecutor(a.workers) as pool, tmp.open('w') as fh:
        for res in results(pool):
            for row, why, before in res:
                fh.write(json.dumps(row, ensure_ascii=False) + '\n')
                for lang in ('en', 'uk'):
                    files[lang, any(k.startswith(lang) for k in row['clean'])] += 1
                    for lv in LEVELS:
                        st = row['clean'].get(f'{lang}.{lv}', 'unchanged')
                        n[lang, lv, st] += 1
                        if st in ('unchanged', 'fixed') or why[f'{lang}.{lv}'] == ['captioner']:
                            if st != 'fixed':
                                continue
                        for w in set(why[f'{lang}.{lv}']):
                            reasons[lang, w] += 1
                        s = samples[lang, st]
                        s.append((row['id'], lv, why[f'{lang}.{lv}'], before[f'{lang}.{lv}'], row[lang][lv]))
                        if len(s) > 200:
                            del s[rng.randrange(len(s))]
    tmp.replace(dst)
    report(dst.with_suffix('.md'), folder, by, len(rows), n, reasons, samples, files, fixes, rng)
    line = ' | '.join(f"{lang}: " + ', '.join(f"{st} {sum(n[lang, lv, st] for lv in LEVELS) / (3 * len(rows)):.2%}" for st in
                                               ('unchanged', 'fixed', 'sentence dropped', 'template')) for lang in ('en', 'uk'))
    print(f'{dst}: {len(rows)} files | {line}', flush=True)


def report(path, folder, by, rows, n, reasons, samples, files, fixes, rng):
    stat = ('unchanged', 'fixed', 'sentence dropped', 'template')
    out = [f'# Rule pass: {folder.name}, {by} ({rows} files)', '', '| caption | ' + ' | '.join(stat) + ' |', '|---' * 5 + '|']
    for lang in ('en', 'uk'):
        for lv in LEVELS:
            out.append(f'| {lang} {lv} | ' + ' | '.join(f'{n[lang, lv, s] / rows:.2%}' for s in stat) + ' |')
    out += ['', '## Why a sentence or caption was replaced (captions)', '']
    out += [f'- {lang} {w}: {c}' for (lang, w), c in reasons.most_common()]
    unknown = [w for w, to in fixes.items() if to is None]
    out += ['', f'## Word forms: {len(fixes) - len(unknown)} fixed, {len(unknown)} unknown (reject the sentence)', '',
            'Unknown, a sample: ' + ', '.join(sorted(rng.sample(unknown, min(80, len(unknown))))), '', '## Samples', '']
    for (lang, st), s in sorted(samples.items()):
        out.append(f'### {lang}, {st}')
        for fid, lv, why, before, after in rng.sample(s, min(8, len(s))):
            out += ['', f'- {fid} {lv} ({", ".join(why) or "wording"})', f'  - before: {before}', f'  - after: {after}']
        out.append('')
    path.write_text('\n'.join(out) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sets', nargs='+', type=Path, required=True)
    p.add_argument('--captioners', nargs='+', default=['haiku', 'qwen'])
    p.add_argument('--template-uk', nargs='*', default=['qwen'], help='captioners whose Ukrainian is written from the facts')
    p.add_argument('--every', type=int, default=1, help='every n-th file (tests)')
    p.add_argument('--offset', type=int, default=0)
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--tag', default='', help='suffix of the output name (tests)')
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    try:
        languagetool(['Тиха музика.'], GRAMMAR)
    except OSError:
        sys.exit('LanguageTool does not answer: tools/caption_pilot/lt_server.sh start')
    for folder in a.sets:
        for by in a.captioners:
            if (folder / f'{by}.jsonl').exists():
                clean_set(folder, by, a)


if __name__ == '__main__':
    main()
