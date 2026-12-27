# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Ukrainian of English-only captions (run_english.sh) with the tuned translator: the English is cleaned first, the Ukrainian is
compared with it, clean.py then checks the Ukrainian.

    tools/caption_pilot/run_ukrainian.sh 8 9 1 2 3 5 4 6 7                       # this and clean.py for every set
    .venv/bin/python tools/caption_pilot/translate.py --retemplate --sets <set> ...    # templates again from fact_templates.py, no model

Per caption:
  1. English: round_times and the checks of clean.py; what fails is the template of both languages
  2. translation; lost() compares key, BPM, time signature, seconds, instruments, genre, tempo words, composer and the levels
     (loud / soft ...) of the two. A translation that lost something gets --retry other candidates, the first complete one is taken
  3. none is complete: the Ukrainian template
Writes <set>/<name>_uk.jsonl (id, en, uk, captioner, clean = what was replaced and why) and resumes after the files in it.
"""
import argparse
import collections
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

import clean_rules as R  # noqa: E402
import fact_templates  # noqa: E402
from clean import LEVELS, repair  # noqa: E402
from musicar.text.note_tables import caption_levels  # noqa: E402

I = re.I
TEMPO = [(re.compile(rf'(?<!\w)(?:{e})(?!\w)', I), re.compile(rf'(?<!\w)(?:{u})', I)) for e, u in (
    ('allegro', 'алегро'), ('andante', 'анданте'), ('adagio', 'адажіо'), ('largo', 'ларго'), ('presto', 'престо'), ('vivace', 'віваче'),
    ('moderato', 'модерато'), ('fast(?:-paced)?', 'швидк|стрімк|жвав'), ('slow(?:-paced)?', 'повільн'))]
GENRES_UK = {k: re.compile(rf'(?<!\w)(?:{p})', I) for k, p in {
    'pop': 'поп', 'rock': r'рок(?!і)', 'jazz': 'джаз', 'classical': 'класич', 'folk': 'фолк|народн', 'electronic': 'електрон',
    'blues': 'блюз', 'country': 'кантрі', 'baroque': 'барок'}.items()}
TENSE = re.compile(r'tens(?:e|ion)|intens|strain|dramatic', I)


def stems(name):
    return [w[:max(3, len(w) - 2)] for w in re.findall(r"[\w']+", name.lower())]


def lost(en, uk, facts):
    """What the Ukrainian does not say as the English does: names, [] = complete."""
    out, low = [], uk.lower()
    if set(R.keys(en, 'en')) != set(R.keys(uk, 'uk')):
        out.append('key')
    if set(R.BPM.findall(en)) - set(re.findall(r'\d+', uk)):
        out.append('tempo')
    if set(R.METER.findall(en)) != set(R.METER.findall(uk)):
        out.append('time signature')
    if R.seconds(en, 'en') - R.seconds(uk, 'uk'):
        out.append('time')
    rest = en
    for i in sorted(facts.f['instruments'], key=lambda i: -len(i['name'])):     # 'synth strings' before 'strings'
        name = i['name']
        rest, n = re.subn(rf"(?<![\w-]){re.escape(name)}(?:e?s)?(?![\w-])", '|', rest, flags=I)
        if not n:
            continue
        if not all(s in low for s in stems(i['uk'])) and not any(name in acc and rx.search(uk) for rx, acc in R.INSTRUMENTS['uk']):
            out.append('instrument')
            break
    if any(R.GENRES[k].search(en) and not rx.search(uk) for k, rx in GENRES_UK.items() if k in (facts.f.get('genre') or [])):
        out.append('genre')
    if any(e.search(en) and not u.search(uk) for e, u in TEMPO):
        out.append('tempo word')
    who, who_uk = (facts.f.get(k) or '' for k in ('composer_or_artist', 'composer_or_artist_uk'))
    if who_uk and who.split()[-1].lower() in en.lower() and who.split()[-1].lower() not in low and stems(who_uk)[-1] not in low:
        out.append('composer')
    a, b = caption_levels(en), caption_levels(uk)
    if any(a[k] and b[k] and a[k] * b[k] < 0 for k in a):
        out.append('level')
    return out


def polish(en, uk):
    """The translator's 'busy' = 'напружений' (tense) -> 'насичений'."""
    if re.search(r'\bbus(?:y|ier|iest|ily)\b', en, I) and not TENSE.search(en):
        uk = re.sub(r'(?<!\w)напружен(?!\w*ст)(\w*)', lambda m: R.like(m.group(), 'насичен' + m.group(1)), uk, flags=I)
    return R.phrases(uk)


class Translator:
    def __init__(self, path, batch, device):
        import torch
        from transformers import MarianMTModel, MarianTokenizer
        self.torch, self.batch, self.device = torch, batch, device
        self.tok = MarianTokenizer.from_pretrained(path)
        dtype = torch.float16 if device == 'cuda' else torch.float32
        self.model = MarianMTModel.from_pretrained(path, dtype=dtype).to(device).eval()
        self.model.generation_config.max_length = None

    def __call__(self, texts, beams=3, n=1):
        """n candidates per text, best first."""
        order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), [None] * len(texts)
        step = max(1, self.batch * 3 // beams)
        with self.torch.inference_mode():
            for i in range(0, len(order), step):
                ix = order[i:i + step]
                b = self.tok(['>>ukr<< ' + texts[j] for j in ix], return_tensors='pt', padding=True).to(self.device)
                got = self.tok.batch_decode(self.model.generate(**b, num_beams=beams, num_return_sequences=n, max_new_tokens=300),
                                            skip_special_tokens=True)
                for k, j in enumerate(ix):
                    out[j] = [x.strip() for x in got[k * n:(k + 1) * n]]
        return out


def translate(rows, facts_of, translator, retry, count):
    """The output rows of a list of {id, en}."""
    out, todo = [], []
    for r in rows:
        facts = R.Facts(facts_of[r['id']])
        en = {k: R.round_times(r['en'][k]) for k in LEVELS}
        row = dict(id=r['id'], en={}, uk={}, captioner=r.get('captioner') or 'gemma', clean={})
        tpl = {}

        def template(lang, facts=facts, tpl=tpl, fid=r['id']):  # the same text as clean.py's
            if lang not in tpl:
                tpl[lang] = fact_templates.captions(facts.f, random.Random(f'{fid}{lang}'), lang)
            return tpl[lang]
        for k, (t, status, why) in repair(en, 'en', facts, {}, None).items():
            if t is None:
                row['en'][k], row['uk'][k] = template('en')[k], template('uk')[k]
                row['clean'][f'en.{k}'] = row['clean'][f'uk.{k}'] = f"template: {', '.join(why)}"
                count.update(f'en {w}' for w in set(why))
            else:
                row['en'][k] = t
                if status == 'sentence dropped':
                    row['clean'][f'en.{k}'] = f"sentence dropped: {', '.join(why)}"
                todo.append((row, k, t, facts, template))
        out.append(row)
    first = [polish(t, c[0]) for (_, _, t, _, _), c in zip(todo, translator([x[2] for x in todo]))]
    again = []
    for x, uk in zip(todo, first):
        why = lost(x[2], uk, x[3])
        if why:
            again.append((x, why))
            count.update(f'first try: {w}' for w in why)
        else:
            x[0]['uk'][x[1]] = uk
    for (x, why), cands in zip(again, translator([x[2] for x, _ in again], beams=retry, n=retry) if again else []):
        row, k, t, facts, template = x
        good = next((c for c in (polish(t, c) for c in cands) if not lost(t, c, facts)), None)
        count['retry helped' if good else 'uk template'] += 1
        if good is None:
            good = template('uk')[k]
            row['clean'][f'uk.{k}'] = f"template: lost {', '.join(why)}"
            row.setdefault('lost', {})[k] = polish(t, cands[0])
            count.update(f'lost {w}' for w in why)
        row['uk'][k] = good
    count['captions'] += 3 * len(rows)
    return out


def retemplate(folder, name, tag=''):
    """The templates of <folder>/<name>_uk<tag>.jsonl written again by the current fact_templates.py, with the seeds translate() used;
    every other caption and field stays. (files, captions changed)."""
    path = folder / f'{name}_uk{tag}.jsonl'
    with (folder / 'facts.jsonl').open() as fh:
        facts = {line[8:line.index('"', 8)]: line for line in fh}
    tmp, files, changed = path.with_name(path.name + '.part'), 0, 0
    with path.open() as src, tmp.open('w') as dst:
        for line in src:
            r, tpl = json.loads(line), {}
            for key, why in (r.get('clean') or {}).items():
                if not why.startswith('template'):
                    continue
                lang, lv = key.split('.')
                if lang not in tpl:
                    tpl[lang] = fact_templates.captions(json.loads(facts[r['id']])['facts'], random.Random(f"{r['id']}{lang}"), lang)
                if r[lang][lv] != tpl[lang][lv]:
                    r[lang][lv], changed = tpl[lang][lv], changed + 1
            files += 1
            dst.write(json.dumps(r, ensure_ascii=False) + '\n')
    tmp.replace(path)
    return files, changed


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sets', nargs='+', type=Path, required=True, help='folders with <name>.jsonl and facts.jsonl')
    p.add_argument('--retemplate', action='store_true', help='only write the templates of <name>_uk.jsonl again (no model)')
    p.add_argument('--name', default='gemma')
    p.add_argument('--model', default='/data/small_captioners/tune/opus_music2')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--retry', type=int, default=6)
    p.add_argument('--chunk', type=int, default=2000, help='files per write')
    p.add_argument('--limit', type=int, default=0, help='files per set (tests)')
    p.add_argument('--every', type=int, default=1, help='every n-th file (tests)')
    p.add_argument('--tag', default='', help='suffix of the output name (tests)')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if a.retemplate:
        for folder in a.sets:
            files, changed = retemplate(folder, a.name, a.tag)
            print(f'{folder.name}: {files:,} files, {changed:,} template captions changed', flush=True)
        return
    translator = Translator(a.model, a.batch, a.device)
    for folder in a.sets:
        src, dst = folder / f'{a.name}.jsonl', folder / f'{a.name}_uk{a.tag}.jsonl'
        if not src.exists():
            continue
        if dst.exists() and (data := dst.read_bytes()) and not data.endswith(b'\n'):  # stopped in the middle of a write
            dst.write_bytes(data[:data.rfind(b'\n') + 1])
        done = {json.loads(line)['id'] for line in dst.open()} if dst.exists() else set()
        rows = [json.loads(line) for i, line in enumerate(src.open()) if i % a.every == 0]
        rows = [r for r in rows[:a.limit or None] if r['id'] not in done]
        ids = {r['id'] for r in rows}
        with (folder / 'facts.jsonl').open() as fh:                             # as text: parsed they take ~1 GB per set
            facts = {fid: line for line in fh if (fid := line[8:line.index('"', 8)]) in ids}
        count, t0 = collections.Counter(), time.time()
        for i in range(0, len(rows), a.chunk):
            part = rows[i:i + a.chunk]
            got = translate(part, {r['id']: json.loads(facts[r['id']])['facts'] for r in part}, translator, a.retry, count)
            with dst.open('a') as fh:
                fh.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in got))
            n = i + len(got)
            print(f'{folder.name}: {len(done) + n:,} of {len(done) + len(rows):,} files, {n * 3600 / (time.time() - t0):,.0f} files/h', flush=True)
        total = max(1, count.pop('captions', 0))
        print(f'{folder.name}: ' + ', '.join(f'{k} {v} ({v / total:.2%})' for k, v in count.most_common()), flush=True)


if __name__ == '__main__':
    main()
