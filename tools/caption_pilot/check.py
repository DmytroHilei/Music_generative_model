# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Caption pilot, step 3: automatic checks of each captioner's output, and a blind A/B review page.

    .venv/bin/python tools/caption_pilot/check.py                       # summary.md + review.html for haiku vs qwen
    .venv/bin/python tools/caption_pilot/check.py --picks ~/Downloads/caption_picks.json   # unblind your review

Automatic checks per caption (EN and UK, short / medium / long), against the file's computed features and labels with
the existing caption checker (musicar/generation/caption_match.py: the words of the template vocabulary, EN + UK):
  contradicts   clear on the facts: an instrument of a family that plays nowhere in the piece, drums with no drums, a
                key other than the given one; in short / medium captions also 'no drums' with drums or a dynamics /
                pace / register word on the opposite side of the file's level (long captions describe sections)
  outside       genre / mood words outside the file's labels (information only: labels are noisy)
  key_no_fact   names a key or mode although the facts gave none
  bpm           names a tempo as a number of BPM although the facts give none (MidiCaps files have one)
  words         length in words, and the share inside the prompt's ranges (short 3-12, medium 15-35, long 40-90)
  uk_latin      Latin words in a Ukrainian caption other than the artist / band name; uk_ru: Russian-only letters or
                common Russian words (и, с, что, это, ...); a lower bound, read the review page for the rest
  openings      distinct first three words of the medium EN captions (variety)
The checker only knows the template vocabulary, so it misses free wording ("hushed", "thunderous"): it counts a
lower bound of the contradictions, and the same bound for both captioners.

Review page: --review-n files both captioners did, A / B order random per file (key in review_key.json, don't open it
before you are done). Your picks stay in the browser; "Download picks" saves caption_picks.json for --picks.
"""

import argparse
import html
import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from musicar.generation.caption_match import FileAttributes, match, parse_caption  # noqa: E402
from musicar.text import vocab as V  # noqa: E402
from musicar.text.captions import NOTE_NAMES, PITCH_CLASS, StoreCaptions  # noqa: E402

LEVELS = ('short', 'medium', 'long')
RANGE = dict(short=(3, 12), medium=(15, 35), long=(40, 90))
RU_ONLY = re.compile(r'[ыэъё]', re.I)
# Russian words that are not Ukrainian (standalone 'и' / 'с', ...): Russian letters alone miss them
RU_WORDS = re.compile(r'(?<![\w\'’-])(и|с|со|что|это|как|или|очень|только|также|тоже|под|нет|когда|который|которая|которые|звучит|время|после|начинается|становится)(?![\w\'’-])', re.I)
CHORD = re.compile(r'[A-G][#b]?(?:m|maj|min|dim|aug|sus|add|M)?\d*(?:[b#]\d+)*(?:/[A-G][#b]?)?')  # Dm7b5/C
NEG_DRUMS = re.compile(r'(?:без|without|no)\b[^.;:]{0,60}(?:ударн|drum|percussion)', re.I)
BPM = re.compile(r'\d{2,3}\s*(?:bpm|beats per minute|уд\.?\s*/\s*хв|ударів на хвилину)', re.I)


def load_jsonl(path):
    p = Path(path)
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def words(text):
    return len(re.findall(r"[\w'’-]+", text))


def families(fact):
    """GM families (program // 8, 'drums') of every instrument in the facts, file level and sections."""
    ids = {i['name'] for i in fact['instruments']} | {n for sec in fact.get('sections', []) for n in sec['instruments']}
    return {'drums' if p == 128 else p // 8 for p, vid in enumerate(V.GM_TO_ID) if vid in ids}


def check_caption(text, lang, level, fact, attrs, allowed_latin):
    """Contradictions that are clear on the facts (a lower bound): an instrument with no instrument of its family
    anywhere in the piece, drums named with no drums, a key other than the given one, and in short / medium captions
    (which describe the whole piece; long ones also describe sections) 'no drums' with drums, or a dynamics / pace /
    register word on the opposite side of the file's level. Genre / mood words outside the file's labels: counted
    apart (labels are noisy and prose uses related genres)."""
    wants = parse_caption(text)
    fams = families(fact)
    bad = {}
    inv = [label for label, progs in wants['instruments'] if not {p // 8 for p in progs if p < 128} & fams
           and not ({128} & set(progs) and 'drums' in fams)]
    if wants['drums'] and 'drums' not in fams and not NEG_DRUMS.search(text):  # 'без інших інструментів і ударних'
        inv.append('drums')
    if inv:
        bad['instruments'] = inv
    if wants['key'] and fact.get('key'):
        pc, mode = wants['key']
        tonic, fmode = fact['key'].split()
        if mode != fmode or (pc is not None and pc != PITCH_CLASS[tonic]):
            bad['key'] = [('' if pc is None else NOTE_NAMES[pc] + ' ') + mode]
    _, _, cats = match(wants, attrs, categories=True)
    if level != 'long':
        lv = [k for k, v in cats.get('levels', {}).items() if v == 0]
        if wants['no_drums'] and 'drums' in fams:
            lv.append('no drums')
        if lv:
            bad['levels'] = lv
    outside = [k for c in ('genre', 'mood') for k, v in cats.get(c, {}).items() if v == 0]
    r = dict(contradicts=bool(bad), bad=bad, key_no_fact=bool(wants['key']) and not fact.get('key'),
             bpm=bool(BPM.search(text)) and not fact.get('tempo_bpm'), outside_labels=bool(outside), words=words(text))
    if lang == 'uk':
        latin = [w for w in re.findall(r'[A-Za-z][A-Za-z0-9#/\'-]*', text)
                 if w.lower() not in allowed_latin and not CHORD.fullmatch(w)]
        r.update(uk_latin=bool(latin), uk_ru=bool(RU_ONLY.search(text) or RU_WORDS.search(text)))
    return r


def summarize(name, rows, facts, files, attrs_of):
    by_lang_level = {(lang, lv): [] for lang in ('en', 'uk') for lv in LEVELS}
    for row in rows:
        fid = row['id']
        fact = facts[fid]
        allowed = {w.lower() for k in ('composer_or_artist', 'composer_or_artist_uk') if fact.get(k)
                   for w in re.findall(r'[A-Za-z][A-Za-z\'-]+', fact[k])}
        for lang in ('en', 'uk'):
            for lv in LEVELS:
                r = check_caption(row[lang][lv], lang, lv, fact, attrs_of(fid), allowed)
                r['in_range'] = RANGE[lv][0] <= r['words'] <= RANGE[lv][1]
                by_lang_level[(lang, lv)].append(r)
    lines = [f'### {name}: {len(rows)} files', '',
             '| caption | contradicts | key without fact | BPM without fact | genre / mood outside labels | words (median) | in range | Latin in UK | Russian letters / words |',
             '|---|---|---|---|---|---|---|---|---|']
    cats = {}
    for (lang, lv), rs in by_lang_level.items():
        def share(k):
            return f"{np.mean([r[k] for r in rs]):.1%}" if rs and k in rs[0] else ''
        lines.append(f"| {lang} {lv} | {share('contradicts')} | {share('key_no_fact')} | {share('bpm')} | {share('outside_labels')} | "
                     f"{statistics.median(r['words'] for r in rs) if rs else ''} | {share('in_range')} | "
                     f"{share('uk_latin')} | {share('uk_ru')} |")
        for r in rs:
            for cat in r['bad']:
                cats[cat] = cats.get(cat, 0) + 1
    n_caps = sum(len(rs) for rs in by_lang_level.values())
    lines += ['', 'Contradictions by kind (share of all captions): '
              + (', '.join(f'{k} {v / n_caps:.1%}' for k, v in sorted(cats.items(), key=lambda kv: -kv[1])) or 'none')]
    openings = [' '.join(row['en']['medium'].lower().split()[:3]) for row in rows]
    lines.append(f'Distinct openings of EN medium captions: {len(set(openings))} / {len(openings)}')
    secs = [row.get('seconds') for row in rows if row.get('seconds') is not None]
    batches = {}
    for row in rows:
        batches.setdefault(row.get('batch'), row.get('usage') or {})
    out_tok = [u.get('output_tokens') or u.get('completion_tokens') for u in batches.values()
               if (u.get('output_tokens') or u.get('completion_tokens'))]
    think = [(u.get('output_tokens_details') or {}).get('thinking_tokens') for u in batches.values()]
    think = [t for t in think if t]
    if secs:
        lines.append(f'Time per file: median {statistics.median(secs):.1f} s (one batch at a time)')
    if out_tok:
        lines.append(f'Output tokens per file: {sum(out_tok) / len(rows):.0f}' +
                     (f' (thinking {sum(think) / len(rows):.0f})' if think else ''))
    cost = [u.get('total_cost_usd') for u in batches.values() if u.get('total_cost_usd')]
    if cost:
        lines.append(f'API-price equivalent (not billed on Max): ${sum(cost):.2f} for {len(rows)} files')
    return lines


def fact_line(f):
    inst = ', '.join(f"{i['name']} {i['share']}" for i in f['instruments'])
    parts = [f['length'], inst, f"key {f.get('key') or '-'}", f"pace {f['pace']}", f"dynamics {f['dynamics']}"]
    if f.get('register'):
        parts.append(f"register {f['register']}")
    if f.get('genre'):
        parts.append('genre ' + ', '.join(f['genre']))
    if f.get('mood'):
        parts.append('mood ' + ', '.join(f['mood']))
    if f.get('composer_or_artist'):
        parts.append(f['composer_or_artist'])
    line = ' · '.join(parts)
    if f.get('sections'):
        line += '<br><span class="sec">' + ' → '.join(
            f"{s['from']} {'/'.join(s['instruments'][:3])}, {s['dynamics']}, {s['rhythm']}" for s in f['sections']) + '</span>'
    return line


def review_page(path, key_path, ids, names, rows_by, facts, refs, seed):
    rng = random.Random(seed)
    key, blocks = {}, []
    for n, fid in enumerate(ids, 1):
        order = names[:] if rng.random() < 0.5 else names[::-1]
        key[fid] = dict(A=order[0], B=order[1])
        cols = []
        for label, nm in zip('AB', order):
            r = rows_by[nm][fid]
            cells = ''.join(f'<p><b>{lang.upper()} {lv}</b> {html.escape(r[lang][lv])}</p>'
                            for lang in ('en', 'uk') for lv in LEVELS)
            cols.append(f'<div class="col"><h3>{label}</h3>{cells}</div>')
        ref = refs.get(fid, {})
        ref_html = ''.join(f'<p><b>{k}</b> {html.escape(v)}</p>' for k, v in
                           (('MidiCaps', ref.get('midicaps')), ('template EN', ref.get('template_en')),
                            ('template UK', ref.get('template_uk'))) if v)
        blocks.append(f'''<section data-id="{fid}"><h2>{n}. file {fid}</h2><p class="facts">{fact_line(facts[fid])}</p>
<div class="cols">{''.join(cols)}</div>
<details><summary>reference (not blind)</summary>{ref_html}</details>
<div class="pick">Better overall:
 <label><input type="radio" name="p{fid}" value="A">A</label>
 <label><input type="radio" name="p{fid}" value="B">B</label>
 <label><input type="radio" name="p{fid}" value="=">same</label>
 &nbsp; Wrong facts in: <label><input type="checkbox" name="eA{fid}">A</label>
 <label><input type="checkbox" name="eB{fid}">B</label>
 &nbsp; Bad Ukrainian in: <label><input type="checkbox" name="uA{fid}">A</label>
 <label><input type="checkbox" name="uB{fid}">B</label>
 <input type="text" name="n{fid}" placeholder="note" size="40"></div></section>''')
    page = f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Caption review</title><style>
:root{{--bg:#fff;--fg:#1d1d1f;--mut:#666;--line:#ddd;--card:#f6f6f7}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151517;--fg:#e8e8ea;--mut:#9a9aa0;--line:#333;--card:#1e1e22}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.45 system-ui,sans-serif;max-width:1200px;margin:0 auto;padding:16px}}
section{{border-top:1px solid var(--line);padding:12px 0}} h2{{font-size:16px;margin:0 0 4px}} h3{{margin:0 0 4px}}
.facts{{color:var(--mut);font-size:13px}} .sec{{font-size:12px}} .cols{{display:flex;gap:16px;flex-wrap:wrap}}
.col{{flex:1 1 420px;background:var(--card);border-radius:8px;padding:8px 12px}} .col p{{margin:4px 0}}
.pick{{margin-top:8px}} details{{color:var(--mut);font-size:13px;margin-top:6px}}
#bar{{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line)}}
</style></head><body>
<div id="bar"><b>Caption review</b>: {len(ids)} files, blind A/B (order random per file). <span id="count"></span>
 <button id="dl">Download picks</button></div>
{''.join(blocks)}
<script>
const KEY='caption_review_{seed}';
function state(){{const s={{}};document.querySelectorAll('input').forEach(i=>{{
 if(i.type==='radio'){{if(i.checked)s[i.name]=i.value}} else if(i.type==='checkbox'){{s[i.name]=i.checked}} else if(i.value){{s[i.name]=i.value}}}});return s}}
function save(){{const s=state();try{{localStorage.setItem(KEY,JSON.stringify(s))}}catch(e){{}}
 document.getElementById('count').textContent=Object.keys(s).filter(k=>k[0]==='p').length+' picked';}}
function load(){{let s={{}};try{{s=JSON.parse(localStorage.getItem(KEY)||'{{}}')}}catch(e){{}}
 document.querySelectorAll('input').forEach(i=>{{const v=s[i.name];if(v===undefined)return;
  if(i.type==='radio')i.checked=(i.value===v);else if(i.type==='checkbox')i.checked=!!v;else i.value=v}});save()}}
document.addEventListener('change',save);document.addEventListener('input',save);
document.getElementById('dl').onclick=()=>{{const b=new Blob([JSON.stringify(state(),null,1)],{{type:'application/json'}});
 const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='caption_picks.json';a.click()}};
load();
</script></body></html>'''
    Path(path).write_text(page)
    Path(key_path).write_text(json.dumps(key, indent=1))


def unblind(picks_path, key_path):
    picks = json.loads(Path(picks_path).read_text())
    key = json.loads(Path(key_path).read_text())
    wins, errs, uk = {}, {}, {}
    for fid, k in key.items():
        p = picks.get(f'p{fid}')
        if p in ('A', 'B'):
            wins[k[p]] = wins.get(k[p], 0) + 1
        elif p == '=':
            wins['same'] = wins.get('same', 0) + 1
        for side in 'AB':
            if picks.get(f'e{side}{fid}'):
                errs[k[side]] = errs.get(k[side], 0) + 1
            if picks.get(f'u{side}{fid}'):
                uk[k[side]] = uk.get(k[side], 0) + 1
    n = sum(wins.values())
    print(f'{n} files picked')
    print('better overall: ' + ', '.join(f'{k} {v}' for k, v in sorted(wins.items(), key=lambda kv: -kv[1])))
    print('wrong facts:    ' + (', '.join(f'{k} {v}' for k, v in errs.items()) or 'none'))
    print('bad Ukrainian:  ' + (', '.join(f'{k} {v}' for k, v in uk.items()) or 'none'))
    notes = {fid: picks[f'n{fid}'] for fid in key if picks.get(f'n{fid}')}
    for fid, note in notes.items():
        print(f"  {fid} (A = {key[fid]['A']}): {note}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dir', default='results/caption_pilot')
    p.add_argument('--names', nargs='+', default=['haiku', 'qwen'], help='output names to compare (<dir>/<name>.jsonl)')
    p.add_argument('--review-n', type=int, default=40)
    p.add_argument('--seed', type=int, default=1216)
    p.add_argument('--picks', default=None, help='caption_picks.json from the review page: print the unblinded tally')
    args = p.parse_args()
    d = Path(args.dir)
    if args.picks:
        unblind(args.picks, d / 'review_key.json')
        return
    files = {r['id']: r for r in load_jsonl(d / 'files.jsonl')}
    facts = {r['id']: r['facts'] for r in load_jsonl(d / 'facts.jsonl')}
    refs = {r['id']: r for r in load_jsonl(d / 'reference.jsonl')}
    rows_by = {}
    for nm in args.names:
        rows = load_jsonl(d / f'{nm}.jsonl')
        rows_by[nm] = {r['id']: r for r in rows}               # a rerun file keeps its last row
        print(f'{nm}: {len(rows_by[nm])} files')
    stores = {files[i]['store'] for nm in rows_by for i in rows_by[nm] if i in files}
    fa = {}
    for s in stores:
        caps = StoreCaptions(s, labels_dir=ROOT / 'data/labels', captions_dir=ROOT / 'data/captions')
        fa[s] = FileAttributes(caps.features, caps)

    def attrs_of(fid):
        return fa[files[fid]['store']](files[fid]['file'])

    out = ['# Caption pilot: automatic checks', '']
    for nm, rows in rows_by.items():
        if rows:
            out += summarize(nm, list(rows.values()), facts, files, attrs_of) + ['']
    (d / 'summary.md').write_text('\n'.join(out))
    print('\n'.join(out))
    print(f'-> {d}/summary.md')
    present = [nm for nm in args.names if rows_by.get(nm)]
    if len(present) == 2:
        both = sorted(set(rows_by[present[0]]) & set(rows_by[present[1]]))
        ids = random.Random(args.seed).sample(both, min(args.review_n, len(both)))
        review_page(d / 'review.html', d / 'review_key.json', ids, present, rows_by, facts, refs, args.seed)
        print(f'-> {d}/review.html ({len(ids)} files; open it in a browser)')
    else:
        print('review page needs two captioners with output')


if __name__ == '__main__':
    main()
