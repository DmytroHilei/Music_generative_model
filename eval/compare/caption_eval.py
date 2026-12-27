# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Caption following on the large held-out sets (Polyhymnia): one piece per caption, generated in batches, scored on the notes.

    python eval/compare/caption_eval.py midicaps --final-list <usb>/v1/final_list_<date> --real <dir> --out <dir>/midicaps_test.json
    python eval/compare/caption_eval.py run --checkpoint DIR --prompts midicaps_test.json rare_test.json --out OUT/<model> [--first 500]
    python eval/compare/caption_eval.py report --prompts midicaps_test.json rare_test.json --out OUT --models a b [--first 500]

midicaps  the songs of MidiCaps' own test set that the final list holds out (one per group of near-copies, none with a near-copy
          in training), shuffled. Text2midi and MIDI-LLM did not train on them either. The head-to-head's earlier prompts keep
          their ids (m000..), so old numbers can be compared on those.
rare_*    data_prep/retrain_dataset/caption_split.py: songs with rarer instruments, captions by Claude Haiku, half in Ukrainian,
          a third each short / medium / long.
run       sampling settings: --preset, --set name=value; finished batches are skipped, so a stopped run goes on.
report    means per set, language and caption length, the recall of every rarer instrument, and with several models the paired
          difference of each to the first one with its 95% interval (bootstrap over songs).

Scores (share of songs, first 60 s; only what the caption asks for): named = the named instruments that play (as families of
programs), key = tonic and mode, match = caption_match.match, runaway, loops = over half of the notes in exact 16-chord copies.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'eval' / 'compare'), str(ROOT / 'tools' / 'sweeps'), str(ROOT / 'tools' / 'caption_pilot')]
import gen_search_v3 as G  # noqa: E402
import h2h_midicaps as H  # noqa: E402
from musicar.generation.caption_match import match, note_attributes, parse_caption  # noqa: E402

SCORES = ('named', 'key', 'match', 'runaway', 'loops')
SECONDS = 60.0


def load(paths, first=0):
    """{set name: prompts}"""
    return {Path(p).stem: json.loads(Path(p).read_text())['prompts'][:first or None] for p in paths}


def build_midicaps(a):
    held = {x.strip() for s in ('validation', 'test') for x in open(a.final_list / f'heldout_gigamidi_{s}.txt')}
    everything = [json.loads(x) for x in open(a.captions, encoding='utf-8')]
    names, rows = H.program_names(everything), H.test_rows(everything)
    old, dev = ({p['md5']: p['id'] for p in json.loads((d / 'prompts.json').read_text())['prompts']} for d in (H.TASK_DIR, H.SPARE_DIR))
    order = sorted(m for m, r in rows.items() if m in held and m not in dev and r.get('tempo') and r.get('key'))
    np.random.default_rng(a.seed).shuffle(order)
    prompts, no_file = [], 0
    for m in order:
        path = next((f for f in (a.real / f'{m}.mid', H.TASK_DIR / 'real_all' / f'{m}.mid') if f.exists()), None)
        if path is None or H.read_midi(path) is None:
            no_file += 1
            continue
        r = rows[m]
        pid = old.get(m) or f'n{len(prompts):04d}'
        prompts.append(dict(id=pid, name=pid, md5=m, lang='en', level='long', caption=r['caption'], tempo=r['tempo'], key=H.key_index(r['key']),
                            programs=H.asked_programs(r['instrument_numbers_sorted'], r['instrument_summary'], names), real=str(path)))
    a.out.write_text(json.dumps(dict(seed=a.seed, rows=len(prompts), prompts=prompts), indent=1, ensure_ascii=False))
    print(f'{len(prompts)} songs ({sum(p["id"][0] == "m" for p in prompts)} of the earlier 500), {no_file} without a readable file -> {a.out}')


def score(job):
    """SCORES of one file and {instrument named in the caption: played}; a missing file fails everything it is asked for."""
    path, caption = job
    wants = parse_caption(caption)
    res = H.read_midi(path) if Path(path).exists() else None
    ask_key = wants['key'] is not None and wants['key'][0] is not None
    if res is None or not len(res[0]):
        return [0.0 if wants['instruments'] else np.nan, 0.0 if ask_key else np.nan, 0.0, 0.0, 0.0], {n: 0.0 for n, _ in wants['instruments']}
    tok, prog = H.first_seconds(*res, SECONDS)
    x = note_attributes(tok, prog)
    total, _, cats = match(wants, x, categories=True)
    named = {n: float(bool(ps & x['present'])) for n, ps in wants['instruments']}
    key = float(x['key'] == wants['key'][0] + 12 * (wants['key'][1] == 'minor')) if ask_key else np.nan
    copies = H.copy_share(tok[:, 0].tolist(), tok[:, 3], prog, H.COPY_LEN)
    return [np.mean(list(named.values())) if named else np.nan, key, total, float(x['runaway']), float(copies > G.LOOP_SHARE)], named


def scored(files, prompts):
    with ProcessPoolExecutor(8) as ex:
        out = list(ex.map(score, [(str(f), p['caption']) for f, p in zip(files, prompts)], chunksize=16))
    return np.array([r for r, _ in out], float), [n for _, n in out]


def run(a):
    runner = G.Runner(a.checkpoint, a.batch)
    G.PRESET = a.preset
    opts = {k: json.loads(v) for k, v in (s.split('=', 1) for s in a.set)}
    for name, prompts in load(a.prompts, a.first).items():
        took = runner.run(a.out / name, prompts, dict(opts, length_seconds=SECONDS), a.seed)
        print(f'{name}: {len(prompts)} pieces, {took:.0f} s', flush=True)


def interval(d, draws=2000, seed=0):
    d = d[np.isfinite(d)]
    b = np.random.default_rng(seed).choice(d, (draws, len(d))).mean(1)
    return d.mean(), *np.quantile(b, [.025, .975])


def report(a):
    md = ['# Caption following', '']
    for name, prompts in load(a.prompts, a.first).items():
        tables = {m: scored([a.out / m / name / f"{p['id']}_0.mid" for p in prompts], prompts) for m in a.models}
        if all('real' in p for p in prompts):
            tables['real files'] = scored([p['real'] for p in prompts], prompts)
        groups = {'all': np.ones(len(prompts), bool)}
        for f in ('lang', 'level'):
            values = sorted({p[f] for p in prompts})
            groups |= {v: np.array([p[f] == v for p in prompts]) for v in values if len(values) > 1}
        md += [f'## {name} ({len(prompts):,} songs)', '', '| model | songs | n | ' + ' | '.join(SCORES) + ' |', '|---' * (len(SCORES) + 3) + '|']
        for m, (x, _) in tables.items():
            md += [f'| {m} | {g} | {mask.sum():,} | ' + ' | '.join(f'{np.nanmean(x[mask, j]):.3f}' for j in range(len(SCORES))) + ' |'
                   for g, mask in groups.items()]
        first = a.models[0]
        for m in a.models[1:]:
            d = [interval(tables[m][0][:, j] - tables[first][0][:, j]) for j in range(len(SCORES))]
            md.append(f'| {m} - {first} | all | | ' + ' | '.join(f'{v:+.3f} ({lo:+.3f} to {hi:+.3f})' for v, lo, hi in d) + ' |')
        counts = {}
        for m, (_, named) in tables.items():
            for r in named:
                for n, v in r.items():
                    counts.setdefault(n, {}).setdefault(m, []).append(v)
        md += ['', '| instrument named in the caption | songs | ' + ' | '.join(tables) + ' |', '|---' * (len(tables) + 2) + '|']
        md += [f'| {n} | {len(c[first])} | ' + ' | '.join(f'{np.mean(c[m]):.2f}' for m in tables) + ' |'
               for n, c in sorted(counts.items(), key=lambda x: np.mean(x[1][first])) if len(c[first]) >= a.min_songs]
        md.append('')
    (a.out / 'caption_eval.md').write_text('\n'.join(md))
    print('\n'.join(md))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    m = sub.add_parser('midicaps')
    m.add_argument('--final-list', type=Path, required=True)
    m.add_argument('--captions', type=Path, default=ROOT / 'data' / 'midicaps' / 'train.json')
    m.add_argument('--real', type=Path, required=True, help='folder with <md5>.mid of the songs the head-to-head does not have')
    m.add_argument('--seed', type=int, default=1224)
    m.add_argument('--out', type=Path, required=True)
    r, s = sub.add_parser('run'), sub.add_parser('report')
    for x in (r, s):
        x.add_argument('--prompts', nargs='+', required=True)
        x.add_argument('--out', type=Path, required=True)
        x.add_argument('--first', type=int, default=0, help='the first N songs of every set')
    r.add_argument('--checkpoint', required=True)
    r.add_argument('--preset', default='caption_v2')
    r.add_argument('--set', nargs='*', default=[], help='generation options, name=<json value>')
    r.add_argument('--batch', type=int, default=32)
    r.add_argument('--seed', type=int, default=1224)
    s.add_argument('--models', nargs='+', required=True)
    s.add_argument('--min-songs', type=int, default=10)
    a = p.parse_args()
    dict(midicaps=build_midicaps, run=run, report=report)[a.command](a)


if __name__ == '__main__':
    main()
