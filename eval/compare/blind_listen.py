# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Blind listening test of caption models on this machine: the same captions, one piece per model, shuffled and unlabelled.

    O="--out results/v3_listen"
    python eval/compare/blind_listen.py pieces $O --system v3 --folder v3b --checkpoint checkpoints/v3b    # GPU, per model
    python eval/compare/blind_listen.py build $O --systems A=v3 B=v3b V2=caption_v2
    python eval/compare/blind_listen.py serve $O          # http://127.0.0.1:8770
    python eval/compare/blind_listen.py tally $O

Captions: MIDICAPS of the MidiCaps first 200, drawn by a fixed seed, and the SHORT ones below (no loudness ones: every
clip is normalised to the same loudness). Every piece is the best of BEST candidates by generate.py --best-of's score
(caption match - runaway share - copies beyond a quarter), the same for every system; a candidate nobody can hear (no
note reaches velocity QUIET) is never taken.
pieces  the candidates head2head.py has not written: BEST - 1 more per MidiCaps caption (it keeps 16 per short caption)
        -> <out>/pieces/<folder>. Finished ones are skipped.
build   picks and renders. Every order of the systems comes up equally often; clips get random names.
serve   the page, on 127.0.0.1 only. Answers are saved to <out>/answers.json after every click. <out>/key.json is never
        served; the results appear on the page once every caption is answered.
"""
import argparse
import itertools
import json
import math
import random
import re
import secrets
import sys
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
H2H = ROOT / 'results' / 'head2head'
PAGE = Path(__file__).with_name('blind_listen.html')
SEED, MIDICAPS, BEST, MAX_S, QUIET = 20261227, 13, 4, 75.0, 16
SHORT = ('high-', 'minor-', 'uk_piano+', 'high+', 'fast+', 'guitar+', 'strings+', 'sad', 'happy', 'uk_minor+', 'uk_fast-',
         'uk_nodrums+')
SLOTS = ('1', '2', '3')
CHOICES = SLOTS + ('none',)


def draw(rng):
    """[(task, prompt, piece numbers of its candidates)], in page order."""
    prompts = {t: json.loads((H2H / t / 'prompts.json').read_text())['prompts'] for t in ('midicaps', 'text')}
    short = {p['id']: p for p in prompts['text']}
    pool = [p for p in prompts['midicaps'][:200] if not p.get('excluded')]
    items = [('midicaps', p, list(range(BEST))) for p in rng.sample(pool, MIDICAPS)]
    items += [('text', short[i], rng.sample(range(16), BEST)) for i in SHORT]
    rng.shuffle(items)
    return items


def path(out, folder, task, pid, k):
    new = task == 'midicaps' and k > 0
    return (out / 'pieces' / folder if new else H2H / task / folder) / f'{pid}_{k}.mid'


def pieces(a):
    from head2head import SYSTEMS
    from musicar.generation import piece
    out, spec = Path(a.out), SYSTEMS[a.system]
    options = {**spec.get('all', {}), **spec['midicaps'], 'checkpoint': a.checkpoint, 'num_samples': BEST - 1,
               'no_mp3': True}
    ids = [p['id'] for p in json.loads((H2H / 'midicaps/prompts.json').read_text())['prompts']]
    gen = None
    for task, p, ks in draw(random.Random(SEED)):
        names = [path(out, a.folder, task, p['id'], k) for k in ks if k > 0]
        if task != 'midicaps' or all(n.exists() for n in names):
            continue
        run = piece.settings(spec['presets'], **options, text=p['caption'], seed=1234 + ids.index(p['id']) + 1000)
        gen = gen or piece.Generator(run.checkpoint, 'auto', run.dtype)
        names[0].parent.mkdir(parents=True, exist_ok=True)
        for name, pc in zip(names, gen.run(run)):
            pc.midi(run.max_polyphony, run.max_delta).write(str(name))


def score(job):
    """generate.py --best-of's score of one MIDI file, or None for an inaudible one."""
    from head2head import read_midi
    from musicar.generation.caption_match import match, note_attributes, parse_caption
    from musicar.generation.piece import COPY_FREE, COPY_MIN
    from musicar.generation.repetition import copy_share
    mid, caption = job
    tok, prog = read_midi(mid)
    if tok[tok[:, 3].cumsum() * 0.02 < MAX_S, 1].max() < QUIET:
        return None
    a = note_attributes(tok, prog)
    copies = copy_share(tok[:, 0].tolist(), tok[:, 3], prog, COPY_MIN)
    return float(match(parse_caption(caption), a)[0] - a['runaway'] - max(0.0, copies - COPY_FREE))


def build(a):
    import pretty_midi
    from h2h_listen import render
    out, systems = Path(a.out), dict(s.split('=', 1) for s in a.systems)
    if (out / 'answers.json').exists():
        raise SystemExit(f'{out}/answers.json exists: this test has answers, use another --out')
    (out / 'clips').mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    items = draw(rng)
    orders = list(itertools.permutations(systems))
    orders = orders * (len(items) // len(orders)) + rng.sample(orders, len(items) % len(orders))
    rng.shuffle(orders)
    cands = [(path(out, d, task, p['id'], k), p['caption']) for task, p, ks in items for d in systems.values() for k in ks]
    with ProcessPoolExecutor(a.jobs) as ex:
        scores = dict(zip((c[0] for c in cands), ex.map(score, cands, chunksize=4)))
    trials, key, jobs = [], [], []
    for (task, p, ks), order in zip(items, orders):
        clips, best = [], {}
        for name in order:
            files = [path(out, systems[name], task, p['id'], k) for k in ks]
            mid = max((f for f in files if scores[f] is not None), key=scores.get)
            best[name], clip = str(mid), secrets.token_hex(8)
            jobs.append((mid, out / 'clips' / f'{clip}.mp3'))
            clips.append(clip)
        trials.append(dict(caption=p['caption'], clips=clips))
        key.append(dict(task=task, id=p['id'], order=order, files=best))

    def one(job):
        mid, mp3 = job
        render(mid, mp3, 0.0, min(MAX_S, pretty_midi.PrettyMIDI(str(mid)).get_end_time() + 2.5))
        return mp3.stat().st_size
    with ThreadPoolExecutor(a.jobs) as ex:
        size = sum(ex.map(one, jobs))
    (out / 'trials.json').write_text(json.dumps(trials, ensure_ascii=False, indent=1))
    (out / 'key.json').write_text(json.dumps(dict(systems=systems, trials=key), indent=1))
    print(f'{len(trials)} captions, {len(jobs)} clips, {size / 1e6:.0f} MB in {out}')


def done(answer):
    return bool(answer) and answer.get('best') in CHOICES and answer.get('fits') in CHOICES


def results(out):
    """{systems, best, fits, stuck: counts per system, pairs: A over B among the captions where one of the two was best}."""
    key = json.loads((out / 'key.json').read_text())
    answers = load_answers(out)
    names = list(key['systems'])
    count = {q: dict.fromkeys(names + ['none'], 0) for q in ('best', 'fits')}
    stuck = dict.fromkeys(names, 0)
    rows = []
    for i, t in enumerate(key['trials']):
        ans = answers.get(str(i))
        if not done(ans):
            continue
        pick = {q: t['order'][int(ans[q]) - 1] if ans[q] in SLOTS else 'none' for q in ('best', 'fits')}
        for q in pick:
            count[q][pick[q]] += 1
        for s in ans.get('stuck', []):
            stuck[t['order'][int(s) - 1]] += 1
        rows.append(dict(trial=i, order=t['order'], note=ans.get('note', ''), **pick))
    pairs = []
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            w, l = count['best'][x], count['best'][y]
            n = w + l
            p = min(1.0, 2 * sum(math.comb(n, j) for j in range(max(w, l), n + 1)) / 2 ** n) if n else 1.0
            pairs.append(dict(a=x, b=y, wins=w, losses=l, p=round(p, 3)))
    return dict(systems=names, answered=len(rows), total=len(key['trials']), stuck=stuck, pairs=pairs, rows=rows, **count)


def load_answers(out):
    f = out / 'answers.json'
    return json.loads(f.read_text()) if f.exists() else {}


def clean(raw, n):
    """One posted answer -> (trial index, stored answer), or None when it is malformed."""
    if not isinstance(raw, dict) or not isinstance(raw.get('trial'), int) or not 0 <= raw['trial'] < n:
        return None
    a = {q: raw[q] for q in ('best', 'fits') if raw.get(q) in CHOICES}
    a['stuck'] = [s for s in SLOTS if isinstance(raw.get('stuck'), list) and s in raw['stuck']]
    a['note'] = str(raw.get('note') or '')[:500]
    return raw['trial'], a


def handler(out):
    trials = json.loads((out / 'trials.json').read_text())
    clips = {c for t in trials for c in t['clips']}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, *args):
            pass

        def send(self, body, kind='application/json', code=200, **headers):
            body = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
            self.send_response(code)
            for k, v in {'Content-Type': kind, 'Content-Length': len(body), 'Cache-Control': 'no-store',
                         **{k.replace('_', '-'): v for k, v in headers.items()}}.items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split('?')[0]
            if path == '/':
                return self.send(PAGE.read_bytes(), 'text/html; charset=utf-8')
            if path == '/api/test':
                return self.send(dict(trials=trials, answers=load_answers(out)))
            if path == '/api/results':
                answers = load_answers(out)
                left = sum(not done(answers.get(str(i))) for i in range(len(trials)))
                return self.send(dict(error=f'{left} captions left'), code=403) if left else self.send(results(out))
            m = re.fullmatch(r'/clips/([0-9a-f]{16})\.mp3', path)
            if m and m[1] in clips:
                return self.audio((out / 'clips' / f'{m[1]}.mp3').read_bytes())
            self.send(dict(error='not found'), code=404)

        def audio(self, data):
            """With byte ranges: browsers need them to seek."""
            m = re.fullmatch(r'bytes=(\d*)-(\d*)', self.headers.get('Range', ''))
            if not m or not (m[1] or m[2]):
                return self.send(data, 'audio/mpeg', Accept_Ranges='bytes')
            start = int(m[1]) if m[1] else max(0, len(data) - int(m[2]))
            end = min(int(m[2]) if m[1] and m[2] else len(data) - 1, len(data) - 1)
            if start > end:
                return self.send(b'', 'audio/mpeg', 416, Content_Range=f'bytes */{len(data)}')
            self.send(data[start:end + 1], 'audio/mpeg', 206, Accept_Ranges='bytes',
                      Content_Range=f'bytes {start}-{end}/{len(data)}')

        def do_POST(self):
            size = int(self.headers.get('Content-Length') or 0)
            if self.path != '/api/answer' or size > 10_000 or self.headers.get('Content-Type') != 'application/json':
                self.close_connection = True
                return self.send(dict(error='bad request'), code=400)
            try:
                got = clean(json.loads(self.rfile.read(size)), len(trials))
            except ValueError:
                got = None
            if got is None:
                return self.send(dict(error='bad answer'), code=400)
            with lock:
                answers = load_answers(out)
                answers[str(got[0])] = got[1]
                tmp = out / 'answers.json.tmp'
                tmp.write_text(json.dumps(answers, ensure_ascii=False, indent=1))
                tmp.replace(out / 'answers.json')
            self.send(dict(ok=True))

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    g, b, s, t = (sub.add_parser(c) for c in ('pieces', 'build', 'serve', 'tally'))
    for x in (g, b, s, t):
        x.add_argument('--out', required=True)
    g.add_argument('--system', required=True, help='settings: a system of head2head.py')
    g.add_argument('--folder', required=True)
    g.add_argument('--checkpoint', required=True)
    b.add_argument('--systems', nargs=3, required=True, help='three label=folder pairs')
    b.add_argument('--jobs', type=int, default=8)
    s.add_argument('--port', type=int, default=8770)
    a = p.parse_args()
    if a.command in ('pieces', 'build'):
        dict(pieces=pieces, build=build)[a.command](a)
    elif a.command == 'tally':
        print(json.dumps(results(Path(a.out)), ensure_ascii=False, indent=1))
    else:
        print(f'http://127.0.0.1:{a.port}', flush=True)
        ThreadingHTTPServer(('127.0.0.1', a.port), handler(Path(a.out))).serve_forever()


if __name__ == '__main__':
    main()
