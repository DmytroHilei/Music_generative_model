# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Caption set around the rarer instruments from the rest of GigaMIDI: files of the final training list that pass
prepare.py's rules and are in no caption set yet; always next a file with the instrument that has the fewest captioned (or
prepared) files, files with a genre / artist label and 2-8 instruments first. Tokens are read from the Hub store by range,
from the signed file links (resolved once an hour, so the Hub's request limit is hardly touched).

    .venv/bin/python tools/caption_pilot/prepare_rare_giga.py --pool logs/night/pool.npz --out results/caption_census9 --n 30000

pool.npz: ok (files that may be picked), meta (has a genre / artist label), row (census row), one entry per store file.
"""
import argparse
import collections
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from huggingface_hub import get_token, hf_hub_url

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).parent)]
import prepare as P  # noqa: E402
from rare_facts import COMMON, polish, sh  # noqa: E402
from musicar.text import vocab as V  # noqa: E402
from musicar.text.captions import StoreCaptions  # noqa: E402

REPO = 'Dimitri-206265/music-stores'


class Signed:
    """Ranged reads of the store's files from their signed links."""

    def __init__(self, store):
        self.store, self.links, self.lock, self.local = store, {}, threading.Lock(), threading.local()

    def link(self, part, old=None):
        with self.lock:
            url, t = self.links.get(part, (None, 0))
            if url is None or url == old or time.time() - t > 2400:
                r = requests.head(hf_hub_url(REPO, f'{self.store}/{part}', repo_type='dataset'), allow_redirects=False,
                                  headers={'Authorization': f'Bearer {get_token()}'}, timeout=30)
                r.raise_for_status()
                url = r.headers['Location']
                self.links[part] = (url, time.time())
            return url

    def get(self, part, a, b):
        s = self.local.__dict__.setdefault('s', requests.Session())
        old = None
        for k in range(6):
            try:
                old = self.link(part, old)
                r = s.get(old, headers={'Range': f'bytes={a}-{b - 1}'}, timeout=30)
                if r.status_code == 206 and len(r.content) == b - a:
                    return r.content
            except requests.RequestException:
                pass
            time.sleep(2 ** k / 2)
        raise RuntimeError(f'{part} {a}-{b}: read failed 6 times')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pool', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, default=30000)
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--check', type=int, default=0, help='only compare N files of set 8 with their stored facts')
    a = p.parse_args()
    caps = StoreCaptions('gigamidi_train', labels_dir='data/labels', captions_dir='data/captions')
    store = Signed('gigamidi_train')
    size = int(requests.head(store.link('offsets.npy'), timeout=30).headers.get('Content-Length', 0)) or None
    import io
    off = np.load(io.BytesIO(requests.get(store.link('offsets.npy'), timeout=120).content)).astype(np.int64)
    print('offsets', len(off), size, flush=True)

    def read(i):
        x, y = int(off[i]), int(off[i + 1])
        tok = np.frombuffer(store.get('tokens.u16', x * 8, y * 8), np.uint16).reshape(-1, 4).copy()
        return tok, np.frombuffer(store.get('programs.u8', x, y), np.uint8).astype(np.int64)

    if a.check:
        F = {r['id']: r['facts'] for r in map(json.loads, open('results/caption_census8/facts.jsonl'))}
        rows = random.Random(1).sample([json.loads(x) for x in open('results/caption_census8/files.jsonl')], a.check)
        with ThreadPoolExecutor(a.workers) as ex:
            t = time.time()
            got = list(ex.map(lambda r: json.loads(json.dumps(P.facts(caps, r['file'], *read(r['file']), 6))), rows))
        skip = {'ensemble', 'tempo_bpm', 'tempo_word'}
        same = sum({k: v for k, v in g.items() if k not in skip} == {k: v for k, v in F[r['id']].items() if k not in skip}
                   for g, r in zip(got, rows))
        print(f'{same} of {len(rows)} files: same facts as in set 8, {len(rows) / (time.time() - t):.0f} files/s')
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'haiku.jsonl').exists(), 'already being captioned'
    have = collections.Counter()                             # captioned or prepared files per instrument (>= 5% of the notes)
    for i in ('', 2, 3, 4, 5, 8):
        d = Path(f'results/caption_census{i}')
        done = {json.loads(x)['id'] for f in ('haiku.jsonl', 'qwen.jsonl') if (d / f).exists() for x in open(d / f)}
        for x in open(d / 'facts.jsonl'):
            r = json.loads(x)
            if i == 8 or r['id'] in done:
                have.update({v['name'] for v in r['facts']['instruments'] if sh(v) >= 5})
    z = dict(np.load(a.pool))
    names = [V.GM_TO_ID[q] for q in range(129)]
    ok = np.flatnonzero(z['ok'] & (z['row'] >= 0))
    bits = caps.instruments[ok]
    sets = [sorted({names[q] for q in np.flatnonzero(b)}) for b in bits]
    rng = random.Random(9)
    by = collections.defaultdict(list)
    for k, s in enumerate(sets):
        for n in s:
            if n not in COMMON:
                by[n].append((bool(z['meta'][ok[k]]), 2 <= len(s) <= 8, rng.random(), k))
    for v in by.values():
        v.sort()                                             # pop(): labelled, 2-8 instruments, then random
    count, taken, seen = collections.Counter({n: have[n] for n in by}), [], set()
    while len(taken) < a.n:
        live = [n for n in by if by[n]]
        if not live:
            break
        k = by[min(live, key=lambda n: count[n])].pop()[3]
        if k not in seen:
            seen.add(k)
            taken.append(k)
            count.update(n for n in sets[k] if n in by)
    print(f'{len(taken):,} files picked of {len(ok):,}', flush=True)

    def one(job):
        n, i = job
        tok, prog = read(i)
        F = P.facts(caps, i, tok, prog, 6)
        row, fid, r = caps.labels.get(i, {}), f'{n:05d}', random.Random(f'9-{i}')
        ref = dict(id=fid, midicaps=None, template_en=caps.caption(i, r, 'en'), template_uk=caps.caption(i, r, 'uk'))
        return dict(id=fid, store='gigamidi_train', file=i, md5=row.get('md5'), stratum='rare', census_row=int(z['row'][i])), F, ref

    drop, new, t = 0, collections.Counter(), time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(out / 'files.jsonl', 'w') as ff, open(out / 'facts.jsonl', 'w') as fa, \
            open(out / 'reference.jsonl', 'w') as fr:
        for n, (row, F, ref) in enumerate(ex.map(one, enumerate(int(ok[k]) for k in taken)), 1):
            drop += polish(F, have)
            new.update({v['name'] for v in F['instruments'] if sh(v) >= 5 and v['name'] not in COMMON})
            for h, r in ((ff, row), (fa, dict(id=row['id'], facts=F)), (fr, ref)):
                h.write(json.dumps(r, ensure_ascii=False) + '\n')
            if n % 2000 == 0:
                print(f'  {n:,} / {len(taken):,} files, {n / (time.time() - t):.0f} files/s', flush=True)
    (out / 'prepare.log').write_text(f'{len(taken)} files of GigaMIDI outside the earlier sets, rarest captioned instruments first '
                                     '(tools/caption_pilot/prepare_rare_giga.py)\nexit 0\n')
    print('instrument (>= 5% of the notes): captioned or in set 8 -> with this set')
    print(' | '.join(f'{n} {have[n]} -> {have[n] + new[n]}' for n in sorted(by, key=lambda n: have[n])))


if __name__ == '__main__':
    main()
