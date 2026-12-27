# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Listening kit for the beat-grid threshold (plan B6, context/retrain/gh200_retrain.md "Grid"): the v1 loader keeps
beat / bar / tempo / meter only where files.csv grid_share (share of notes on the file's own MIDI grid) >= a threshold
and sets them to unknown elsewhere. The threshold is set from hand labels: does the file's grid match the music?

Draws N files of a v1 store (default the Galaxy store galaxy_new) stratified over grid_share, with more files in the
middle bins where the threshold lies (most Galaxy files sit at 0.2-0.3, the chance level of performances without a
grid). Per file a ~30 s excerpt (from a third of the piece) is rendered with a click track on the file's own beats
(downbeats louder, a wood block on GM drums), in a shuffled order, so the label is blind to grid_share:
    <out>/index.html      players + on / part / off / ? buttons, "save labels.csv" (browser download)
    <out>/mp3/NN.mp3
    <key>/key.csv         id -> md5, source, grid_share (kept apart from the kit)
    python tools/v1/grid_label_kit.py --store <usb>/v1/galaxy_new --out <usb>/grid_kit --key results/v1_grid_kit
"""
import argparse
import csv
import io
import json
import random
import tempfile
import zlib
from pathlib import Path

import pretty_midi

from musicar.data.midi_io import render_mp3

# per grid_share bin [lo, hi): files drawn (60 in total)
BINS = [(0.0, 0.2, 4), (0.2, 0.3, 6), (0.3, 0.4, 8), (0.4, 0.5, 8), (0.5, 0.6, 8), (0.6, 0.7, 8), (0.7, 0.8, 8),
        (0.8, 0.9, 6), (0.9, 1.01, 4)]
SOUNDFONT = '/usr/share/sounds/sf2/FluidR3_GM.sf2'
CLICK_DOWN, CLICK_BEAT = 76, 77  # GM drums: hi / low wood block


def excerpt(pm, seconds):
    """(start, end) of the excerpt: from a third of the piece (not before the first note), seconds long."""
    starts = [n.start for i in pm.instruments for n in i.notes]
    first, end = min(starts), pm.get_end_time()
    t0 = max(first, min(end / 3, end - seconds))
    return t0, min(end, t0 + seconds)


def with_clicks(pm, t0, t1):
    """The notes inside [t0, t1) shifted to 0, plus a click on every beat of the file's own tempo map."""
    out = pretty_midi.PrettyMIDI(initial_tempo=120.0)
    for ins in pm.instruments:
        new = pretty_midi.Instrument(program=ins.program, is_drum=ins.is_drum, name=ins.name)
        new.notes = [pretty_midi.Note(n.velocity, n.pitch, n.start - t0, min(n.end, t1 + 2) - t0)
                     for n in ins.notes if t0 <= n.start < t1]
        new.control_changes = [pretty_midi.ControlChange(c.number, c.value, c.time - t0)
                               for c in ins.control_changes if t0 <= c.time < t1 and c.number == 64]
        if new.notes:
            out.instruments.append(new)
    down = {round(t, 4) for t in pm.get_downbeats()}
    click = pretty_midi.Instrument(program=0, is_drum=True, name='click')
    for t in pm.get_beats():
        if t0 <= t < t1:
            d = round(t, 4) in down
            click.notes.append(pretty_midi.Note(115 if d else 80, CLICK_DOWN if d else CLICK_BEAT, t - t0, t - t0 + 0.05))
    out.instruments.append(click)
    return out


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Beat grid labels</title>
<style>
:root { --bg: #fafaf7; --fg: #1d1d1b; --mute: #6b6b66; --line: #e2e1dc; --on: #2f7d4f; --part: #b07a12; --off: #b3402f;
        --q: #5a5a8a; --card: #fff; }
@media (prefers-color-scheme: dark) { :root { --bg: #161615; --fg: #ececea; --mute: #9a9a94; --line: #2c2c2a;
        --card: #1f1f1d; } }
body { background: var(--bg); color: var(--fg); font: 15px/1.45 system-ui, sans-serif; margin: 0 auto; max-width: 760px;
       padding: 16px; }
h1 { font-size: 20px; margin: 0 0 4px; } p { color: var(--mute); margin: 4px 0 12px; }
.row { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; margin: 8px 0;
       display: grid; grid-template-columns: 34px 1fr; gap: 6px 10px; align-items: center; }
.n { font-weight: 600; color: var(--mute); } audio { width: 100%; }
.btns { grid-column: 2; display: flex; gap: 6px; flex-wrap: wrap; }
button { border: 1px solid var(--line); background: transparent; color: var(--fg); border-radius: 6px; padding: 5px 12px;
         font: inherit; cursor: pointer; }
button.sel[data-v=on] { background: var(--on); color: #fff; } button.sel[data-v=part] { background: var(--part); color: #fff; }
button.sel[data-v=off] { background: var(--off); color: #fff; } button.sel[data-v="?"] { background: var(--q); color: #fff; }
input { grid-column: 2; border: 1px solid var(--line); background: transparent; color: var(--fg); border-radius: 6px;
        padding: 4px 8px; font: inherit; }
.bar { position: sticky; top: 0; background: var(--bg); padding: 8px 0; display: flex; gap: 12px; align-items: center;
       border-bottom: 1px solid var(--line); }
#save { background: var(--fg); color: var(--bg); }
</style></head><body>
<h1>Beat grid labels</h1>
<p>Each excerpt plays with a click on the file's own beats (louder on the downbeat). Does the click follow the music?
<b>on</b> = on the beat throughout; <b>part</b> = fits in places or drifts; <b>off</b> = no relation to the music;
<b>?</b> = can't tell. Labels are kept in this browser; "save labels.csv" downloads them.</p>
<div class="bar"><button id="save">save labels.csv</button><span id="count"></span></div>
<div id="list"></div>
<script>
const IDS = __IDS__;
const KEY = 'grid-labels-v1';
let labels = {};
try { labels = JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) { labels = {}; }
function store() { try { localStorage.setItem(KEY, JSON.stringify(labels)); } catch (e) {} count(); }
function count() { document.getElementById('count').textContent =
  Object.values(labels).filter(x => x && x.label).length + ' / ' + IDS.length + ' labelled'; }
const list = document.getElementById('list');
for (const id of IDS) {
  const row = document.createElement('div'); row.className = 'row';
  row.innerHTML = `<span class="n">${id}</span><audio controls preload="none" src="mp3/${id}.mp3"></audio>
    <div class="btns">${['on', 'part', 'off', '?'].map(v => `<button data-v="${v}">${v}</button>`).join('')}</div>
    <input placeholder="note (optional)">`;
  const cur = labels[id] || {};
  row.querySelectorAll('button').forEach(b => {
    if (b.dataset.v === cur.label) b.classList.add('sel');
    b.onclick = () => { labels[id] = {...(labels[id] || {}), label: b.dataset.v};
      row.querySelectorAll('button').forEach(x => x.classList.toggle('sel', x === b)); store(); };
  });
  const note = row.querySelector('input'); note.value = cur.note || '';
  note.oninput = () => { labels[id] = {...(labels[id] || {}), note: note.value}; store(); };
  list.appendChild(row);
}
document.getElementById('save').onclick = () => {
  const q = s => '"' + String(s || '').replace(/"/g, '""') + '"';
  const csv = 'id,label,note\\n' + IDS.map(id => [id, (labels[id] || {}).label, (labels[id] || {}).note].map(q).join(',')).join('\\n') + '\\n';
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv], {type: 'text/csv'}));
  a.download = 'labels.csv'; a.click();
};
count();
</script></body></html>
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--store', required=True, help='v1 store dir with files.csv, manifest.csv, sources.zlib')
    p.add_argument('--out', required=True)
    p.add_argument('--key', required=True, help='dir for key.csv (grid_share per id), apart from the kit')
    p.add_argument('--seconds', type=float, default=30.0)
    p.add_argument('--min-notes', type=int, default=300)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    store, out, key = Path(a.store), Path(a.out), Path(a.key)
    rng = random.Random(a.seed)
    rows = [r for r in csv.DictReader(open(store / 'files.csv')) if int(r['notes']) >= a.min_notes]
    pick = []
    for lo, hi, n in BINS:
        pool = [r for r in rows if lo <= float(r['grid_share']) < hi]
        pick += rng.sample(pool, min(n * 2, len(pool)))  # spares for files that fail to render
    want = {r['md5']: r for r in pick}
    where = {}
    with open(store / 'manifest.csv') as f:
        for r in csv.DictReader(f):
            if r['md5'] in want and r['status'] == 'stored' and r['midi_size']:
                where[r['md5']] = (int(r['midi_offset']), int(r['midi_size']))
    print(f'{len(pick)} candidates, {len(where)} with their MIDI in sources.zlib', flush=True)
    (out / 'mp3').mkdir(parents=True, exist_ok=True)
    key.mkdir(parents=True, exist_ok=True)
    done = []
    src = open(store / 'sources.zlib', 'rb')
    with tempfile.TemporaryDirectory() as tmp:
        for lo, hi, n in BINS:
            got = 0
            for r in [r for r in pick if lo <= float(r['grid_share']) < hi]:
                if got == n or r['md5'] not in where:
                    continue
                off, size = where[r['md5']]
                src.seek(off)
                try:
                    pm = pretty_midi.PrettyMIDI(io.BytesIO(zlib.decompress(src.read(size))))
                    t0, t1 = excerpt(pm, a.seconds)
                    mid = Path(tmp) / f'{r["md5"]}.mid'
                    with_clicks(pm, t0, t1).write(str(mid))
                    render_mp3(mid, SOUNDFONT)
                except Exception as e:  # broken file: take a spare
                    print(f'skip {r["md5"]}: {e}', flush=True)
                    continue
                mp3 = mid.with_suffix('.mp3')
                if not mp3.exists() or mp3.stat().st_size < 10_000:
                    print(f'skip {r["md5"]}: no audio', flush=True)
                    continue
                done.append((r, mp3.read_bytes(), round(t0, 1)))
                got += 1
            print(f'grid_share {lo:.1f}-{min(hi, 1):.1f}: {got} of {n}', flush=True)
    rng.shuffle(done)
    ids = []
    with open(key / 'key.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'md5', 'grid_share', 'notes', 'excerpt_start_s', 'source'])
        for i, (r, mp3, t0) in enumerate(done, 1):
            ids.append(f'{i:02d}')
            (out / 'mp3' / f'{i:02d}.mp3').write_bytes(mp3)
            w.writerow([f'{i:02d}', r['md5'], r['grid_share'], r['notes'], t0, r['source']])
    (out / 'index.html').write_text(PAGE.replace('__IDS__', json.dumps(ids)))
    print(f'{len(ids)} excerpts -> {out}/index.html, key -> {key}/key.csv')


if __name__ == '__main__':
    main()
