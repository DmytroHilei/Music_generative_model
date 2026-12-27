# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Token format v1 stores straight from MIDI archives (Rust only, musicar_tok), for the retrain's dataset.

    # Galaxy, streamed from the Hub: only files the census doesn't have
    PYTHONPATH=. .venv/bin/python data_prep/retrain_dataset/v1_stream.py galaxy --out <dir>/galaxy_new --census <census_work>
    # an archive or folder (GigaMIDI's zip with its inner zips): only the files a census source kept
    PYTHONPATH=. .venv/bin/python data_prep/retrain_dataset/v1_stream.py archive --input <zip | tar.gz | dir> --out <dir> \
        --census <census_work> --keep-source gigamidi
    # Galaxy survivors from the local sources.zlib (no download), by the final list
    PYTHONPATH=. .venv/bin/python data_prep/retrain_dataset/v1_stream.py zlib --input <usb>/v1/galaxy_new --out <dir> \
        --keep-list <final_list>/keep_galaxy.txt
    # the same with the final list (MinHash + held-out rule, data_prep/retrain_dataset/final_list.py)
    PYTHONPATH=. .venv/bin/python data_prep/retrain_dataset/v1_stream.py archive --input <archive> --out <dir> \
        --keep-list <final_list>/keep_gigamidi.txt

Per MIDI file, in batches (Rust threads):
 1. token format v0 (musicar-L's) -> census hashes (exact / loose / loose_t, musicar_tok.census.store_census) and the
    duplicate test: galaxy = a census manifest row (any source, any status) or an earlier file of this run has the
    same loose hash; archive --keep-source S = the file's md5 is a row of census manifest S with status 'kept';
 2. rules on the v0 tokens: >= 64 notes, not drum-only (>= 90% drum notes), no runaway (> 150 notes/s or > 40 onsets/s);
 3. files that pass: token format v1 with every column (beat, bar, tempo, meter, pedal flag; locked vocab) and dry
    durations, plus a pass with pedal = extend whose durations become the extra column duration_pedal (the loader
    chooses dry or pedal-extended durations; dropping pedal = ignoring pedal + duration_pedal). grid = 'midi': beat /
    bar / tempo / meter always come from the file's tempo map and time signatures, and grid_share (files.csv) lets
    the loader set them to unknown below any threshold it picks, so the threshold is a load-time choice;
 4. --keep-midi (default for galaxy): the MIDI bytes of every file that is not a duplicate (stored, rule failures,
    broken, not stored for disk) go zlib-compressed into sources.zlib (manifest midi_offset / midi_size), so a
    later change of rules, columns or tokenizer is a local rerun, never a new download. Token writing keeps a disk
    reserve for the MIDI still to come (estimated from the stream so far); the MIDI stops only at --min-free-midi-gb;
 5. manifest.csv, one row for every MIDI file: name, md5, status, v0 notes, hashes, kept MIDI, and for stored files
    v1 notes, grid, grid_share, pedal share. status: stored | dup_census | dup_self | not_kept | broken | short |
    drum_only | runaway | v1_failed | not_stored_disk.
Store layout = musicar_train's v1 store (tokens.u16, programs.u8, <column>.u16, offsets.npy, files.csv, meta.json)
+ duration_pedal.u16 + signatures.u32 ((files, 128) MinHash of the v0 tokens, for the near-duplicate pass against the
census signatures without streaming again). meta.json's vocab has duration_pedal appended (same values as duration).

Robust for a night run: the Hub download reconnects from the same byte (HTTP Range) after a dropped connection; the
store, the manifest and a done list are checkpointed together every --checkpoint-min minutes, and a rerun with the
same --out resumes from the last checkpoint (a stream is read again from the start, skipping done members); token
writing stops while the output disk has less than --min-free-gb free (the manifest goes on).
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np

try:
    import musicar_tok
    from musicar_tok import census as mt_census
except ImportError:
    sys.exit('needs the Rust tokenizer: uv pip install --python .venv/bin/python ../musicar-train/rust/musicar-tok-py')

GALAXY = ('projectlosangeles/Galaxy-MIDI-Dataset', 'Galaxy-MIDI-Dataset-CC-BY-NC-SA.tar.gz')
MIDI_EXT = ('.mid', '.midi', '.kar')
COLUMNS = ['beat', 'bar', 'tempo', 'meter', 'pedal', 'duration_pedal']
MANIFEST = ['name', 'md5', 'status', 'notes_v0', 'exact', 'loose', 'loose_t', 'notes_v1', 'grid', 'grid_share',
            'pedal_share', 'midi_offset', 'midi_size']
NO_MIDI = ('dup_census', 'dup_self', 'not_kept')   # statuses whose MIDI is not kept (a copy exists elsewhere)
DT = 0.02


# ---------------------------------------------------------------- sources: (name, bytes) per MIDI file

class ResumableHTTP:
    """A read()-only stream of a URL that reconnects with an HTTP Range header after a network error, so a gzip
    decompressor reading from it never notices the drop."""

    def __init__(self, url, headers, retries=50):
        import requests
        self.requests, self.url, self.headers, self.retries = requests, url, headers, retries
        self.pos, self.resp, self.it, self.buf = 0, None, None, b''
        self.t0 = time.time()
        self._open()
        self.total = int(self.resp.headers.get('Content-Length', 0))

    def _open(self):
        h = dict(self.headers, **({'Range': f'bytes={self.pos}-'} if self.pos else {}))
        self.resp = self.requests.get(self.url, headers=h, stream=True, timeout=60)
        self.resp.raise_for_status()
        self.it = self.resp.iter_content(1 << 20)

    def read(self, n=-1):
        while n < 0 or len(self.buf) < n:
            for attempt in range(self.retries):
                try:
                    chunk = next(self.it, None)
                    break
                except Exception as e:  # noqa: BLE001 -- dropped connection: reopen at the same byte
                    wait = min(300, 10 * (attempt + 1))
                    print(f'  network: {type(e).__name__}; reconnecting at byte {self.pos:,} in {wait} s', flush=True)
                    time.sleep(wait)
                    try:
                        self._open()
                    except Exception as e2:  # noqa: BLE001
                        print(f'  reconnect failed: {type(e2).__name__}', flush=True)
            else:
                raise RuntimeError('network: too many reconnects')
            if chunk is None:
                break
            self.buf += chunk
            self.pos += len(chunk)
            if time.time() - getattr(self, 'last_log', self.t0) > 300:
                self.last_log = time.time()
                print(f"{time.strftime('%H:%M')} download {self.pos / 1e9:.1f} GB "
                      f"({self.pos / 1e6 / (time.time() - self.t0):.1f} MB/s)", flush=True)
        if n < 0:
            out, self.buf = self.buf, b''
        else:
            out, self.buf = self.buf[:n], self.buf[n:]
        return out


def galaxy_members(skip, info):
    from huggingface_hub import get_token, hf_hub_url
    url = hf_hub_url(GALAXY[0], GALAXY[1], repo_type='dataset')
    token = get_token()
    stream = ResumableHTTP(url, {'Authorization': f'Bearer {token}'} if token else {})
    info['total'] = stream.total
    print(f'stream: {stream.total / 1e9:.1f} GB', flush=True)
    with tarfile.open(fileobj=stream, mode='r|gz') as tar:
        for m in tar:
            if m.isfile() and m.name.lower().endswith(MIDI_EXT) and m.name not in skip:
                yield m.name, tar.extractfile(m).read(), stream.pos
            elif m.isfile() and m.size > 1e9:
                print(f'  passing {m.name} ({m.size / 1e9:.1f} GB, not MIDI)', flush=True)


def zip_members(path, prefix, skip, scratch):
    """MIDI files of a zip, then of the zips inside it (any depth; GigaMIDI's training zip holds three more), each
    unpacked to scratch first. Keys: '<inner zip name>/.../<member>' (the outer zip adds no prefix). macOS
    resource-fork copies (__MACOSX/, ._*) are skipped."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if '__MACOSX' not in n and not Path(n).name.startswith('._')]
        for n in names:
            key = f'{prefix}{n}'
            if n.lower().endswith(MIDI_EXT) and key not in skip:
                yield key, z.read(n), 0
        for n in names:
            if not n.lower().endswith('.zip'):
                continue
            dest = scratch / (prefix.replace('/', '__') + Path(n).name)
            if not dest.exists() or dest.stat().st_size != z.getinfo(n).file_size:
                print(f'  unpacking {prefix}{n} -> {dest}', flush=True)
                with z.open(n) as src, open(dest, 'wb') as dst:
                    shutil.copyfileobj(src, dst, 1 << 24)
            yield from zip_members(dest, f'{prefix}{Path(n).name}/', skip, scratch)


def archive_members(path, skip, scratch):
    """MIDI files of a folder, a .tar(.gz) or a .zip; zips inside a zip (GigaMIDI) are unpacked to scratch first."""
    path = Path(path)
    if path.is_dir():
        for p in sorted(path.rglob('*')):
            if p.suffix.lower() in MIDI_EXT and str(p) not in skip:
                yield str(p), p.read_bytes(), 0
        return
    if path.suffix == '.zip':
        Path(scratch).mkdir(parents=True, exist_ok=True)
        yield from zip_members(path, '', skip, Path(scratch))
        return
    with tarfile.open(path, 'r|*') as tar:
        for m in tar:
            if m.isfile() and m.name.lower().endswith(MIDI_EXT) and m.name not in skip:
                yield m.name, tar.extractfile(m).read(), 0


def zlib_members(store_dir, index, keep, skip):
    """MIDI files kept in a store's sources.zlib (v1_stream --keep-midi), in file order: the index rows whose md5 is
    in keep. Name = md5 (Galaxy paths are MIDIs/<a>/<b>/<c>/<md5>.mid)."""
    z = np.load(index)
    md5 = np.char.decode(z['md5'], 'ascii')
    sel = np.flatnonzero(np.isin(md5, np.array(sorted(keep))))
    sel = sel[np.argsort(z['off'][sel], kind='stable')]
    print(f'zlib: {len(sel):,} of {len(md5):,} indexed files in the keep list', flush=True)
    with open(Path(store_dir) / 'sources.zlib', 'rb') as f:
        for i in sel:
            if md5[i] in skip:
                continue
            f.seek(int(z['off'][i]))
            yield md5[i], zlib.decompress(f.read(int(z['size'][i]))), 0


# ---------------------------------------------------------------- census

def census_loose(census_dir):
    """Sorted unique loose hashes (uint64) of every census manifest row."""
    out = []
    for p in sorted((Path(census_dir) / 'census' / 'manifests').glob('*.csv')):
        with open(p) as f:
            hs = [int(r['loose'], 16) for r in csv.DictReader(f) if r['loose']]
        out.append(np.array(hs, np.uint64))
        print(f'census {p.stem}: {len(hs):,} loose hashes', flush=True)
    return np.unique(np.concatenate(out))


def census_kept_md5(census_dir, source):
    with open(Path(census_dir) / 'census' / 'manifests' / f'{source}.csv') as f:
        return {r['md5'] for r in csv.DictReader(f) if r['status'] == 'kept'}


def contains(sorted_arr, values):
    i = np.searchsorted(sorted_arr, values)
    i = np.minimum(i, len(sorted_arr) - 1)
    return sorted_arr[i] == values


# ---------------------------------------------------------------- store

class Writer:
    """musicar_train's v1 store layout, appendable: data files are truncated to the last checkpoint on open."""

    def __init__(self, path, vocab_spec, config, settings):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        if (self.path / 'recovered_tail.csv').exists():
            sys.exit(f'{self.path} was stopped and its sources.zlib tail indexed in recovered_tail.csv (see STOPPED.md); '
                     'resuming would truncate that tail away')
        meta_path = self.path / 'meta.json'
        self.midi_size = json.loads(meta_path.read_text()).get('midi_bytes', 0) if meta_path.exists() else 0
        p = self.path / 'sources.zlib'
        p.touch()
        with open(p, 'r+b') as f:
            f.truncate(self.midi_size)
        self.midi = open(p, 'ab')
        if (self.path / 'offsets.npy').exists():
            self.offsets = np.load(self.path / 'offsets.npy').astype(np.int64).tolist()
            with open(self.path / 'files.csv') as f:
                self.rows = [tuple(r) for r in list(csv.reader(f))[1:]]
            self.n_sig = len(self.rows)
        else:
            self.offsets, self.rows, self.n_sig = [0], [], 0
        n = self.offsets[-1]
        self.files = {}
        for name, per_note in [('tokens.u16', 8), ('programs.u8', 1)] + [(f'{c}.u16', 2) for c in COLUMNS] + \
                [('signatures.u32', None)]:
            p = self.path / name
            p.touch()
            size = self.n_sig * 512 if per_note is None else n * per_note
            with open(p, 'r+b') as f:
                f.truncate(size)
            self.files[name] = open(p, 'ab')
        self.vocab_spec, self.config, self.settings = vocab_spec, config, settings

    def add(self, name, md5, v1, dur_pedal, hashes, signature):
        n = len(v1['tokens'])
        self.files['tokens.u16'].write(np.ascontiguousarray(v1['tokens'], np.uint16).tobytes())
        self.files['programs.u8'].write(np.ascontiguousarray(v1['programs'], np.uint8).tobytes())
        for c in COLUMNS[:-1]:
            self.files[f'{c}.u16'].write(np.ascontiguousarray(v1[c], np.uint16).tobytes())
        self.files['duration_pedal.u16'].write(np.ascontiguousarray(dur_pedal, np.uint16).tobytes())
        self.files['signatures.u32'].write(np.ascontiguousarray(signature, np.uint32).tobytes())
        self.offsets.append(self.offsets[-1] + n)
        self.rows.append((name, md5, n, int(v1['grid']), f"{v1['grid_share']:.3f}") + tuple(f'{h:016x}' for h in hashes))

    def add_midi(self, data):
        z = zlib.compress(data, 6)
        self.midi.write(z)
        off, self.midi_size = self.midi_size, self.midi_size + len(z)
        return off, len(z)

    def checkpoint(self, extra_meta):
        for f in [*self.files.values(), self.midi]:
            f.flush()
            os.fsync(f.fileno())
        np.save(self.path / 'offsets.npy.tmp.npy', np.array(self.offsets, np.int64))
        os.replace(self.path / 'offsets.npy.tmp.npy', self.path / 'offsets.npy')
        with open(self.path / 'files.csv.tmp', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['source', 'md5', 'notes', 'grid', 'grid_share', 'exact', 'loose', 'loose_t'])
            w.writerows(self.rows)
        os.replace(self.path / 'files.csv.tmp', self.path / 'files.csv')
        meta = dict(n_files=len(self.rows), n_notes=self.offsets[-1], programs=True, token_format='v1',
                    tokenizer='musicar_tok', columns=COLUMNS, vocab=self.vocab_spec, tokenizer_config=self.config,
                    pedal=False, absolute_time=self.config['absolute_time'],
                    time_resolution=self.config['time_resolution'], velocity_bins=self.config['velocity_bins'],
                    max_bin=self.config['max_delta_bin'], midi_bytes=self.midi_size, **self.settings, **extra_meta,
                    updated=time.strftime('%Y-%m-%d %H:%M:%S'))
        (self.path / 'meta.json.tmp').write_text(json.dumps(meta, indent=1))
        os.replace(self.path / 'meta.json.tmp', self.path / 'meta.json')


def vocab_with_duration_pedal(spec):
    spec = json.loads(json.dumps(spec))
    dur = next(a for a in spec['attributes'] if a['name'] == 'duration')
    spec['attributes'].append(dict(dur, name='duration_pedal',
                                   unit=dur['unit'] + '; note held to the sustain pedal release (pedal = extend)'))
    return spec


# ---------------------------------------------------------------- batch

def v0_rules(tok, prog):
    """None if the file passes, else the failed rule."""
    n = len(tok)
    if n < 64:
        return 'short'
    if (prog == 128).mean() >= 0.9:
        return 'drum_only'
    dt = tok[:, 3].astype(np.int64)
    onsets = np.cumsum(dt)
    seconds = max(float((onsets + tok[:, 2]).max()) * DT, 0.5)
    if n / seconds > 150 or float((dt[1:] > 0).sum()) / seconds > 40:
        return 'runaway'
    return None


def process(batch, state, args):
    names = [b[0] for b in batch]
    datas = [b[1] for b in batch]
    md5s = [hashlib.md5(d).hexdigest() for d in datas]
    v0 = musicar_tok.tokenize_v0_many(datas, multi=True, fallback=lambda d: None)
    ok = [i for i, r in enumerate(v0) if r is not None]
    rows = {i: dict(name=names[i], md5=md5s[i], status='broken') for i in range(len(batch))}
    if not ok:
        return list(rows.values())
    toks = [v0[i][0] for i in ok]
    progs = [v0[i][1] for i in ok]
    offs = np.concatenate([[0], np.cumsum([len(t) for t in toks])]).astype(np.int64)
    c = mt_census.store_census((np.concatenate(toks), np.concatenate(progs), offs), features=False)
    candidates = []
    for k, i in enumerate(ok):
        loose = int(c['loose'][k])
        r = rows[i]
        r.update(notes_v0=len(toks[k]), exact=f"{int(c['exact'][k]):016x}", loose=f'{loose:016x}',
                 loose_t=f"{int(c['loose_t'][k]):016x}")
        if state['keep_md5'] is not None:
            if md5s[i] not in state['keep_md5']:
                r['status'] = 'not_kept'
                continue
        elif state['census'] is not None and contains(state['census'], np.uint64(loose)):
            r['status'] = 'dup_census'
            continue
        if loose in state['seen']:
            r['status'] = 'dup_self'
            continue
        failed = v0_rules(toks[k], progs[k])
        if failed:
            r['status'] = failed
            continue
        state['seen'].add(loose)
        candidates.append((i, k))
    if args.keep_midi:
        for i in range(len(batch)):
            r = rows[i]
            if r['status'] in NO_MIDI or (r['status'] == 'broken' and md5s[i] in state['broken_md5']):
                continue
            if shutil.disk_usage(args.out).free < args.min_free_midi_gb * 1e9:
                state['midi_disk'] = state.get('midi_disk', 0) + 1
                continue
            if r['status'] == 'broken':
                state['broken_md5'].add(md5s[i])
            r['midi_offset'], r['midi_size'] = state['writer'].add_midi(datas[i])
    if not candidates:
        return list(rows.values())
    if shutil.disk_usage(args.out).free < (args.min_free_gb + state['reserve_gb']) * 1e9:
        for i, _ in candidates:
            rows[i]['status'] = 'not_stored_disk'
        return list(rows.values())
    sel = [datas[i] for i, _ in candidates]
    dry = state['tok_dry'].many(sel)
    ext = state['tok_ext'].many(sel)
    for (i, k), d, e in zip(candidates, dry, ext):
        r = rows[i]
        if d is None or e is None or len(e['tokens']) != len(d['tokens']):
            r['status'] = 'v1_failed'
            continue
        state['writer'].add(names[i], md5s[i], d, e['tokens'][:, 2],
                            (int(c['exact'][k]), int(c['loose'][k]), int(c['loose_t'][k])), c['signatures'][k])
        r.update(status='stored', notes_v1=len(d['tokens']), grid=int(d['grid']), grid_share=f"{d['grid_share']:.3f}",
                 pedal_share=f"{float(np.mean(d['pedal'])):.3f}")
    return list(rows.values())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['galaxy', 'archive', 'zlib'])
    p.add_argument('--index', default=None,
                   help="zlib: galaxy_minhash.py's per-file npz (md5, off, size; default <input>/../dedup/"
                        "galaxy_minhash_files.npz)")
    p.add_argument('--input', help='archive: a .zip (inner zips unpacked to --scratch), .tar(.gz) or a folder; '
                                   'zlib: a store dir with sources.zlib (galaxy_new)')
    p.add_argument('--out', required=True)
    p.add_argument('--census', default='/media/dmytro-hilei/40B0-A677/musicar/data/datasets/census')
    p.add_argument('--keep-source', default=None, help="archive: store only files this census source kept (by md5)")
    p.add_argument('--keep-list', default=None,
                   help="archive: store only files whose md5 is a line of this file (final_list.py's keep_<source>.txt)")
    p.add_argument('--scratch', default=None, help='archive: where inner zips are unpacked (default: <out>/_scratch)')
    p.add_argument('--batch', type=int, default=1024)
    p.add_argument('--min-free-gb', type=float, default=15,
                   help='stop writing tokens below this much free space, plus the reserve for MIDI still to come')
    p.add_argument('--keep-midi', action=argparse.BooleanOptionalAction, default=None,
                   help='keep the MIDI of every non-duplicate file in sources.zlib (default: on for galaxy)')
    p.add_argument('--min-free-midi-gb', type=float, default=3, help='stop keeping MIDI below this much free space')
    p.add_argument('--checkpoint-min', type=float, default=5)
    p.add_argument('--limit', type=int, default=0, help='stop after N MIDI files (tests)')
    args = p.parse_args()
    if args.keep_midi is None:
        args.keep_midi = args.mode == 'galaxy'
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok_dry = musicar_tok.Tokenizer(pedal='none', grid='midi')         # every column (locked vocab defaults)
    tok_ext = musicar_tok.Tokenizer(pedal='extend', attributes=[])     # pedal-extended durations only
    settings = dict(source=args.mode if args.mode == 'galaxy' else str(args.input), keep_source=args.keep_source,
                    duplicates='census loose hash + loose hash within the run' if args.mode == 'galaxy'
                    else f'md5 in {args.keep_list}' if args.keep_list else f'census {args.keep_source} kept files (md5)',
                    rules='>= 64 notes, not drum-only, <= 150 notes/s, <= 40 onsets/s (v0 tokens)',
                    grid="midi: beat / bar / tempo / meter always from the file; the loader sets them to unknown "
                         "where files.csv grid_share < its threshold (0.8 = the old auto rule)",
                    keep_midi=bool(args.keep_midi))
    writer = Writer(out, vocab_with_duration_pedal(tok_dry.vocab.spec), tok_dry.config, settings)
    done_path = out / 'done.txt'
    done = set(done_path.read_text().splitlines()) if done_path.exists() else set()
    seen = {int(r[6], 16) for r in writer.rows}
    state = dict(tok_dry=tok_dry, tok_ext=tok_ext, writer=writer, seen=seen, census=None, keep_md5=None,
                 broken_md5=set(), reserve_gb=0.0)
    if args.keep_list:
        state['keep_md5'] = set(Path(args.keep_list).read_text().split())
        print(f'{args.keep_list}: {len(state["keep_md5"]):,} files to keep', flush=True)
    elif args.keep_source:
        state['keep_md5'] = census_kept_md5(args.census, args.keep_source)
        print(f'census {args.keep_source}: {len(state["keep_md5"]):,} kept files', flush=True)
    else:
        state['census'] = census_loose(args.census)
        print(f'census: {len(state["census"]):,} distinct loose hashes', flush=True)
    print(f'resuming: {len(done):,} done, {len(writer.rows):,} stored, {writer.offsets[-1]:,} notes' if done
          else 'starting', flush=True)

    info = {}
    if args.mode == 'galaxy':
        members = galaxy_members(done, info)
    elif args.mode == 'zlib':
        if not args.keep_list:
            sys.exit('zlib mode needs --keep-list')
        members = zlib_members(args.input, args.index or Path(args.input).parent / 'dedup' / 'galaxy_minhash_files.npz',
                               state['keep_md5'], done)
    else:
        members = archive_members(args.input, done, args.scratch or out / '_scratch')
    new_manifest = not (out / 'manifest.csv').exists()
    pending_rows, pending_done = [], []
    counts, t0, last_cp, n_seen, pos = {}, time.time(), time.time(), 0, 0
    first_pos, midi_at_start = None, writer.midi_size

    def reserve_gb():
        """Disk to keep free for the MIDI still to come: the rest of the stream x (MIDI kept per stream byte so far)
        x 1.25 + 2 GB; before 2 GB of MIDI stream, 1 kept byte per stream byte."""
        if not args.keep_midi or not info.get('total') or first_pos is None:
            return 0.0
        read = pos - first_pos
        rate = (writer.midi_size - midi_at_start) / read if read > 2e9 else 1.0
        return max(info['total'] - pos, 0) * rate * 1.25 / 1e9 + 2

    def checkpoint():
        writer.checkpoint(dict(counts=counts))
        nonlocal new_manifest
        with open(out / 'manifest.csv', 'a', newline='') as f:
            w = csv.DictWriter(f, MANIFEST)
            if new_manifest:
                w.writeheader()
                new_manifest = False
            w.writerows(pending_rows)
        with open(done_path, 'a') as f:
            f.write(''.join(n + '\n' for n in pending_done))
        pending_rows.clear()
        pending_done.clear()

    batch = []
    for name, data, pos in members:
        if first_pos is None:
            first_pos = pos
        batch.append((name, data))
        n_seen += 1
        if len(batch) >= args.batch or (args.limit and n_seen >= args.limit):
            state['reserve_gb'] = reserve_gb()
            for r in process(batch, state, args):
                counts[r['status']] = counts.get(r['status'], 0) + 1
                pending_rows.append(r)
            pending_done.extend(b[0] for b in batch)
            batch = []
            el = time.time() - t0
            print(f"{time.strftime('%H:%M')} {n_seen:,} MIDI files, {pos / 1e9:.1f} GB read ({pos / 1e6 / max(el, 1):.1f} "
                  f"MB/s), stored {counts.get('stored', 0):,} files / {writer.offsets[-1] / 1e6:.0f} M notes, "
                  f"MIDI kept {writer.midi_size / 1e9:.1f} GB, free {shutil.disk_usage(out).free / 1e9:.0f} GB "
                  f"(reserve {state['reserve_gb']:.0f}) | "
                  + ', '.join(f'{k} {v:,}' for k, v in sorted(counts.items())), flush=True)
            if time.time() - last_cp > args.checkpoint_min * 60:
                checkpoint()
                last_cp = time.time()
            if args.limit and n_seen >= args.limit:
                break
    if batch:
        for r in process(batch, state, args):
            counts[r['status']] = counts.get(r['status'], 0) + 1
            pending_rows.append(r)
        pending_done.extend(b[0] for b in batch)
    checkpoint()
    if state.get('midi_disk'):
        print(f"MIDI not kept for {state['midi_disk']:,} files (disk below {args.min_free_midi_gb} GB)", flush=True)
    (out / 'FINISHED').write_text(time.strftime('%Y-%m-%d %H:%M:%S') + '\n' + json.dumps(counts) + '\n')
    print(f'finished: {json.dumps(counts)}; store {len(writer.rows):,} files, {writer.offsets[-1]:,} notes', flush=True)


if __name__ == '__main__':
    main()
