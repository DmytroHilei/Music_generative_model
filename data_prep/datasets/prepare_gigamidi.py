"""
Tokenize GigaMIDI straight from its downloaded archive into token stores, without extracting anything to disk.

    python data_prep/datasets/prepare_gigamidi.py --zip ~/Downloads/Final_GigaMIDI_V2.0_Final.zip --name gigamidi
    python data_prep/datasets/prepare_gigamidi.py --zip ... --name gigamidi_probe --max-files 20000 \
        --splits validation                                                     # size probe

The archive (HF repo file Final_GigaMIDI_V2.0_Final.zip, content V1.1) holds three deflated inner zips
(training-80% / validation-10% / test-10%). Validation and test have drums-only/, no-drums/, all-instruments-with-drums/
folders; training nests one level deeper, with one more zip per category (drums-only.zip etc., up to 3.4 GB each).
An inner zip is compressed inside the outer one, so it can't be seeked cheaply: its central directory is read once,
then the inner zip is streamed forward once and every member is sliced out at its header offset. A nested category
zip is decompressed into memory whole (one at a time) and sliced the same way. Decompression and tokenization of the
MIDI files run in worker processes from memory.

Writes data/cache/<name>_{train,validation,test}/ with
    tokens.u16    (n_notes, 4) pitch, velocity, duration, delta_time -- same layout as the other stores
    programs.u8   (n_notes,)   GM program 0-127, 128 = drums (all tracks are kept, unlike the piano stores)
    offsets.npy, meta.json (written last: a store without meta.json is incomplete)
and data/datasets/gigamidi/<name>.csv with one row per file: md5 (the file name), split, category, n_notes, n_programs.
Notes of all tracks are merged and sorted by (onset, program, pitch); delta_time is onset-to-onset as usual.

Resumable: progress (files done per split) is checkpointed every --checkpoint files and the stores are truncated
back to the last checkpoint on restart. Uses GigaMIDI's own split. GigaMIDI is CC BY-NC 4.0: non-commercial research.
"""

import argparse
import csv
import io
import json
import os
import shutil
import struct
import zipfile
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from tqdm import tqdm

from musicar.data.loader import tokenize_tracks  # also imported from here by prepare_discover.py

SPLITS = {'training': 'train', 'validation': 'validation', 'test': 'test'}  # inner zip prefix -> store split
CATEGORIES = ('drums-only', 'no-drums', 'all-instruments-with-drums')
CSV_FIELDS = ['md5', 'split', 'category', 'n_notes', 'n_programs']
FAILED_FIELDS = ['md5', 'split', 'category', 'reason']


def parse_args():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--zip', required=True, help='the downloaded outer archive')
    parser.add_argument('--name', default='gigamidi')
    parser.add_argument('--cache-dir', default='data/cache')
    parser.add_argument('--work-dir', default='data/datasets/gigamidi', help='csv and progress file')
    parser.add_argument('--splits', default='validation,test,training', help='inner zips to process, in order')
    parser.add_argument('--categories', default=','.join(CATEGORIES))
    parser.add_argument('--max-files', type=int, default=None, help='per split (size probe)')
    parser.add_argument('--max-bytes', type=int, default=2_000_000, help='skip larger MIDI files (pathological)')
    parser.add_argument('--min-free-gb', type=float, default=1.0, help='stop at a checkpoint when free disk is lower')
    parser.add_argument('--checkpoint', type=int, default=20_000, help='files between checkpoints')
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    parser.add_argument('--fast-tokenizer', action='store_true',
                        help='use data_prep/census/fast_tokenize.py (C port, tested bit-identical to the loader tokenizers)')
    parser.add_argument('--failed-csv', action='store_true',
                        help='also write <work-dir>/<name>_failed.csv: md5, split, category, reason of every file not in '
                             'the store (unparsable/empty, or over --max-bytes), for the census manifests')
    return parser.parse_args()


TOKENIZE = {'tracks': tokenize_tracks}  # swapped by --fast-tokenizer before the pool forks


def work(item):
    key, method, raw = item
    try:
        data = zlib.decompress(raw, -15) if method == zipfile.ZIP_DEFLATED else raw
    except zlib.error:
        return key, None
    return key, TOKENIZE['tracks'](data)


def iter_inner(outer, member, infos):
    """Stream the deflated inner zip forward once; yield (info, compress_type, raw bytes) in header-offset order."""
    with outer.open(member) as f:
        pos = 0
        for info in infos:
            while pos < info.header_offset:  # forward skip = read-through; never seek backwards
                pos += len(f.read(min(1 << 24, info.header_offset - pos)))
            header = f.read(30)
            if header[:4] != b'PK\x03\x04':
                raise ValueError(f'bad local header for {info.filename}')
            name_len, extra_len = struct.unpack('<HH', header[26:30])
            f.read(name_len + extra_len)
            raw = f.read(info.compress_size)
            pos = info.header_offset + 30 + name_len + extra_len + info.compress_size
            yield info, info.compress_type, raw


OVERSIZED = []  # (filename, size) of the .mid members skipped for --max-bytes, for --failed-csv


def midi_infos(infos, max_bytes, categories=None):
    """The .mid members (of the wanted categories, if given) in header-offset order, i.e. archive order."""
    mids = [i for i in infos if i.filename.lower().endswith('.mid') and not i.filename.startswith('__MACOSX')
            and (categories is None or i.filename.split('/')[1] in categories)]
    OVERSIZED.extend((i.filename, i.file_size) for i in mids if i.file_size > max_bytes)
    return sorted((i for i in mids if i.file_size <= max_bytes), key=lambda i: i.header_offset)


def iter_split(outer, member, categories, max_bytes):
    """Yield (category, info, compress_type, raw bytes) of every MIDI file of one split, in a fixed order.
    Flat split: <split>/<category>/*.mid. Nested split: <split>/<category>.zip, each decompressed into memory."""
    with outer.open(member) as f:
        infos = zipfile.ZipFile(f).infolist()
    nested = sorted((i for i in infos if i.filename.endswith('.zip') and not i.filename.startswith('__MACOSX')
                     and Path(i.filename).stem in categories), key=lambda i: i.header_offset)
    if not nested:
        for info, method, raw in iter_inner(outer, member, midi_infos(infos, max_bytes, categories)):
            yield info.filename.split('/')[1], info, method, raw
        return
    for cat_info, method, raw in iter_inner(outer, member, nested):
        category = Path(cat_info.filename).stem
        print(f'  {category}: decompressing {cat_info.file_size / 1e9:.1f} GB into memory ...', flush=True)
        data = zlib.decompress(raw, -15) if method == zipfile.ZIP_DEFLATED else raw
        del raw
        view = memoryview(data)
        for info in midi_infos(zipfile.ZipFile(io.BytesIO(data)).infolist(), max_bytes):
            o = info.header_offset
            if data[o:o + 4] != b'PK\x03\x04':
                raise ValueError(f'bad local header for {info.filename}')
            name_len, extra_len = struct.unpack('<HH', data[o + 26:o + 30])
            o += 30 + name_len + extra_len
            yield category, info, info.compress_type, bytes(view[o:o + info.compress_size])
        del view, data


class ResumableStore:
    """tokens.u16 + programs.u8 + offsets.npy, checkpointed so a crash loses one checkpoint interval at most."""

    def __init__(self, path, resume):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / 'meta.json').unlink(missing_ok=True)  # incomplete until close()
        self.offsets = np.load(self.path / 'offsets.npy').tolist() if resume else [0]
        n = self.offsets[-1]
        self.tokens = open(self.path / 'tokens.u16', 'a+b')
        self.programs = open(self.path / 'programs.u8', 'a+b')
        self.tokens.truncate(n * 4 * 2)  # drop anything written after the last checkpoint
        self.programs.truncate(n)

    def add(self, tokens, programs):
        self.tokens.write(tokens.tobytes())
        self.programs.write(programs.tobytes())
        self.offsets.append(self.offsets[-1] + len(tokens))

    def checkpoint(self):
        self.tokens.flush()
        self.programs.flush()
        np.save(self.path / 'offsets.npy', np.array(self.offsets, dtype=np.int64))

    def close(self, n_failed):
        self.checkpoint()
        self.tokens.close()
        self.programs.close()
        meta = dict(n_files=len(self.offsets) - 1, n_notes=self.offsets[-1], programs=True, n_empty_or_failed=n_failed)
        (self.path / 'meta.json').write_text(json.dumps(meta))
        return meta


def main():
    args = parse_args()
    if args.fast_tokenizer:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'census'))
        from fast_tokenize import fast_tokenize_tracks
        TOKENIZE['tracks'] = fast_tokenize_tracks
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    progress_path = work_dir / f'{args.name}_progress.json'
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    csv_path = work_dir / f'{args.name}.csv'
    failed_path = work_dir / f'{args.name}_failed.csv'
    if not progress:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, fieldnames=CSV_FIELDS).writeheader()
        if args.failed_csv:
            with open(failed_path, 'w', newline='', encoding='utf-8') as f:
                csv.DictWriter(f, fieldnames=FAILED_FIELDS).writeheader()
    categories = set(args.categories.split(','))

    outer = zipfile.ZipFile(os.path.expanduser(args.zip))
    members = {p: m for p in SPLITS for m in outer.namelist()
               if m.endswith('.zip') and not m.startswith('__MACOSX') and Path(m).name.startswith(p)}

    with Pool(args.workers) as pool:
        for prefix in args.splits.split(','):
            split = SPLITS[prefix]
            state = progress.get(split, {'files': 0, 'failed': 0, 'done': False})
            if state['done']:
                continue
            print(f'{split}: reading the central directory of {members[prefix]} ...', flush=True)
            # (category, filename) per file index k, filled as the archive is streamed
            names = []
            # files per split, for the progress bar and the size projection (nested splits aren't listed up front)
            expected = {'train': 1_709_000}.get(split, 213_600)
            if args.max_files:
                expected = min(expected, args.max_files)
            store = ResumableStore(Path(args.cache_dir) / f'{args.name}_{split}', resume=state['files'] > 0)
            start = state['files']
            pbar = tqdm(desc=split, unit='file', total=expected, initial=start, smoothing=0.05)
            rows, failed_rows = [], []
            OVERSIZED.clear()

            def save():
                store.checkpoint()
                with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                    csv.DictWriter(f, fieldnames=CSV_FIELDS).writerows(rows)
                rows.clear()
                if args.failed_csv:
                    with open(failed_path, 'a', newline='', encoding='utf-8') as f:
                        csv.DictWriter(f, fieldnames=FAILED_FIELDS).writerows(failed_rows)
                    failed_rows.clear()
                progress[split] = state
                progress_path.write_text(json.dumps(progress, indent=1))

            def items():
                for k, (category, info, m, raw) in enumerate(
                        iter_split(outer, members[prefix], categories, args.max_bytes)):
                    if args.max_files is not None and k >= args.max_files:
                        return
                    names.append((category, info.filename))
                    if k >= start:
                        yield k, m, raw

            for k, result in pool.imap(work, items(), chunksize=64):  # imap keeps archive order
                category, filename = names[k]
                if result is None:
                    state['failed'] += 1
                    failed_rows.append(dict(md5=Path(filename).stem, split=split, category=category, reason='parse'))
                else:
                    store.add(*result)
                    rows.append(dict(md5=Path(filename).stem, split=split, category=category,
                                     n_notes=len(result[0]), n_programs=len(np.unique(result[1]))))
                state['files'] = k + 1
                pbar.update(1)
                if state['files'] % args.checkpoint == 0:
                    save()
                    notes = store.offsets[-1]
                    pbar.set_postfix(notes=f'{notes / 1e6:.0f}M', per_file=f'{notes / (len(store.offsets) - 1):.0f}',
                                     proj_gb=f'{notes * 9 / 1e9 * expected / state["files"]:.1f}')
                    if shutil.disk_usage(work_dir).free / 1e9 < args.min_free_gb:
                        print(f'\nSTOP: less than {args.min_free_gb} GB free; rerun to resume', flush=True)
                        return
            pbar.close()
            state['done'] = True
            # oversized members are listed per split when the central directory is read (all of them, also on resume)
            failed_rows.extend(dict(md5=Path(n).stem, split=split, category=n.split('/')[1] if '/' in n else '',
                                    reason=f'oversized:{size}') for n, size in OVERSIZED)
            save()
            meta = store.close(state['failed'])
            print(f"{split}: {meta['n_files']:,} files, {meta['n_notes']:,} notes, {state['failed']} failed "
                  f"-> {store.path}", flush=True)
    print(f'metadata: {csv_path}')


if __name__ == '__main__':
    main()
