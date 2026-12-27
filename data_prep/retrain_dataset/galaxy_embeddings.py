# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Galaxy midisimx embeddings, kept only for our non-duplicate Galaxy files (the v1 galaxy_new store).

    cd ~/pythonProjects/MusicAutoregresiveModel
    .venv/bin/python data_prep/census/galaxy_embeddings.py \
        --store /media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1/galaxy_new --out /media/dmytro-hilei/40B0-A677/musicar/data/datasets/v1/galaxy_emb

Source: projectlosangeles/Galaxy-MIDI-Dataset, bin/galaxy_midi_dataset_15591559_clean_midis_embeddings_1_2_1_2_weighted
_cc_by_nc_sa.bin (49.9 GB; the same file as Embeddings/ inside the tar). Layout = midisimx/memmap.py save_paired_memmap:
64 KiB header starting with uint64 [N, max_len, D]; names (N, max_len) UTF-32 (uint32 code points, '<U{max_len}');
embeddings (N, D) float32, row-major. midisimx = 768-d masked-LM encoder trained on Discover Piano, 3072-token window,
mean pool with pitch and chord tokens weighted 2 ("1_2_1_2_weighted"). Only Galaxy's 15.6M "clean" files have one.

Keep set: md5 of every galaxy_new manifest row with status stored / not_stored_disk, plus recovered_tail.csv.
Duplicates of the census (dup_census / dup_self) are dropped: a copy of them is already elsewhere.

Phase 1: names (2 GB) -> src_names.npy (S32 per source row), keep.npy (source row indices, ascending), md5.npy (S32
         per kept row). Phase 2: the embeddings section streamed with HTTP Range (reconnects at the same byte), kept
         rows written as float16 to emb_f16.bin (K, D) in source order. Resumable: progress.json holds the source row
         reached and the kept rows written; a rerun truncates emb_f16.bin to that and continues.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

REPO = 'projectlosangeles/Galaxy-MIDI-Dataset'
FILE = 'bin/galaxy_midi_dataset_15591559_clean_midis_embeddings_1_2_1_2_weighted_cc_by_nc_sa.bin'
HEADER = 65536
BLOCK_ROWS = 8192                      # rows per write / progress step (25 MB of float32 at D = 768)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


class RangeReader:
    """Reads bytes [start, end) of a URL in order; after a network error it reopens at the current byte."""

    def __init__(self, url, headers, start, end, retries=60):
        import requests
        self.requests, self.url, self.headers, self.retries = requests, url, headers, retries
        self.pos, self.end = start, end
        self.it, self.buf = None, bytearray()
        self.t0, self.p0, self.last_log = time.time(), start, time.time()
        self._open()

    def _open(self):
        h = dict(self.headers, Range=f'bytes={self.pos}-{self.end - 1}')
        r = self.requests.get(self.url, headers=h, stream=True, timeout=60)
        r.raise_for_status()
        if r.status_code != 206:
            raise RuntimeError(f'server ignored Range (status {r.status_code})')
        self.it = r.iter_content(1 << 20)

    def read_exact(self, n):
        while len(self.buf) < n:
            for attempt in range(self.retries):
                try:
                    chunk = next(self.it, None)
                    if chunk is None and self.pos < self.end:
                        raise ConnectionError(f'stream ended early at byte {self.pos:,}')
                    break
                except Exception as e:  # noqa: BLE001 -- dropped connection: reopen at the same byte
                    wait = min(300, 10 * (attempt + 1))
                    log(f'network: {type(e).__name__}: {str(e)[:120]}; reconnecting at byte {self.pos:,} in {wait} s')
                    time.sleep(wait)
                    try:
                        self._open()
                    except Exception as e2:  # noqa: BLE001
                        log(f'reconnect failed: {type(e2).__name__}: {str(e2)[:120]}')
            else:
                raise RuntimeError('network: too many reconnects')
            if chunk is None:
                break
            self.buf += chunk
            self.pos += len(chunk)
            if time.time() - self.last_log > 300:
                self.last_log = time.time()
                log(f'download at byte {self.pos / 1e9:.2f} / {self.end / 1e9:.2f} GB '
                    f'({(self.pos - self.p0) / 1e6 / (time.time() - self.t0):.1f} MB/s)')
        if len(self.buf) < n:
            raise RuntimeError(f'short read: wanted {n}, have {len(self.buf)}')
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out


def keep_md5s(store):
    import pandas as pd
    t = time.time()
    keep = []
    for chunk in pd.read_csv(os.path.join(store, 'manifest.csv'), usecols=['md5', 'status'], dtype=str,
                             chunksize=2_000_000):
        keep.append(chunk.loc[chunk.status.isin(['stored', 'not_stored_disk']), 'md5'].to_numpy())
    tail = os.path.join(store, 'recovered_tail.csv')
    if os.path.exists(tail):
        keep.append(pd.read_csv(tail, usecols=['md5'], dtype=str).md5.to_numpy())
    k = np.unique(np.concatenate(keep).astype('S32'))
    log(f'keep set: {len(k):,} md5s from the store ({time.time() - t:.0f} s)')
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--store', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    from huggingface_hub import get_token, hf_hub_url
    url = hf_hub_url(REPO, FILE, repo_type='dataset')
    token = get_token()
    headers = {'Authorization': f'Bearer {token}'} if token else {}

    hdr = np.frombuffer(RangeReader(url, headers, 0, 24).read_exact(24), np.uint64)
    N, L, D = (int(x) for x in hdr)
    names_bytes = N * L * 4
    emb_start = HEADER + names_bytes
    total = emb_start + N * D * 4
    log(f'header: N={N:,} max_len={L} D={D}; names {names_bytes / 1e9:.2f} GB, embeddings from byte {emb_start:,}, '
        f'file {total:,} bytes')

    # ---- phase 1: names and the keep mask
    p_names, p_keep, p_md5 = (os.path.join(args.out, f) for f in ('src_names.npy', 'keep.npy', 'md5.npy'))
    if not os.path.exists(p_keep):
        if os.path.exists(p_names):
            names = np.load(p_names)
        else:
            log('phase 1: downloading names')
            rr = RangeReader(url, headers, HEADER, emb_start)
            parts = []
            for i in range(0, N, 1 << 20):
                m = min(1 << 20, N - i)
                raw = np.frombuffer(rr.read_exact(m * L * 4), np.uint32).reshape(m, L)
                parts.append(raw.view(f'<U{L}').reshape(m))
            names = np.char.lower(np.concatenate(parts).astype('S32'))    # names are bare md5 hex strings
            np.save(p_names + '.tmp.npy', names)
            os.replace(p_names + '.tmp.npy', p_names)
        log(f'names: first {names[:3].tolist()}')
        bad = np.char.str_len(names) != 32
        if bad.any():
            log(f'WARNING: {int(bad.sum()):,} names are not 32-char md5s, e.g. {names[bad][:3].tolist()}')
        k = keep_md5s(args.store)
        mask = np.isin(names, k)
        rows = np.nonzero(mask)[0].astype(np.int64)
        np.save(p_md5, names[rows])
        np.save(p_keep + '.tmp.npy', rows)
        os.replace(p_keep + '.tmp.npy', p_keep)
        log(f'kept rows: {len(rows):,} of {N:,} embeddings; {len(k) - len(rows):,} of our {len(k):,} files have none')
    rows = np.load(p_keep)
    K = len(rows)

    # ---- phase 2: embeddings
    p_emb, p_prog = os.path.join(args.out, 'emb_f16.bin'), os.path.join(args.out, 'progress.json')
    prog = json.load(open(p_prog)) if os.path.exists(p_prog) else {'src_row': 0, 'kept': 0}
    if prog['src_row'] >= N:
        log('already complete')
        return
    with open(p_emb, 'ab'):
        pass
    with open(p_emb, 'r+b') as f:
        f.truncate(prog['kept'] * D * 2)
    log(f"phase 2: from source row {prog['src_row']:,} (kept {prog['kept']:,} / {K:,}), "
        f"{(N - prog['src_row']) * D * 4 / 1e9:.1f} GB to read")
    rr = RangeReader(url, headers, emb_start + prog['src_row'] * D * 4, total)
    t_save = time.time()
    with open(p_emb, 'ab') as f:
        r0, kept = prog['src_row'], prog['kept']
        while r0 < N:
            m = min(BLOCK_ROWS, N - r0)
            blk = np.frombuffer(rr.read_exact(m * D * 4), np.float32).reshape(m, D)
            lo, hi = np.searchsorted(rows, [r0, r0 + m])
            sel = blk[rows[lo:hi] - r0]
            if not np.isfinite(sel).all() or (np.abs(sel) > 6e4).any():
                raise RuntimeError(f'non-finite or fp16-overflowing values near source row {r0:,}')
            f.write(sel.astype(np.float16).tobytes())
            r0, kept = r0 + m, kept + (hi - lo)
            if time.time() - t_save > 30 or r0 >= N:
                f.flush()
                os.fsync(f.fileno())
                with open(p_prog + '.tmp', 'w') as g:
                    json.dump({'src_row': r0, 'kept': int(kept)}, g)
                os.replace(p_prog + '.tmp', p_prog)
                t_save = time.time()
    assert kept == K, (kept, K)
    json.dump({'source': f'{REPO}/{FILE}', 'N_source': N, 'D': D, 'kept': K, 'dtype': 'float16',
               'files': {'emb_f16.bin': '(kept, D) float16, rows in source order', 'md5.npy': 'S32 md5 per kept row',
                         'keep.npy': 'source row index per kept row', 'src_names.npy': 'S32 md5 per source row'},
               'keep_rule': 'galaxy_new manifest status stored / not_stored_disk + recovered_tail.csv',
               'finished': time.strftime('%Y-%m-%d %H:%M:%S')},
              open(os.path.join(args.out, 'meta.json'), 'w'), indent=1)
    log(f'done: {K:,} embeddings, {os.path.getsize(p_emb) / 1e9:.1f} GB')


if __name__ == '__main__':
    sys.exit(main())
