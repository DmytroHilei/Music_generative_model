# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Shared helpers for the cloud run: which token stores travel, repo names on the Hugging Face Hub, file hashing."""

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_secrets(path=ROOT / 'cloud' / 'secrets.env'):
    """KEY=value lines of cloud/secrets.env into the environment (already-set variables win)."""
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.strip().partition('=')
            if sep and key and value.strip() and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_secrets()

# token stores the long run reads (config/pretrain/long_450m.py): train mix + the three val sets, + the captioned val set
STORES = ['gigamidi_train', 'aria_train', 'discover_train',
          'gigamidi_clean_validation', 'aria_validation', 'discover_validation', 'gigamidi_heldout_validation']
STORE_FILES = ('meta.json', 'offsets.npy', 'tokens.u16', 'programs.u8')  # programs.u8 only in multi-instrument stores
MANIFEST = 'manifest.json'
# text-control side tables of those stores (musicar/text/captions.py StoreCaptions), in the repo as labels/<file> and
# captions/<file>; on the instance data/labels and data/captions link to data/cache/labels and data/cache/captions
LABEL_SUFFIXES = ('.jsonl', '.features.npz', '.pseudo.npz', '.pseudo.json')
CAPTION_SUFFIXES = ('.uk.fixed.jsonl',)


def api():
    from huggingface_hub import HfApi
    return HfApi()  # token from HF_TOKEN or `hf auth login`


def hf_user(hf):
    return hf.whoami()['name']


def data_repo(hf, name=None):
    """Private dataset repo with the token stores; MUSIC_DATA_REPO overrides (e.g. the rehearsal repo)."""
    name = name or os.environ.get('MUSIC_DATA_REPO') or 'music-stores'
    return name if '/' in name else f'{hf_user(hf)}/{name}'


def ckpt_repos(hf, run):
    """Two private model repos used alternately, so one complete checkpoint is always on the Hub and old versions
    never pile up (deleting a whole repo frees its storage at once; squashing history doesn't, reliably)."""
    user = hf_user(hf)
    return [f'{user}/{run}-ckpt-a', f'{user}/{run}-ckpt-b']


def sha256_file(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def store_files(cache_dir, stores):
    files = []
    for store in stores:
        d = Path(cache_dir) / store
        if not (d / 'meta.json').exists():
            raise SystemExit(f'{d}: missing or incomplete store (no meta.json)')
        files += [d / f for f in STORE_FILES if (d / f).exists()]
    return files


def label_files(labels_dir, captions_dir, stores):
    """{repo path: local file} of the label / caption tables the stores have (symlinks resolved). Locally they may sit
    in the sorted layout (musicar/data/paths.py); on the Hub they stay flat (labels/<file>, captions/<file>), the
    layout the instances read."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from musicar.data.paths import caption_file, label_file
    files = {}
    for store in stores:
        for suffix in LABEL_SUFFIXES:
            p = label_file(store, suffix, labels_dir)
            if p.exists():
                files[f'labels/{p.name}'] = p.resolve()
        for suffix in CAPTION_SUFFIXES:
            p = caption_file(store, suffix[1:-len('.jsonl')], captions_dir)
            if p.exists():
                files[f'captions/{p.name}'] = p.resolve()
    return files


def build_manifest(cache_dir, stores, extra=None, workers=8):
    """{relative path: {size, sha256}} of the stores' files under cache_dir plus extra {repo path: local file}; hashes
    are cached by (size, mtime) in cloud/.hash_cache.json."""
    cache_path = ROOT / 'cloud' / '.hash_cache.json'
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    files = [(str(p.relative_to(cache_dir)), p) for p in store_files(cache_dir, stores)] + list((extra or {}).items())

    def entry(item):
        rel, p = item
        st = p.stat()
        key = f'{p.resolve()}|{st.st_size}|{st.st_mtime_ns}'
        digest = cache.get(key) or sha256_file(p)
        return rel, key, st.st_size, digest

    manifest = {}
    with ThreadPoolExecutor(workers) as pool:
        for rel, key, size, digest in pool.map(entry, files):
            cache[key] = digest
            manifest[rel] = {'size': size, 'sha256': digest}
    cache_path.write_text(json.dumps(cache))
    return manifest


def verify(cache_dir, manifest, workers=8, full=True):
    """List of problems (empty = every file present with the right size and, with full=True, the right sha256)."""
    def check(item):
        rel, want = item
        p = Path(cache_dir) / rel
        if not p.exists():
            return f'missing {rel}'
        if p.stat().st_size != want['size']:
            return f'size {rel}: {p.stat().st_size} != {want["size"]}'
        if full and sha256_file(p) != want['sha256']:
            return f'sha256 mismatch {rel}'
        return None
    with ThreadPoolExecutor(workers) as pool:
        return [r for r in pool.map(check, manifest.items()) if r]
