# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Move the token stores between the laptop and the rented GPU through a private Hugging Face dataset repo.

  laptop:   python cloud/sync/data.py upload       # once, before renting: hashes, then a resumable upload (~41 GB)
  instance: python cloud/sync/data.py download     # cloud/setup/setup_instance.sh runs this and then `verify`
            python cloud/sync/data.py verify       # every file present, right size, right sha256
  --stores on download / verify: only those stores (+ the label / caption tables), e.g. the ones a run reads
  upload --stores X --merge: add or refresh store X and its own label / caption tables alone, the rest of the
            manifest as it is on the Hub (e.g. gigamidi_replay_train for tools/sweeps/aug_sweep.py)

The repo holds data/cache/<store>/... for the stores in cloud/sync/hub.py, their label / caption tables (labels/,
captions/ from --labels-dir / --captions-dir; on the instance data/labels and data/captions link to them) plus
manifest.json (size + sha256 per file). A store that is no longer on the laptop keeps its entries from the manifest
already on the Hub, so the tables can be re-uploaded without the 41 GB of notes.
The upload goes through a temporary staging folder of symlinks, so nothing is copied. One commit per store;
a re-run skips stores already on the Hub with the right file sizes, and the Xet backend deduplicates chunks it
already has, so an interrupted 17 GB file doesn't start from zero. manifest.json goes last.
"""

import argparse
import atexit
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hub  # noqa: E402


def upload(args):
    hf = hub.api()
    repo = hub.data_repo(hf, args.repo)
    stores = args.stores.split(',')
    local = [s for s in stores if (Path(args.cache_dir) / s / 'meta.json').exists()]
    remote_manifest = {}
    if len(local) < len(stores) or args.merge:
        from huggingface_hub import hf_hub_download
        remote_manifest = json.loads(Path(hf_hub_download(repo, hub.MANIFEST, repo_type='dataset')).read_text())
    if args.merge:  # only these stores and their own label / caption tables; every other entry stays as on the Hub
        if set(stores) - set(local):
            raise SystemExit(f'--merge: {sorted(set(stores) - set(local))} not in {args.cache_dir}')
        tables = hub.label_files(args.labels_dir, args.captions_dir, stores)
        kept = {rel: e for rel, e in remote_manifest.items()
                if rel.split('/')[0] not in set(stores) and rel not in tables}
    else:
        kept = {rel: e for rel, e in remote_manifest.items() if rel.split('/')[0] in set(stores) - set(local)}
        for store in set(stores) - set(local):
            if not any(rel.split('/')[0] == store for rel in kept):
                raise SystemExit(f'{store}: not in {args.cache_dir} and not on {repo}')
            print(f'{store}: not local, entries kept from the Hub manifest', flush=True)
        tables = hub.label_files(args.labels_dir, args.captions_dir, stores)
    print(f'hashing {len(local)} stores in {args.cache_dir} + {len(tables)} label tables (cached after the first run) ...',
          flush=True)
    manifest = {**kept, **hub.build_manifest(args.cache_dir, local, extra=tables)}
    if args.merge:
        lost = sorted(rel for rel in remote_manifest if rel not in manifest)
        assert not lost, f'--merge would drop manifest entries: {lost[:5]}'
        print(f'--merge: {len(kept)} entries kept from the Hub manifest, {len(manifest) - len(kept)} from '
              f'{", ".join(stores)}', flush=True)
    total = sum(e['size'] for e in manifest.values())
    print(f'{len(manifest)} files, {total / 1e9:.1f} GB -> {repo} (private dataset)', flush=True)

    if args.staging:  # a kept folder (resumes reuse its links); default: a temporary one, removed at exit
        staging = Path(args.staging)
        staging.mkdir(parents=True, exist_ok=True)
    else:
        staging = Path(tempfile.mkdtemp(prefix='musicar_hf_upload_'))
        atexit.register(shutil.rmtree, staging, True)
    for rel in manifest:
        if rel in kept:
            continue
        link = staging / rel
        link.parent.mkdir(parents=True, exist_ok=True)
        target = tables[rel] if rel in tables else (Path(args.cache_dir) / rel).resolve()
        if link.is_symlink() and link.resolve() == target:
            continue
        link.unlink(missing_ok=True)
        link.symlink_to(target)
    (staging / hub.MANIFEST).write_text(json.dumps(manifest, indent=1))
    (hub.ROOT / 'logs').mkdir(exist_ok=True)  # for the dashboard (tools/status.py hf_upload_row)
    (hub.ROOT / 'logs' / 'hf_upload_manifest.json').write_text(json.dumps(manifest, indent=1))

    hf.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)

    def remote_sizes():
        return {f.path: f.size for f in hf.list_repo_tree(repo, repo_type='dataset', recursive=True)
                if getattr(f, 'size', None) is not None}

    for store in stores + ([] if args.merge else ['labels', 'captions']):
        files = {rel: e for rel, e in manifest.items() if rel.split('/')[0] == store}
        remote = remote_sizes()
        if all(remote.get(rel) == e['size'] for rel, e in files.items()):
            print(f'{store}: already on the Hub', flush=True)
            continue
        size = sum(e['size'] for e in files.values()) / 1e9
        for attempt in range(1, 4):
            print(f'{store}: uploading {size:.1f} GB (attempt {attempt})', flush=True)
            try:
                hf.upload_folder(repo_id=repo, repo_type='dataset', folder_path=str(staging / store),
                                 path_in_repo=store, commit_message=f'{store}')
                break
            except Exception as e:  # network hiccup: retry (Xet resends only missing chunks)
                print(f'  failed: {type(e).__name__}: {str(e)[:200]}', flush=True)
                if attempt == 3:
                    raise SystemExit(f'{store}: upload failed 3 times; re-run the same command to continue')
    if args.merge:  # the stores' own tables one by one (the labels/ folder holds every other store's tables too)
        for rel, path in tables.items():
            if remote_manifest.get(rel, {}).get('sha256') == manifest[rel]['sha256']:
                print(f'{rel}: already on the Hub', flush=True)
                continue
            print(f'{rel}: uploading {manifest[rel]["size"] / 1e6:.1f} MB', flush=True)
            hf.upload_file(path_or_fileobj=str(path), path_in_repo=rel, repo_id=repo, repo_type='dataset',
                           commit_message=rel)
    hf.upload_file(path_or_fileobj=str(staging / hub.MANIFEST), path_in_repo=hub.MANIFEST, repo_id=repo,
                   repo_type='dataset', commit_message='manifest')
    remote = remote_sizes()
    bad = [rel for rel, e in manifest.items() if remote.get(rel) != e['size']]
    if bad or hub.MANIFEST not in remote:
        raise SystemExit(f'upload incomplete: {len(bad)} files missing or wrong size, e.g. {bad[:3]}; re-run')
    print(f'upload verified: all {len(manifest)} files on {repo}')


def selected(manifest, stores):
    """The manifest entries of these stores and of the label / caption tables."""
    keep = set(stores) | {'labels', 'captions'}
    return {rel: e for rel, e in manifest.items() if rel.split('/')[0] in keep}


def download(args):
    from huggingface_hub import snapshot_download
    hf = hub.api()
    repo = hub.data_repo(hf, args.repo)
    stores = args.stores.split(',')
    print(f'downloading {repo} -> {args.cache_dir} ({", ".join(stores)})', flush=True)
    patterns = [f'{s}/*' for s in stores] + ['labels/*', 'captions/*', hub.MANIFEST]
    snapshot_download(repo, repo_type='dataset', local_dir=args.cache_dir, max_workers=args.workers,
                      allow_patterns=patterns)
    link_tables(args.cache_dir)
    print('download done')


def link_tables(cache_dir):
    """data/labels -> <cache>/labels and data/captions -> <cache>/captions (the paths train.py / StoreCaptions read)."""
    for name in ('labels', 'captions'):
        target, link = (Path(cache_dir) / name).resolve(), hub.ROOT / 'data' / name
        if not target.is_dir():
            continue
        if link.is_symlink() and link.resolve() == target:
            continue
        if link.exists() or link.is_symlink():
            print(f'note: {link} exists and is not a link to {target}: left as it is')
            continue
        link.symlink_to(target)
        print(f'{link} -> {target}')


def verify(args):
    manifest_path = Path(args.cache_dir) / hub.MANIFEST
    if not manifest_path.exists():
        raise SystemExit(f'{manifest_path} missing: run `python cloud/sync/data.py download` first')
    manifest = selected(json.loads(manifest_path.read_text()), args.stores.split(','))
    problems = hub.verify(args.cache_dir, manifest, workers=args.workers, full=not args.quick)
    total = sum(e['size'] for e in manifest.values())
    if problems:
        print('\n'.join(problems[:20]))
        raise SystemExit(f'data verification FAILED: {len(problems)} problems')
    print(f'data verified: {len(manifest)} files, {total / 1e9:.1f} GB' + (' (sizes only)' if args.quick else ''))
    link_tables(args.cache_dir)
    free = shutil.disk_usage(args.cache_dir).free / 1e9
    print(f'free disk after the data: {free:.0f} GB')


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('command', choices=['upload', 'download', 'verify'])
    p.add_argument('--cache-dir', default=str(hub.ROOT / 'data' / 'cache'))
    p.add_argument('--repo', default=None, help='dataset repo (default <hf user>/music-stores or $MUSIC_DATA_REPO)')
    p.add_argument('--stores', default=','.join(hub.STORES))
    p.add_argument('--labels-dir', default=str(hub.ROOT / 'data' / 'labels'), help='upload: label tables')
    p.add_argument('--captions-dir', default=str(hub.ROOT / 'data' / 'captions'), help='upload: Ukrainian caption tables')
    p.add_argument('--staging', default=None, help='upload: folder for the links (default: a temporary one)')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--quick', action='store_true', help='verify: sizes only, no sha256')
    p.add_argument('--merge', action='store_true', help='upload: only the --stores given (all local) and their own '
                   'label / caption tables; every other manifest entry stays as on the Hub')
    args = p.parse_args()
    {'upload': upload, 'download': download, 'verify': verify}[args.command](args)


if __name__ == '__main__':
    main()
