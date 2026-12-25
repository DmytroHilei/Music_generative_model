"""The table sweep's data folder (v1 stores with their grid columns and files.csv, tables, labels, captions, eval prompts)
through a private Hugging Face dataset repo, with a size + sha256 manifest. cloud/sync/data.py moves only the v0 store files
and the long run's label tables, so the sweep has its own repo.

    laptop:   python tools/table_sweep/hub_data.py upload --dir data/sweep      # resumable (upload_large_folder)
    instance: python tools/table_sweep/hub_data.py download --dir data/sweep    # then verify (sha256 of every file)
              python tools/table_sweep/hub_data.py verify --dir data/sweep [--quick]

Repo: <hf user>/music-sweep (or --repo / $SWEEP_DATA_REPO), private. Left out: the MIDI copies (sources.zlib), the builders'
progress files (done.txt, manifest.csv) and any _scratch folder.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'cloud' / 'sync'))
import hub  # noqa: E402

SKIP_NAMES = {'sources.zlib', 'done.txt', 'manifest.csv', 'missing.txt', 'MANIFEST_TMP'}
MANIFEST = 'manifest.json'


def local_files(root):
    """{repo path: file} of everything that travels."""
    out = {}
    for p in sorted(Path(root).rglob('*')):
        rel = p.relative_to(root)
        if p.is_file() and p.name not in SKIP_NAMES and p.name != MANIFEST and '_scratch' not in rel.parts \
                and not any(x.startswith('.') for x in rel.parts):
            out[str(rel)] = p
    return out


def repo_name(hf, name):
    name = name or os.environ.get('SWEEP_DATA_REPO') or 'music-sweep'
    return name if '/' in name else f'{hub.hf_user(hf)}/{name}'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['upload', 'download', 'verify', 'manifest'])
    p.add_argument('--dir', default='data/sweep')
    p.add_argument('--repo', default=None)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--quick', action='store_true', help='verify: sizes only')
    a = p.parse_args(argv)
    root = Path(a.dir)
    if a.command in ('manifest', 'upload'):
        files = local_files(root)
        manifest = hub.build_manifest(root, [], extra=files, workers=a.workers)
        (root / MANIFEST).write_text(json.dumps(manifest, indent=0, sort_keys=True))
        print(f'{root / MANIFEST}: {len(manifest)} files, {sum(m["size"] for m in manifest.values()) / 1e9:.2f} GB', flush=True)
        if a.command == 'manifest':
            return
        hf = hub.api()
        repo = repo_name(hf, a.repo)
        hf.create_repo(repo, repo_type='dataset', private=True, exist_ok=True)
        assert hf.repo_info(repo, repo_type='dataset').private, f'{repo} is not private'
        ignore = [f'**/{n}' for n in SKIP_NAMES] + [n for n in SKIP_NAMES] + ['**/_scratch/**', '**/.*', MANIFEST]
        hf.upload_large_folder(repo_id=repo, folder_path=str(root), repo_type='dataset', ignore_patterns=ignore,
                               num_workers=a.workers)
        hf.upload_file(path_or_fileobj=str(root / MANIFEST), path_in_repo=MANIFEST, repo_id=repo, repo_type='dataset',
                       commit_message='manifest')
        print(f'uploaded to {repo}', flush=True)
        return
    if a.command == 'download':
        from huggingface_hub import snapshot_download
        hf = hub.api()
        repo = repo_name(hf, a.repo)
        snapshot_download(repo, repo_type='dataset', local_dir=str(root), max_workers=a.workers)
    manifest = json.loads((root / MANIFEST).read_text())
    problems = hub.verify(root, manifest, workers=a.workers, full=not a.quick)
    for x in problems[:20]:
        print(x)
    print(f'{len(manifest) - len(problems)} of {len(manifest)} files OK' + (' (sizes only)' if a.quick else ''), flush=True)
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
