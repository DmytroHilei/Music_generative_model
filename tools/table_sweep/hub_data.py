"""The table sweep's data folder (v1 stores with their grid columns and files.csv, tables, labels, captions, eval prompts)
through a private Hugging Face dataset repo, with a size + sha256 manifest. cloud/sync/data.py moves only the v0 store files
and the long run's label tables, so the sweep has its own repo.

    laptop:   python tools/table_sweep/hub_data.py upload --dir data/sweep      # one commit per store / folder; a re-run skips those there
    instance: python tools/table_sweep/hub_data.py download --dir data/sweep    # then verify (sha256 of every file)
              python tools/table_sweep/hub_data.py verify --dir data/sweep [--quick]

Repo: <hf user>/music-sweep (or --repo / $SWEEP_DATA_REPO), private. Left out: the MIDI copies (sources.zlib), the builders'
progress files (done.txt, manifest.csv), duration_pedal.u16 (not read here) and any _scratch folder.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'cloud' / 'sync'))
import hub  # noqa: E402

# duration_pedal.u16: read only with --v1_duration=pedal, which the sweep doesn't use
SKIP_NAMES = {'sources.zlib', 'done.txt', 'manifest.csv', 'missing.txt', 'MANIFEST_TMP', 'duration_pedal.u16'}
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
        import tempfile
        staging = Path(tempfile.mkdtemp(prefix='sweep_upload_'))
        for rel, f in files.items():  # links to the files that travel, nothing copied
            (staging / rel).parent.mkdir(parents=True, exist_ok=True)
            (staging / rel).symlink_to(f.resolve())
        groups = {}  # one commit per store / top folder
        for rel in manifest:
            parts = rel.split('/')
            groups.setdefault('/'.join(parts[:2]) if parts[0] == 'stores' and len(parts) > 2 else parts[0], []).append(rel)
        for g, rels in sorted(groups.items()):
            remote = {f.path: f.size for f in hf.list_repo_tree(repo, repo_type='dataset', recursive=True)
                      if getattr(f, 'size', None) is not None}
            if all(remote.get(r) == manifest[r]['size'] for r in rels):
                print(f'{g}: already on the Hub', flush=True)
                continue
            size = sum(manifest[r]['size'] for r in rels) / 1e9
            for attempt in range(1, 4):
                print(f'{g}: uploading {size:.2f} GB (attempt {attempt})', flush=True)
                try:
                    hf.upload_folder(repo_id=repo, repo_type='dataset', folder_path=str(staging / g), path_in_repo=g,
                                     commit_message=g)
                    break
                except Exception as e:  # network hiccup: retry; a re-run of the command skips what is there
                    print(f'  failed: {type(e).__name__}: {getattr(e, "server_message", "")} {str(e)[:1500]}', flush=True)
                    time.sleep(60 * attempt)
                    if attempt == 3:
                        raise SystemExit(f'{g}: upload failed 3 times; run the same command again to continue')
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
