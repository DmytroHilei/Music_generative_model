# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Checkpoint sync between the rented GPU and the Hugging Face Hub (two private model repos used alternately).

  instance: python cloud/sync/ckpt.py loop --run long_450m      # cloud/run/launch.sh starts this next to training
            python cloud/sync/ckpt.py push --run long_450m      # one push now (cloud/run/stop.sh does this)
  laptop /  python cloud/sync/ckpt.py pull --run long_450m      # newest checkpoint -> checkpoints/long_450m/
  new host:                                                #   (then cloud/run/launch.sh resumes from it)
            python cloud/sync/ckpt.py status --run long_450m    # what is on the Hub
  instance: python cloud/sync/ckpt.py results --run aug --post-run-dir results/aug_sweep --auto-stop
                                                           # a folder -> <user>/aug-results, then stop (aug_all.sh)
            python cloud/sync/ckpt.py weights --repo musicar-L  # released weights -> checkpoints/musicar-L/

A push uploads ckpt.pt (full resumable state), model_bf16.pt (best val weights, if any), run.env (the machine/budget
settings), the training log tail and state.json (iteration, time) in ONE commit to whichever of the two repos holds the
older checkpoint, after deleting and re-creating that repo: one complete checkpoint is always on the Hub and storage
never grows past two. ckpt.pt is hard-linked into a snapshot folder first, so a new save during the upload can't
mix two versions.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hub  # noqa: E402

PUSH_FILES = ('ckpt.pt', 'model_bf16.pt', 'run.env', 'train_tail.log', 'state.json')


def log(msg):
    print(f'[ckpt {time.strftime("%F %T")}] {msg}', flush=True)


def remote_state(hf, repo):
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(repo, 'state.json', force_download=True)
        return json.loads(Path(path).read_text())
    except Exception:
        return None  # repo missing or incomplete (no state.json = never finished a push)


def ckpt_iter(path):
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True)['iter_num']


def push(args):
    hf = hub.api()
    out = Path(args.out_dir)
    ckpt = out / 'ckpt.pt'
    if not ckpt.exists():
        log(f'nothing to push: {ckpt} does not exist yet')
        return None
    snap = out / '.push_snapshot'
    shutil.rmtree(snap, ignore_errors=True)
    snap.mkdir()
    os.link(ckpt, snap / 'ckpt.pt')  # same inode: a later os.replace of ckpt.pt leaves this copy intact
    if (out / 'model_bf16.pt').exists():
        os.link(out / 'model_bf16.pt', snap / 'model_bf16.pt')
    if (out / 'run.env').exists():
        shutil.copy(out / 'run.env', snap / 'run.env')
    if args.log and Path(args.log).exists():
        with open(args.log, 'rb') as f:
            f.seek(max(0, Path(args.log).stat().st_size - 5_000_000))
            (snap / 'train_tail.log').write_bytes(f.read())
    it = ckpt_iter(snap / 'ckpt.pt')
    state = {'iter': it, 'time': time.time(), 'utc': time.strftime('%F %T', time.gmtime()),
             'size_gb': round((snap / 'ckpt.pt').stat().st_size / 1e9, 2), 'done': (out / 'DONE').exists()}
    (snap / 'state.json').write_text(json.dumps(state))

    repos = hub.ckpt_repos(hf, args.run)
    states = {r: remote_state(hf, r) for r in repos}
    newest = max((s['iter'] for s in states.values() if s), default=-1)
    if it <= newest and not args.force:
        log(f'Hub already has iter {newest} (local {it}): skipped')
        shutil.rmtree(snap)
        return newest
    # overwrite the repo with the older (or no) checkpoint; the other one stays intact meanwhile
    target = min(repos, key=lambda r: states[r]['iter'] if states[r] else -1)
    t0 = time.time()
    hf.delete_repo(target, missing_ok=True)
    hf.create_repo(target, private=True, exist_ok=True)
    hf.upload_folder(repo_id=target, folder_path=str(snap), commit_message=f'iter {it}')
    check = remote_state(hf, target)
    if not check or check['iter'] != it:
        raise RuntimeError(f'push to {target} not confirmed (state.json: {check})')
    shutil.rmtree(snap)
    log(f'pushed iter {it} ({state["size_gb"]} GB) to {target} in {time.time() - t0:.0f} s')
    return it


def pull(args):
    from huggingface_hub import hf_hub_download, list_repo_files
    hf = hub.api()
    repos = hub.ckpt_repos(hf, args.run)
    states = {r: remote_state(hf, r) for r in repos}
    found = {r: s for r, s in states.items() if s}
    if not found:
        raise SystemExit(f'no checkpoint on the Hub for run {args.run} ({", ".join(repos)})')
    repo = max(found, key=lambda r: found[r]['iter'])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    local = out / 'ckpt.pt'
    if local.exists() and ckpt_iter(local) >= found[repo]['iter'] and not args.force:
        log(f'local {local} is already at iter {ckpt_iter(local)} (Hub {found[repo]["iter"]}): nothing to do')
        return
    files = [f for f in list_repo_files(repo) if f in PUSH_FILES]
    log(f'pulling iter {found[repo]["iter"]} from {repo}: {", ".join(files)}')
    for f in files:
        tmp = hf_hub_download(repo, f, local_dir=out / '.pull')
        os.replace(tmp, out / f)  # whole files only: a broken download never replaces a good local file
    shutil.rmtree(out / '.pull', ignore_errors=True)
    log(f'pulled into {out}')


def status(args):
    hf = hub.api()
    for repo in hub.ckpt_repos(hf, args.run):
        print(repo, remote_state(hf, repo) or '(none)')


def training_alive(pid_file):
    try:
        pid = int(Path(pid_file).read_text())
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def loop(args):
    """Push a newer ckpt.pt every --every-min minutes while training runs; final push when it ends; optional stop."""
    out = Path(args.out_dir)
    last_pushed_mtime = 0.0
    log(f'sync loop: every {args.every_min} min, watching {out / "ckpt.pt"} (wrapper pid file {args.pid_file})')
    while True:
        alive = training_alive(args.pid_file)
        ckpt = out / 'ckpt.pt'
        due = ckpt.exists() and ckpt.stat().st_mtime > last_pushed_mtime
        if due:
            mtime = ckpt.stat().st_mtime
            for attempt in range(3):
                try:
                    push(args)
                    last_pushed_mtime = mtime
                    break
                except Exception as e:  # network or Hub hiccup: retry, then try again next round
                    log(f'push failed ({type(e).__name__}: {e}); retry {attempt + 1}/3 in 60 s')
                    time.sleep(60)
        if not alive:
            pending = ckpt.exists() and ckpt.stat().st_mtime > last_pushed_mtime
            log('training wrapper has exited' + (' (DONE)' if (out / 'DONE').exists() else ' (not DONE)')
                + (', LAST CHECKPOINT NOT ON THE HUB: run `python cloud/sync/ckpt.py push`' if pending else ''))
            if (out / 'DONE').exists() and not pending and args.post_run:
                post_run(args)
            if args.auto_stop and (out / 'DONE').exists() and not pending:
                stop_instance()
            return
        for _ in range(args.every_min * 6):  # wake every 10 s to notice the end of training quickly
            if not training_alive(args.pid_file):
                break
            time.sleep(10)


def post_run(args):
    """After the final push of a finished run: run --post-run (e.g. the settings sweep) with a time limit, then upload
    its --post-run-dir to the private repo <user>/<run>-results. Failures are logged; the instance still stops after."""
    log(f'post-run: {args.post_run} (limit {args.post_run_limit_min} min)')
    try:
        r = subprocess.run(args.post_run, shell=True, cwd=hub.ROOT, timeout=60 * args.post_run_limit_min)
        log(f'post-run exited with {r.returncode}')
    except subprocess.TimeoutExpired:
        log('post-run hit its time limit (its results so far are still uploaded)')
    except Exception as e:
        log(f'post-run failed: {type(e).__name__}: {e}')
    results = Path(args.post_run_dir)
    if not results.exists():
        log(f'post-run: no {results} to upload')
        return
    upload_results(args.run, results, 'post-run results')


def upload_results(run, folder, message):
    """folder -> the private model repo <user>/<run>-results, 3 attempts."""
    for attempt in range(3):
        try:
            hf = hub.api()
            repo = f'{hub.hf_user(hf)}/{run}-results'
            hf.create_repo(repo, private=True, exist_ok=True)
            hf.upload_folder(repo_id=repo, folder_path=str(folder), commit_message=message)
            log(f'{message} uploaded to {repo}')
            return
        except Exception as e:
            log(f'results upload failed ({type(e).__name__}: {e}); retry {attempt + 1}/3 in 60 s')
            time.sleep(60)


def results(args):
    """A run outside the checkpoint loop (cloud/campaigns/aug/aug_all.sh): --post-run-dir -> <user>/<run>-results, then with
    --auto-stop the instance stops."""
    folder = Path(args.post_run_dir or '')
    if args.post_run_dir and folder.is_dir():
        upload_results(args.run, folder, 'results')
    else:
        log(f'results: no folder {args.post_run_dir} to upload')
    if args.auto_stop:
        stop_instance()


def weights(args):
    """Released weights: --repo <name>[,<name>] (<hf user>/<name>, or a full repo id) -> checkpoints/<name>/
    model_bf16.pt + config.json, each checked against the sha256 the Hub keeps for it (setup_instance.sh WEIGHTS)."""
    import hashlib
    from huggingface_hub import hf_hub_download
    hf = hub.api()
    for name in args.repo.split(','):
        repo = name if '/' in name else f'{hub.hf_user(hf)}/{name}'
        out = hub.ROOT / 'checkpoints' / repo.split('/')[-1]
        for info in hf.get_paths_info(repo, ['model_bf16.pt', 'config.json'], expand=True):
            path = Path(hf_hub_download(repo, info.path, local_dir=out))
            if info.lfs is not None:
                h = hashlib.sha256()
                with open(path, 'rb') as f:
                    for chunk in iter(lambda: f.read(1 << 24), b''):
                        h.update(chunk)
                if h.hexdigest() != info.lfs.sha256:
                    raise SystemExit(f'{path}: sha256 does not match {repo}/{info.path}; delete it and run again')
            log(f'{repo}/{info.path} -> {path} ({path.stat().st_size / 1e6:.0f} MB, verified)')


def stop_instance():
    """vast.ai: stop (not destroy) this instance after the final push, so idle GPU time isn't billed. Needs the
    CONTAINER_ID / CONTAINER_API_KEY variables vast.ai sets inside instances; elsewhere it only logs."""
    cid, key = os.environ.get('CONTAINER_ID'), os.environ.get('CONTAINER_API_KEY')
    if (hub.ROOT / 'logs' / 'HOLD_STOP').exists():
        log('auto-stop: logs/HOLD_STOP exists, leaving the instance running')
        return
    if not (cid and key):
        log('auto-stop: not on vast.ai (no CONTAINER_ID / CONTAINER_API_KEY), leaving the machine running')
        return
    vastai = shutil.which('vastai') or str(Path(sys.executable).parent / 'vastai')
    log(f'auto-stop: stopping vast.ai instance {cid}')
    subprocess.run([vastai, 'stop', 'instance', cid, '--api-key', key], check=False)


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('command', choices=['push', 'pull', 'loop', 'status', 'results', 'weights'])
    p.add_argument('--run', default='long_450m')
    p.add_argument('--repo', default='musicar-L', help='weights: released model repo(s), <user>/<name> or full ids')
    p.add_argument('--out-dir', default=None, help='default checkpoints/<run>')
    p.add_argument('--log', default=None, help='training log whose tail is pushed (default logs/<run>.log)')
    p.add_argument('--pid-file', default=None, help='loop: wrapper pid file (default logs/<run>.wrapper.pid)')
    p.add_argument('--every-min', type=int, default=60)
    p.add_argument('--auto-stop', action='store_true', help='loop / results: stop the vast.ai instance at the end')
    p.add_argument('--force', action='store_true')
    p.add_argument('--post-run', default=None, help='loop: shell command run after the final push of a finished run '
                   '(before the auto-stop), e.g. the settings sweep')
    p.add_argument('--post-run-dir', default=None, help='loop / results: folder uploaded to <user>/<run>-results')
    p.add_argument('--post-run-limit-min', type=float, default=75)
    args = p.parse_args()
    args.out_dir = args.out_dir or str(hub.ROOT / 'checkpoints' / args.run)
    args.log = args.log or str(hub.ROOT / 'logs' / f'{args.run}.log')
    args.pid_file = args.pid_file or str(hub.ROOT / 'logs' / f'{args.run}.wrapper.pid')
    {'push': push, 'pull': pull, 'loop': loop, 'status': status, 'results': results,
     'weights': weights}[args.command](args)


if __name__ == '__main__':
    main()
