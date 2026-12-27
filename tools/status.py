# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Live dashboard of everything running in this project: training runs, data jobs, GPU, disk.

    .venv/bin/python tools/status.py            # refreshes every 5 s, Ctrl+C to quit
    .venv/bin/python tools/status.py --once     # print once
    .venv/bin/python tools/status.py --web 8765 # no terminal view: serve it as a web page (phone on the same network:
                                                # http://<laptop ip>:8765/?t=<token>, the token is printed);
                                                # the project to-do list at /todo?t=<token> (tools/todo_web.py),
                                                # the CI reports at /ci/?t=<token> (tools/ci_web.py)
    tools/dashboard_service.sh install          # the same, always on: systemd user service on 127.0.0.1, fixed token,
                                                # https://<machine>.<tailnet>.ts.net through tailscale serve

Everything is read from files (logs/*.log, data/) and nvidia-smi, so it never touches
the running jobs. Long section runs (tools/sweeps/section_long.py, train.py in chunks) get their own table: the chunk
in progress and when it ends, the last evaluation, the probes after each chunk and the early stop.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from rich.console import Group
from rich.live import Live
from rich.panel import Panel
from rich.progress_bar import ProgressBar
from rich.table import Table
from rich.text import Text

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as tools/status.py: the repo root for musicar
from musicar.jobstatus import read_jobs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / 'logs'
COOKIE = 'musicar_t'  # web page: the access token as a cookie (set by any ?t=<token> request)

# training runs in the order they execute: (label, log file, params)
RUNS = [
    ('ab-indep', 'ab_indep.log', '6M'),
    ('ab-cascade-v2', 'ab_cascade_v2.log', '6M'),
    ('ladder-S', 'ladder_S.log', '6M'),
    ('ladder-M', 'ladder_M.log', '20M'),
    ('ladder-L', 'ladder_L.log', '42M'),
    ('ladder-XL', 'ladder_XL.log', '65M'),
    ('ladder-L-fp8', 'ladder_L_fp8.log', '42M fp8'),
    ('ladder-L-pitchhead', 'ladder_L_pitchhead.log', '43M'),
    ('ladder-L-moe8', 'ladder_L_moe8.log', '117M/42M'),
    ('iso-M', 'iso_M.log', '20M 400Mt'),
    ('iso-L', 'iso_L.log', '42M 194Mt'),
    ('iso-XL', 'iso_XL.log', '65M 125Mt'),
    ('ladder-L-lr3e-4', 'ladder_L_lr3e-4.log', '42M'),
    ('ladder-L-lr1e-3', 'ladder_L_lr1e-3.log', '42M'),
    ('ladder-L-muon', 'ladder_L_muon.log', '42M muon'),
    ('ladder-L-muon-lr1e-3', 'ladder_L_muon_lr1e-3.log', '42M muon'),
    ('iso-S-muon', 'iso_S_muon.log', '6M 1.33Bt'),
    ('iso-M-muon', 'iso_M_muon.log', '20M 400Mt'),
    ('iso-L-muon', 'iso_L_muon.log', '42M 194Mt'),
    ('big-107M', 'big_107M.log', '107M 2.33Bt'),
    ('pilot-mi grown (RoPE 2048, 129 prog)', 'pilot_mi_grown.log', '108M 197Mt'),
    ('pilot-mi scratch (RoPE 2048, 129 prog)', 'pilot_mi_scratch.log', '108M 197Mt'),
    ('pilot-mi grown (stretched wpe 2048, 129 prog)', 'pilot_mi_wpe.log', '108M 197Mt'),
    ('abl base (L, LayerNorm+GELU, lr 1e-3)', 'abl_base.log', '42M 98Mt'),
    ('abl newblock (RMSNorm+SwiGLU+QK-norm)', 'abl_newblock.log', '42M 98Mt'),
    ('abl newblock lr 2e-3', 'abl_newblock_lr2e-3.log', '42M 98Mt'),
    ('abl iso-M, old block (C=3.2e16)', 'abl_iso_M.log', '19M 209Mt'),
    ('abl iso-XL, old block (C=3.2e16)', 'abl_iso_XL.log', '16Lx640 54Mt'),
    ('abl iso-M, new block (C=3.2e16)', 'abl_iso_M_nb.log', '19M 209Mt'),
    ('abl iso-XL, new block (C=3.2e16)', 'abl_iso_XL_nb.log', '16Lx640 54Mt'),
    ('mix G .7 / A .3 (new block, lr 2e-3, 500 it)', 'abl_mix_g7a3.log', '42M 33Mt'),
    ('mix G .4 / A .3 / D .3', 'abl_mix_g4a3d3.log', '42M 33Mt'),
    ('mix G .25 / A .25 / D .5', 'abl_mix_g25a25d5.log', '42M 33Mt'),
    ('mix G .45 / A .1 / D .45', 'abl_mix_g45a1d45.log', '42M 33Mt'),
    ('crash-resume test (SIGKILL at ~4 min)', 'abl_resume_test.log', '42M 26Mt'),
    ('seed 2: base (old block)', 'abl_base_s2.log', '42M 98Mt'),
    ('seed 2: newblock', 'abl_newblock_s2.log', '42M 98Mt'),
    ('seed 3: base (old block)', 'abl_base_s3.log', '42M 98Mt'),
    ('seed 3: newblock', 'abl_newblock_s3.log', '42M 98Mt'),
    ('AdamW newblock seed 1337', 'abl_adamw_nb_s1337.log', '42M 98Mt'),
    ('AdamW newblock seed 2', 'abl_adamw_nb_s2.log', '42M 98Mt'),
    ('AdamW newblock seed 3', 'abl_adamw_nb_s3.log', '42M 98Mt'),
    ('abl iso-S, new block (C=3.2e16)', 'abl_iso_S_nb.log', '6Lx256 681Mt'),
    ('conditioning A/B: newblock + instruments + density', 'abl_cond.log', '42M 98Mt'),
]

TQDM = re.compile(r'Training:\s+(\d+)%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)<([\d:?]+),\s*([\d.?]+)(it/s|s/it)')
STEP = re.compile(r'step (\d+): train loss ([\d.na]+), val loss [\d.]+ \| (\S+) CE ([\d.]+) '
                  r'\(pit ([\d.]+) vel ([\d.]+) dur ([\d.]+) del ([\d.]+)\)(?: \| (?!prog |future )(\S+) CE ([\d.]+))?')


def tail_text(path, n_bytes=200_000):
    try:
        with open(path, 'rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n_bytes))
            return f.read().decode('utf-8', 'ignore').replace('\r', '\n')
    except FileNotFoundError:
        return None


def head_until(path, marker, chunk=1 << 20):
    """The start of a file up to the first marker (the whole file if it never appears)."""
    out = b''
    try:
        with open(path, 'rb') as f:
            while (block := f.read(chunk)):
                out += block
                if marker.encode() in out:
                    break
    except FileNotFoundError:
        return ''
    return out.decode('utf-8', 'ignore').split(marker)[0]


def running(pattern):
    """PID of the oldest process matching pattern (the top of its tree: a runner script, not its children), or None."""
    out = subprocess.run(['pgrep', '-o', '-f', pattern], capture_output=True, text=True).stdout.split()
    return out[0] if out else None


def running_text(pid, label='running'):
    """State cell of a live stage, with the PID to kill it by."""
    return Text(f'{label}\npid {pid}' if pid else label, style='bold yellow')


def active_train_logs():
    """{log name: (pid, log path, config)} of the live train.py runs. A run is live if a train.py process has its
    stdout on that log (works for --out_dir and config-file runs); pid is the main process, not a data worker."""
    pids = subprocess.run(['pgrep', '-f', 'python train.py'], capture_output=True, text=True).stdout.split()
    active = {}
    for pid in pids:
        try:
            with open(f'/proc/{pid}/stat') as f:
                ppid = f.read().rsplit(')', 1)[1].split()[1]
            if ppid in pids:  # a DataLoader worker shares the parent's stdout
                continue
            path = Path(os.readlink(f'/proc/{pid}/fd/1'))
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                args = f.read().decode().split('\0')
        except OSError:
            continue
        if not path.is_file():  # stdout on a terminal or pipe: no log to read
            continue
        config = next((Path(a).stem for a in args if a.startswith('config/')), '')
        active[path.name] = (pid, path, config)
    return active


SKIP_SETTINGS = {'out_dir', 'wandb_run_name', 'lr_decay_iters', 'eval_interval'}
SEC_LATE = re.compile(r'section gain [-+.\d]+ / none [-+.\d]+(?: / prev [-+.\d]+)?, late [-+.\d]+ / ([-+.\d]+)')


def run_settings(path):
    """The command-line overrides a train.py log printed ('Overriding: key = value'), e.g. 'section_mode=xattn
    section_lead=128', plus the latest late section gain vs none if the run logs one."""
    head = head_until(path, 'compiling the model')
    items = [f'{k}={v}' for k, v in re.findall(r'^Overriding: (\w+) = (.*)$', head, re.M) if k not in SKIP_SETTINGS]
    gains = SEC_LATE.findall(tail_text(path) or '')
    return ' '.join(items) + (f'\nsection gain late {gains[-1]}' if gains else '')


def training_table(done_keep=None):
    """All unfinished runs plus the last done_keep finished ones (None = all)."""
    t = Table(title='Training runs', expand=True, title_justify='left')
    for col, kw in [('run', {}), ('params', {'justify': 'right'}), ('state', {}), ('progress', {'ratio': 2}),
                    ('step', {'justify': 'right'}), ('speed', {'justify': 'right'}), ('ETA', {'justify': 'right'}),
                    ('main val CE', {'justify': 'right'}), ('2nd val CE', {'justify': 'right'}),
                    ('pit/vel/dur/dt', {'justify': 'right'})]:
        t.add_column(col, **kw)
    active = active_train_logs()
    # live runs not listed in RUNS are picked up from their process: label = log name, params = config file
    known = {log for _, log, _ in RUNS}
    runs = [(label, LOGS / log, params) for label, log, params in RUNS]
    # section-caption arms (tools/sweeps/section_sweep.py), live or finished, with their settings: train.py logs only
    # (not the probe / driver logs next to them); the chunked long runs have their own table (long_runs_view)
    logs = [p for p in (LOGS / 'sections').glob('*.log') if p.name != 'overnight.log']
    heads = {p: log_head(p) for p in logs}
    sections = sorted((p for p in logs if b'Overriding' in heads[p] and b'===== chunk ' not in heads[p]),
                      key=lambda p: p.stat().st_mtime)
    runs += [(f'sec {p.stem}', p, run_settings(p)) for p in sections]
    known |= {p.name for p in logs}
    runs += [(path.stem, path, run_settings(path) or config) for name, (_, path, config) in sorted(active.items())
             if name not in known]
    rows = []  # (finished?, cells)
    for label, path, params in runs:
        log = path.name
        text = tail_text(path)
        if not text or not text.strip():
            rows.append((False, (label, params, Text('queued', style='dim'), '', '', '', '', '', '', '')))
            continue
        bars = TQDM.findall(text)
        steps = STEP.findall(text)
        pct, cur, tot, _, eta, rate, unit = bars[-1] if bars else ('0', '0', '1', '', '?', '?', 'it/s')
        cur, tot = int(cur), int(tot)
        is_running = log in active
        done = steps and int(steps[-1][0]) >= tot - 1
        state = (Text('done', style='green') if done
                 else Text(f'running\npid {active[log][0]}', style='bold yellow') if is_running
                 else Text('stopped', style='red'))
        if 'Traceback' in text[-5000:] or 'out of memory' in text[-5000:]:
            state = Text('CRASHED', style='bold red')
        speed = f'{rate} {unit}' if bars else ''
        s = steps[-1] if steps else None
        # older logs print 'val CE' / 'val2 CE', newer ones the set's name (e.g. 'gigamidi_clean CE')
        named = lambda name, v: v if name in ('val', 'val2') else f'{v} {name}'
        val = named(s[2], s[3]) if s else ''
        aria = named(s[8], s[9]) if s and s[9] else ''
        heads = f'{s[4]}/{s[5]}/{s[6]}/{s[7]}' if s else ''
        prog = ProgressBar(total=tot, completed=tot if done else cur, width=None)
        rows.append((state.plain == 'done', (label, params, state, prog, f'{tot if done else cur}/{tot}',
                                             '' if done else speed, '' if done else eta, val, aria, heads)))
    finished = [i for i, (fin, _) in enumerate(rows) if fin]
    hidden = set(finished[:-done_keep] if done_keep else finished) if done_keep is not None else set()
    for i, (_, cells) in enumerate(rows):
        if i not in hidden:
            t.add_row(*cells)
    if hidden:
        t.caption = f'{len(hidden)} older finished runs hidden (tools/status.py --all shows them)'
    return t


GIGA_BAR = re.compile(r'^(\w+):\s+(\d+)%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)<([\d:?]+),\s*([\d.?]+)file/s'
                      r'(?:, notes=(\w+), per_file=\d+, proj_gb=([\d.]+))?', re.M)
GIGA_DONE = re.compile(r'^(\w+): ([\d,]+) files, ([\d,]+) notes, (\d+) failed', re.M)
DISC_BAR = re.compile(r'discover:\s+(\d+)%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)<([\d:?]+),\s*([\d.?]+)file/s'
                      r'(?:, kept=(\d+)%, notes=(\w+), proj_gb=([\d.]+))?')


def gigamidi_row(t):
    """data_prep/sources/prepare_gigamidi.py: splits finished (from the progress file) and the one being tokenized (from its
    log)."""
    progress_path = ROOT / 'data/datasets/gigamidi/gigamidi_progress.json'
    if not progress_path.exists():
        return
    done = [split for split, st in json.loads(progress_path.read_text()).items() if st.get('done')]
    is_running = running('data_prep/sources/prepare_gigamidi.py')
    text = tail_text(LOGS / 'prepare_gigamidi.log') or ''
    bars = GIGA_BAR.findall(text)
    stopped = 'STOP:' in text[-2000:]
    state = (running_text(is_running) if is_running else Text('stopped (disk)', style='red') if stopped
             else Text('done', style='green') if 'train' in done else Text('idle', style='dim'))
    detail = f"done: {', '.join(done) or '—'}"
    if bars and is_running:
        split, _, cur, tot, _, eta, rate, notes, proj = bars[-1]
        detail += f"; {split}: {rate} files/s, ETA {eta}" + (f", {notes} notes, ~{proj} GB projected" if proj else '')
        t.add_row('GigaMIDI tokenize', state, ProgressBar(total=int(tot), completed=int(cur)),
                  f'{split} {int(cur):,}/{int(tot):,}', detail)
        return
    finished = GIGA_DONE.findall(text)
    if finished:
        detail += '; ' + ', '.join(f'{sp} {nf} files / {int(nn.replace(",", "")) / 1e6:.0f}M notes'
                                   for sp, nf, nn, _ in finished)
    t.add_row('GigaMIDI tokenize', state, ProgressBar(total=3, completed=len(done)), f'{len(done)}/3 splits', detail)


def discover_row(t):
    """Discover MIDI: download (logs/download_discover.log) then data_prep/sources/prepare_discover.py
    (logs/prepare_discover.log)."""
    text = tail_text(LOGS / 'prepare_discover.log')
    if text is None:
        return
    tar = Path('/data/discover/Discover-MIDI-Dataset-CC-BY-NC-SA.tar.gz')
    is_running = running('data_prep/sources/prepare_discover.py')
    bars = DISC_BAR.findall(text)
    if 'prepare done' in text:
        done = re.findall(r'^(train|validation): ([\d,]+) files, ([\d,]+) notes', text, re.M)
        t.add_row('Discover tokenize+dedupe', Text('done', style='green'), ProgressBar(total=1, completed=1), '',
                  ', '.join(f'{sp} {nf} files / {int(nn.replace(",", "")) / 1e6:.0f}M notes' for sp, nf, nn in done))
    elif is_running and bars:
        pct, cur, tot, _, eta, rate, kept, notes, proj = bars[-1]
        t.add_row('Discover tokenize+dedupe', running_text(is_running),
                  ProgressBar(total=int(tot), completed=int(cur)), f'{int(cur):,}/{int(tot):,}',
                  f'{rate} files/s, ETA {eta}' + (f', kept {kept}%, {notes} notes, ~{proj} GB projected' if kept else ''))
    elif not tar.exists():
        partial = list(Path('/data/discover/.cache/huggingface/download').glob('*.incomplete'))
        size = max((p.stat().st_size for p in partial), default=0)
        hf_pid = running('hf download')
        t.add_row('Discover download', running_text(hf_pid) if hf_pid else Text('idle', style='dim'),
                  ProgressBar(total=29_378, completed=size // 1_000_000), f'{size / 1e9:.1f}/29.4 GB', '')
    else:
        t.add_row('Discover tokenize+dedupe', Text('waiting' if is_running else 'idle', style='dim'),
                  ProgressBar(total=1, completed=0), '', 'starting')


def hf_upload_row(t):
    """cloud/sync/data.py upload (logs/hf_upload.log): stores done of the manifest, GB, current store, final verification."""
    text = tail_text(LOGS / 'hf_upload.log', 1_000_000)
    manifest_path = LOGS / 'hf_upload_manifest.json'  # written by cloud/sync/data.py upload
    if text is None or not manifest_path.exists():
        return
    text = text.replace('\r', '\n')
    sizes = {}
    for rel, e in json.loads(manifest_path.read_text()).items():
        sizes[rel.split('/')[0]] = sizes.get(rel.split('/')[0], 0) + e['size']
    started = re.findall(r'^(\w+): uploading [\d.]+ GB \(attempt (\d+)\)', text, re.M)
    skipped = re.findall(r'^(\w+): already on the Hub', text, re.M)
    order = [s for s, _ in started]
    is_running = running('cloud/sync/data.py upload')
    verified = 'upload verified' in text
    # a started store is finished once a later store has started (or the whole upload verified)
    done = set(skipped) | set(order[:-1]) | (set(order) if verified else set())
    gb_done = sum(sizes.get(s, 0) for s in done) / 1e9
    gb_total = sum(sizes.values()) / 1e9
    failed = re.findall(r'failed: (\w+)', text)
    if verified:
        state, detail = Text('done', style='green'), re.search(r'upload verified.*', text).group(0)
    elif is_running:
        cur, attempt = started[-1] if started else ('hashing', '1')
        state = running_text(is_running)
        detail = f'now: {cur} ({sizes.get(cur, 0) / 1e9:.1f} GB, attempt {attempt})' + \
                 (f'; {len(failed)} failed attempts so far' if failed else '')
    else:
        state = Text('stopped', style='red')
        detail = (text.strip().splitlines() or [''])[-1][:120] + ' (re-run: python cloud/sync/data.py upload)'
    t.add_row('HF data upload', state, ProgressBar(total=round(gb_total * 10), completed=round(gb_done * 10)),
              f'{len(done)}/{len(sizes)} stores, {gb_done:.1f}/{gb_total:.1f} GB', detail)


def pipeline_table():
    t = Table(title='Data pipeline', expand=True, title_justify='left')
    for col in ('stage', 'state', 'progress', 'count', 'detail'):
        t.add_column(col, width=24 if col == 'progress' else None, ratio=1 if col == 'detail' else None)

    gigamidi_row(t)
    discover_row(t)
    hf_upload_row(t)
    t.caption = ('kill <pid> stops a stage; a runner script (.sh) with its children: kill -- -<pid>')
    return t


def fmt_secs(s):
    s = int(s)
    return f'{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}' if s >= 3600 else f'{s // 60}:{s % 60:02d}'


def jobs_table(keep=6):
    """generate.py / sample_sweep.py runs (logs/jobs/*.json): all live ones plus the most recent finished ones."""
    t = Table(title='Sampling jobs', expand=True, title_justify='left')
    for col, kw in [('job', {}), ('pid', {'justify': 'right'}), ('state', {}), ('progress', {'ratio': 2}),
                    ('notes', {'justify': 'right'}), ('speed', {'justify': 'right'}), ('ETA', {'justify': 'right'}),
                    ('detail / result', {'ratio': 2})]:
        t.add_column(col, **kw)
    jobs = read_jobs()
    alive = lambda j: Path(f"/proc/{j['pid']}").exists()
    live = [j for j in jobs if not j['finished'] and alive(j)]
    rest = [j for j in jobs if j not in live][-max(0, keep - len(live)):] if keep > len(live) else []
    for j in rest + live:
        elapsed = (j['updated'] if j['finished'] or not alive(j) else time.time()) - j['started']
        rate = j['done'] / elapsed if elapsed > 0 else 0
        if j['finished']:
            state = Text('done', style='green')
        elif alive(j):
            state = Text('running', style='bold yellow')
        else:
            state = Text('died', style='red')
        running_now = state.plain == 'running'
        eta = fmt_secs((j['total'] - j['done']) / rate) if running_now and rate > 0 else ''
        t.add_row(j['name'], str(j['pid']), state, ProgressBar(total=max(1, j['total']), completed=j['done']),
                  f"{j['done']}/{j['total']}", f'{rate:.1f}/s' if rate else '', eta,
                  j['result'] if j['finished'] else j['detail'])
    if not jobs:
        t.add_row('—', '', Text('none yet', style='dim'), '', '', '', '', 'generate.py / sample_sweep.py')
    return t


# long section runs (tools/sweeps/section_long.py): train.py in chunks, all appended to LONG_DIR/<name>.log, each after
# a '===== chunk <date>: <train.py args>' line; the probe after each chunk and the early stop in LONG_DIR/<name>.json
LONG_DIR = LOGS / 'sections'
LONG_DRIVER = ROOT / 'tools/sweeps/section_long.py'
# on the raw bytes, so offsets are byte offsets (progress bars hold multi-byte characters)
LONG_HEADER = re.compile(rb'^===== chunk (\d{4}-\d\d-\d\d \d\d:\d\d): ([^\r\n]*)', re.M)
LONG_EVAL = re.compile(rb'step \d+: train loss [^\r\n]*')
EVAL_HEAD = re.compile(r'step (\d+): train loss ([\d.na]+), val loss [\d.]+ \| (\S+) CE ([\d.]+)')
SEC_GAIN = re.compile(r'section gain ([-+.\d]+) / none ([-+.\d]+)(?: / prev [-+.\d]+)?, late ([-+.\d]+) / ([-+.\d]+)')
LONG_STARTUP = 90  # seconds from a chunk's header to its training loop (data, LaBSE, model): before its first step
_long_logs = {}  # log path -> what long_log_marks has read of it


def log_head(path, n_bytes=4096):
    try:
        with open(path, 'rb') as f:
            return f.read(n_bytes)
    except OSError:
        return b''


def read_bytes(path, start, end):
    with open(path, 'rb') as f:
        f.seek(start)
        return f.read(max(0, end - start))


def as_text(data):
    """Log bytes as text, progress-bar carriage returns as newlines."""
    return data.decode('utf-8', 'ignore').replace('\r', '\n')


def _last_marks(data, base):
    """The last chunk header (byte offset, date, args) and the last evaluation line (byte offset, line) in data, which
    starts at byte base of its file."""
    heads, evals = list(LONG_HEADER.finditer(data)), list(LONG_EVAL.finditer(data))
    return {'header': (base + heads[-1].start(), as_text(heads[-1].group(1)), as_text(heads[-1].group(2)))
            if heads else None,
            'eval': (base + evals[-1].start(), as_text(evals[-1].group(0))) if evals else None}


def long_log_marks(path, block=1 << 18, overlap=4096):
    """The last chunk header and the last evaluation line of a long-run log (see _last_marks), reading only what wasn't
    read before: the first call goes back from the end until it has both (about one chunk), later calls only read
    what was appended since."""
    size = path.stat().st_size
    marks = _long_logs.get(path)
    if marks is None or size < marks['size']:  # first look, or a new log under the same name
        marks = {'size': size, 'header': None, 'eval': None}
        end = size
        while end > 0 and not (marks['header'] and marks['eval']):
            start = max(0, end - block)
            for k, v in _last_marks(read_bytes(path, start, min(size, end + overlap)), start).items():
                marks[k] = marks[k] or v
            end = start
    elif size > marks['size']:
        lo = max(0, marks['size'] - overlap)
        for k, v in _last_marks(read_bytes(path, lo, size), lo).items():
            if v and (marks[k] is None or v[0] > marks[k][0]):
                marks[k] = v
        marks['size'] = size
    _long_logs[path] = marks
    return marks


def long_drivers():
    """{run name: (pid, command line)} of the running section_long.py drivers (--name, else the script's default)."""
    try:
        default = re.search(r"^NAME = '([^']+)'", LONG_DRIVER.read_text(encoding='utf-8'), re.M).group(1)
    except (OSError, AttributeError):
        default = ''
    out = {}
    for line in subprocess.run(['pgrep', '-af', 'tools/sweeps/section_long.py'], capture_output=True,
                               text=True).stdout.splitlines():
        pid, _, cmd = line.partition(' ')
        if 'python' not in (cmd.split() or [''])[0]:  # the shell that started it
            continue
        m = re.search(r'--name[= ](\S+)', cmd)
        out[m.group(1) if m else default] = (pid, cmd)
    return out


def long_stop_rule(cmd=''):
    """(iteration from which the early stop applies, min gain vs shuffled): the driver's arguments, else its defaults."""
    try:
        src = LONG_DRIVER.read_text(encoding='utf-8')
    except OSError:
        src = ''
    out = []
    for flag, cast in (('--stop-at', int), ('--min-gain', float)):
        m = re.search(rf'{flag}[= ](\S+)', cmd) or re.search(rf"'{flag}', type=\w+, default=([\d.]+)", src)
        out.append(cast(m.group(1)) if m else None)
    return out


def hms(s):
    """tqdm's '12:30' / '1:02:30' -> seconds."""
    secs = 0
    for part in s.split(':'):
        secs = secs * 60 + int(part)
    return secs


def long_run_row(name, active, drivers):
    """Cells of one long run (state, progress, chunk, last evaluation) and its probe table (None before the first
    probe)."""
    log, state_path = LONG_DIR / f'{name}.log', LONG_DIR / f'{name}.json'
    try:
        state = json.loads(state_path.read_text())
    except (OSError, ValueError):  # no probe yet (or the driver is writing it)
        state = {}
    probes, stopped = state.get('probes', []), state.get('stopped', '')
    marks = long_log_marks(log) if log.exists() else {'size': 0, 'header': None, 'eval': None}
    tail_at = max(0, marks['size'] - 200_000)
    data = read_bytes(log, tail_at, marks['size']) if log.exists() else b''
    header = marks['header']
    tail = as_text(data)
    chunk = as_text(data[header[0] - tail_at:]) if header and header[0] >= tail_at else tail  # this chunk's part
    bars, bars_now = TQDM.findall(tail), TQDM.findall(chunk)
    it, total = (int(bars[-1][1]), int(bars[-1][2])) if bars else (0, 0)
    saved = re.findall(r'saved resumable checkpoint at iter (\d+)', tail)
    if saved and not bars_now:  # between chunks: the next chunk starts at the saved iteration
        it = int(saved[-1])
    spi = None  # seconds per iteration in this chunk
    if bars_now and bars_now[-1][5] != '?':
        rate = float(bars_now[-1][5])
        spi = rate if bars_now[-1][6] == 's/it' else 1 / rate if rate else None

    pid = active.get(str(log))
    probe_pid = running(f'section_gain.py .*section_gain/{name}/latest')
    driver = drivers.get(name)
    if pid:
        st = running_text(pid, 'training')
        idle = time.time() - log.stat().st_mtime
        if idle > 300:
            st.append(f'\nlog idle {fmt_secs(idle)}', style='bold red')
    elif probe_pid:
        st = running_text(probe_pid, 'probing')
    elif 'Traceback' in chunk[-5000:] or 'out of memory' in chunk[-5000:]:
        st = Text('CRASHED', style='bold red')
    elif stopped:
        st = Text('early stop', style='bold red')
    elif total and it >= total:
        st = Text('done', style='green')
    elif driver:
        st = running_text(driver[0], 'driver')
    else:
        st = Text('paused', style='dim')

    args = header[2] if header else ''
    max_min = float(m.group(1)) if (m := re.search(r'--max_minutes=([\d.]+)', args)) else 0.0
    duty = float(m.group(1)) if (m := re.search(r'--gpu_duty=([\d.]+)', args)) else 1.0
    lines = []
    if header:
        lines.append(f'{"chunk" if pid else "last chunk"} from {header[1][11:]}' +
                     (f', {max_min:g} min' if max_min else '') + (f', GPU duty {duty:g}' if duty < 1 else ''))
    if pid and max_min and header:
        # the time limit counts from the training loop's start: the first step's elapsed time in this chunk, else the
        # header plus the usual startup
        loop_start = log.stat().st_mtime - hms(bars_now[-1][3]) if bars_now else \
            time.mktime(time.strptime(header[1], '%Y-%m-%d %H:%M')) + LONG_STARTUP
        end = loop_start + 60 * max_min
        left = max(0.0, end - time.time())
        lines.append(f'ends ~{time.strftime("%H:%M", time.localtime(end))} (in {fmt_secs(left)})')
        if spi:
            lines.append(f'≈ it {min(total, it + int(left / spi)):,} by then, then a probe')
    elif not pid and saved:
        lines.append(f'ckpt.pt at it {int(saved[-1]):,}')
    if spi and total and it < total:
        lines.append(f'{(total - it) * spi / 3600:.1f} h of training left at this speed')

    ev = marks['eval'][1] if marks['eval'] else ''
    m, g = EVAL_HEAD.search(ev), SEC_GAIN.search(ev)
    last_eval = (f'step {int(m.group(1)):,}: {m.group(3)} CE {m.group(4)}' if m else '') + \
        (f'\nsection gain {g.group(1)} / none {g.group(2)}\nlate {g.group(3)} / none {g.group(4)}' if g else '')
    cells = (name, st, ProgressBar(total=max(1, total), completed=min(it, total)),
             f'{it:,}/{total:,}\n{it / total:.0%}' if total else f'{it:,}/?', f'{spi:.2f} s/it' if spi else '',
             '\n'.join(lines), last_eval)

    if not probes and not stopped:
        return cells, None
    stop_at, min_gain = long_stop_rule(driver[1] if driver else '')
    p = Table(title=f'{name}: gain of the section captions on the first 32 notes after a section change of >= 2 '
                    'points (nats per note)' +
                    (f' · early stop if vs shuffled < {min_gain:g} from it {stop_at:,}' if None not in (stop_at, min_gain)
                     else ''), expand=True, title_justify='left')
    for col in ('weights @it', 'probed', 'vs shuffled', 'vs none', 'no-change vs none', 'all notes vs none',
                'excess CE'):
        p.add_column(col, justify='right')
    for r in probes:
        style = '' if None in (stop_at, min_gain) else 'green' if r['gain_shuffled'] >= min_gain else \
            'red' if r['iter'] >= stop_at else ''
        p.add_row(f"{r['iter']:,}", r['time'][5:], Text(f"{r['gain_shuffled']:+.4f}", style=style),
                  f"{r['gain_none']:+.4f}", f"{r['gain_none_nochange']:+.4f}", f"{r['all_none']:+.4f}",
                  f"{r['excess']:+.3f}")
    if stopped:
        p.caption, p.caption_style = f'stopped: {stopped} (section_long.py --force trains on)', 'bold red'
    return cells, p


def long_runs_view():
    """The long section runs: one row each (state, progress, the chunk in progress and its expected end, the last
    evaluation) and their probe tables; None if there are none. Runs: logs with chunk headers in LONG_DIR, and
    LONG_DIR/long_*.json states."""
    names = sorted({p.stem for p in LONG_DIR.glob('*.log') if b'===== chunk ' in log_head(p)} |
                   {p.stem for p in LONG_DIR.glob('long_*.json')})
    if not names:
        return None
    t = Table(title='Long section runs (tools/sweeps/section_long.py)', expand=True, title_justify='left')
    for col, kw in [('run', {}), ('state', {}), ('progress', {'ratio': 1}), ('step', {'justify': 'right'}),
                    ('speed', {'justify': 'right'}), ('chunk', {'ratio': 2}), ('last evaluation', {'ratio': 2})]:
        t.add_column(col, **kw)
    active = {str(path): pid for pid, path, _ in active_train_logs().values()}
    drivers = long_drivers()
    probe_tables, unprobed = [], []
    for name in names:
        cells, probes = long_run_row(name, active, drivers)
        t.add_row(*cells)
        if probes is None:
            unprobed.append(name)
        else:
            probe_tables.append(probes)
    if unprobed:
        t.caption = f'no probe yet: {", ".join(unprobed)} (the driver probes after each chunk)'
    return Group(t, *probe_tables)


def system_panel():
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,'
                              'temperature.gpu,clocks.sm', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=5).stdout.strip().split(', ')
        util, mem, mem_tot, power, temp, clock = out
        gpu = (f'GPU {util:>3}%   mem {int(mem) / 1024:.1f}/{int(mem_tot) / 1024:.1f} GB   '
               f'{float(power):.0f} W   {temp} °C   {clock} MHz')
    except Exception:
        gpu = 'GPU: nvidia-smi unavailable'
    du = shutil.disk_usage(ROOT)
    disk = f'disk free {du.free / 1e9:.1f} GB of {du.total / 1e9:.0f} GB'
    style = 'bold red' if du.free < 2e9 else ''
    return Panel(Text(f'{gpu}\n') + Text(disk, style=style), title='System', title_align='left')


def render(show_all=False):
    # what is running comes first: the live view is cut at the terminal height
    long_runs = long_runs_view()
    return Group(Text(time.strftime('%H:%M:%S'), style='dim'), system_panel(), *([long_runs] if long_runs else []),
                 pipeline_table(), training_table(None if show_all else 4), jobs_table(keep=6 if show_all else 2))


def tailscale_urls(port):
    """https addresses that tailscale serve forwards to this port (none without tailscale or a serve config)."""
    try:
        out = subprocess.run(['tailscale', 'serve', 'status', '--json'], capture_output=True, text=True, timeout=5)
        web = (json.loads(out.stdout or '{}') or {}).get('Web') or {}
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    urls = []
    for hostport, conf in web.items():
        host, _, p = hostport.rpartition(':')
        for path, handler in (conf.get('Handlers') or {}).items():
            if handler.get('Proxy', '').rstrip('/').endswith(f':{port}'):
                urls.append(f'https://{host}' + ('' if p == '443' else f':{p}') + path.rstrip('/'))
    return urls


def serve(port, interval, show_all, token, host='0.0.0.0'):
    """The dashboard as a self-refreshing HTML page (rich's own HTML export of the same view) on host:port (0.0.0.0:
    every address of this machine), the to-do page (tools/todo_web.py) and the CI reports (tools/ci_web.py); requests
    without ?t=<token> or the cookie it sets get 403 (the cookie keeps the CI pages' relative links working)."""
    import io
    import threading
    from http.cookies import SimpleCookie
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, urlsplit
    from rich.console import Console
    import ci_web
    import todo_web
    page = [b'starting']

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, ctype, body, headers=()):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            if parse_qs(urlsplit(self.path).query).get('t') == [token]:
                self.send_header('Set-Cookie', f'{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000')
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def allowed(self):
            cookie = SimpleCookie(self.headers.get('Cookie') or '').get(COOKIE)
            if parse_qs(urlsplit(self.path).query).get('t') == [token] or (cookie and cookie.value == token):
                return True
            self.reply(403, 'text/plain', b'forbidden')
            return False

        def do_GET(self):
            if not self.allowed():
                return
            if urlsplit(self.path).path == '/ci':
                query = urlsplit(self.path).query
                self.reply(301, 'text/plain', b'', [('Location', '/ci/' + (f'?{query}' if query else ''))])
                return
            self.reply(*(todo_web.handle('GET', self.path) or ci_web.handle('GET', self.path)
                         or (200, 'text/html; charset=utf-8', page[0])))

        def do_POST(self):
            if self.allowed():
                body = self.rfile.read(min(int(self.headers.get('Content-Length') or 0), 1 << 20))
                self.reply(*(todo_web.handle('POST', self.path, body) or (404, 'text/plain', b'not found')))

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ips = subprocess.run(['hostname', '-I'], capture_output=True, text=True).stdout.split() if host == '0.0.0.0' else [host]
    urls = tailscale_urls(port) + [f'http://{ip}:{port}' for ip in ips]
    print('dashboard on ' + ', '.join(f'{u}/?t={token}' for u in urls), flush=True)
    head = (f'<meta http-equiv="refresh" content="{max(5, int(interval))}">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">')
    link = (f'<body><p style="font:15px system-ui,sans-serif;margin:8px"><a href="/todo?t={token}" '
            f'style="color:#60a5fa">Project to-do &rarr;</a> &nbsp; <a href="/ci/?t={token}" '
            'style="color:#60a5fa">CI runs &rarr;</a></p>')
    while True:
        console = Console(record=True, width=140, file=io.StringIO(), color_system='truecolor')
        console.print(render(show_all))
        html = console.export_html(inline_styles=True).replace('<head>', '<head>' + head, 1)
        page[0] = html.replace('<body>', link, 1).encode()
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--web', type=int, default=0, metavar='PORT', help='serve the view as a web page instead')
    parser.add_argument('--token', default='', help='access token of the web page (default: a random one)')
    parser.add_argument('--token-file', default='', help='read the token from this file (created with a random one '
                        'if missing): the link stays the same across restarts')
    parser.add_argument('--host', default='0.0.0.0', help='address of the web page (127.0.0.1: this machine only, '
                        'e.g. behind tailscale serve)')
    parser.add_argument('--interval', type=float, default=5)
    parser.add_argument('--all', action='store_true', help='also show old finished runs and sampling jobs')
    parser.add_argument('--long-dir', default='', help='directory of the long section runs (default logs/sections)')
    args = parser.parse_args()
    if args.long_dir:
        global LONG_DIR
        LONG_DIR = Path(args.long_dir).resolve()
    if args.web:
        import secrets
        token = args.token
        if args.token_file:
            path = Path(args.token_file).expanduser()
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(secrets.token_urlsafe(12) + '\n')
                path.chmod(0o600)
            token = path.read_text().strip()
        serve(args.web, max(args.interval, 10), args.all, token or secrets.token_urlsafe(8), args.host)
        return
    if args.once:
        from rich.console import Console
        Console().print(render(args.all))
        return
    with Live(render(args.all), refresh_per_second=1, screen=False) as live:
        try:
            while True:
                time.sleep(args.interval)
                live.update(render(args.all))
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
