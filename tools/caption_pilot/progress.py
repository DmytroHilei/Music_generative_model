# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Progress of the English captioning run (run_english.sh): files done per set, speed over the last minutes, finish time.
Only reads files, so it is safe while the run goes on.
    python3 tools/caption_pilot/progress.py            once
    watch -n 30 python3 tools/caption_pilot/progress.py    refreshed every 30 s"""
import argparse
import json
import subprocess
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def ids(path):
    """The file ids of a .jsonl (a half-written last line is skipped); empty if there is no such file."""
    out = set()
    if path.exists():
        for line in open(path):
            try:
                out.add(json.loads(line)['id'])
            except (ValueError, KeyError):
                pass
    return out


def rate(logs, now, minutes):
    """Files per hour over the last full minutes, from the '  16:15 batch 5499: 1/1 ok, ...' lines of the captioner's logs."""
    n = 0
    for log in logs:
        if not log.exists() or now.timestamp() - log.stat().st_mtime > minutes * 60:
            continue
        for line in deque(open(log, errors='replace'), maxlen=20000):
            w = line.split()
            if len(w) < 5 or w[1] != 'batch' or w[4] != 'ok,':
                continue
            h, m = map(int, w[0].split(':'))
            age = (now.hour * 60 + now.minute - h * 60 - m) % 1440
            n += int(w[3].split('/')[0]) if 1 <= age <= minutes else 0
    return n * 60 / minutes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', default='/data/gemma_captions')
    p.add_argument('--name', default='gemma')
    p.add_argument('--unit', default='caption-gemma')
    p.add_argument('--sets', default='8 9 1 2 3 5 4 6 7', help='in the order of the run')
    p.add_argument('--minutes', type=int, default=10, help='the speed is measured over this many minutes')
    a = p.parse_args()
    out, now = Path(a.out), datetime.now()
    total = done = 0
    print(f"{'set':>4}{'done':>10}{'of':>10}{'':>8}")
    for s in a.sets.split():
        src = ROOT / 'results' / f"caption_census{'' if s == '1' else s}"
        want = ids(src / 'facts.jsonl') - ids(src / 'qwen.jsonl')  # Qwen's files are skipped by the run
        n = len(want & ids(out / f'set{s}' / f'{a.name}.jsonl'))
        total, done = total + len(want), done + n
        print(f'{s:>4}{n:>10,}{len(want):>10,}{n / max(len(want), 1):>8.1%}')
    print(f"{'all':>4}{done:>10,}{total:>10,}{done / max(total, 1):>8.1%}")
    state = subprocess.run(['systemctl', '--user', 'is-active', a.unit], capture_output=True, text=True).stdout.strip()
    per_hour = rate([out / f'set{s}' / f'{a.name}.log' for s in a.sets.split()], now, a.minutes)
    print(f'\nrun: {state or "unknown"}, {per_hour:,.0f} files per hour over the last {a.minutes} minutes')
    if done >= total:
        print('all captioned')
    elif state == 'active' and per_hour:
        print(f'finish: {now + timedelta(hours=(total - done) / per_hour):%A %d %B, about %H:%M}')


if __name__ == '__main__':
    main()
