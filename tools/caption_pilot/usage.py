# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Max subscription usage now. The claude CLI prints a rate_limit_event in stream-json mode; one tiny Haiku request
per reading. Prints '<5-hour %> <weekly %> <5-hour reset, epoch s>' (100 when the CLI reports a limit); exit 1 when
there is no reading.

Usage: .venv/bin/python tools/caption_pilot/usage.py [--claude PATH]
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

LIMIT = re.compile(r'usage limit|limit reached|hit your limit|reached your limit|5-hour limit|weekly limit|session limit',
                   re.I)


def read_usage(claude='claude', workdir='~/.cache/caption_pilot_cwd', timeout=120):
    """{'five_hour': {'utilization': 0.15, 'resetsAt': epoch, ...}, 'seven_day': {...}}; {} when the CLI gave none."""
    cmd = [claude, '-p', '--model', 'haiku', '--output-format', 'stream-json', '--verbose', '--system-prompt',
           'Reply with: ok', '--tools', '', '--strict-mcp-config', '--disable-slash-commands',
           '--no-session-persistence', 'ok']
    env = {k: v for k, v in os.environ.items() if k != 'ANTHROPIC_API_KEY'}     # the subscription, not an API key
    wd = Path(os.path.expanduser(workdir))
    wd.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, cwd=wd, env=env)
    windows = {}
    for line in r.stdout.splitlines():
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(o, dict) and o.get('type') == 'rate_limit_event':
            info = o.get('rate_limit_info') or {}
            windows.update(info.get('unifiedWindows') or {})
            if info.get('status') == 'rejected' and info.get('rateLimitType'):
                windows.setdefault(info['rateLimitType'], {})['utilization'] = 1.0
    if not windows and LIMIT.search(r.stdout + r.stderr):
        windows = {'five_hour': {'utilization': 1.0}}
    return windows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--claude', default='claude')
    p.add_argument('--week-reset', action='store_true', help='add a fourth field: the weekly reset, epoch s (0 = none)')
    args = p.parse_args()
    try:
        w = read_usage(args.claude)
    except (subprocess.TimeoutExpired, OSError) as e:
        sys.exit(f'no reading: {e!r}'[:300])
    five = w.get('five_hour') or {}
    if five.get('utilization') is None:
        sys.exit('no reading: the CLI printed no five_hour window')
    seven = w.get('seven_day') or {}
    week = seven.get('utilization')
    out = [round(five['utilization'] * 100), '-' if week is None else round(week * 100), int(five.get('resetsAt') or 0)]
    if args.week_reset:
        out.append(int(seven.get('resetsAt') or 0))
    print(*out)


if __name__ == '__main__':
    main()
