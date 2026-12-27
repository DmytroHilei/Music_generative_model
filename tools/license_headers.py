# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
The license line at the top of every tracked code file (the license itself: LICENSE).

    python tools/license_headers.py            # add it where it is missing
    python tools/license_headers.py --check    # only list the files without it (exit code 1 if there are any)

A new file has to be known to git first (git add). The line goes below a shebang, an encoding line or an HTML doctype.
Left out: empty files, links, datasets (data/datasets/) and formats without comments or with their own front matter
(JSON, notebooks, Markdown), which LICENSE covers. tests/tools/test_license_headers.py runs the check.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = 'SPDX-License-Identifier:'
LINE = f'Copyright (c) 2026 Dmytro Hilei | {TAG} MIT'
HASH, SLASH, STAR = ('# ', ''), ('// ', ''), ('/* ', ' */')
COMMENTS = {'.py': HASH, '.sh': HASH, '.toml': HASH, '.ts': SLASH, '.tsx': SLASH, '.mjs': SLASH, '.js': SLASH,
            '.css': STAR, '.c': STAR, '.tex': ('% ', ''), '.html': ('<!-- ', ' -->')}
SKIPPED = ('data/datasets/',)
KEEP_FIRST = re.compile(rb'#!|#.*coding[:=]|<!doctype', re.I)  # lines that have to stay above it


def code_files(root=ROOT):
    """The tracked files that carry the line."""
    out = subprocess.run(['git', 'ls-files', '-z'], cwd=root, capture_output=True, check=True).stdout.decode()
    paths = [root / name for name in out.split('\0') if name and not name.startswith(SKIPPED)]
    return [p for p in paths if p.suffix in COMMENTS and p.is_file() and not p.is_symlink() and p.stat().st_size]


def has_header(data):
    return any(TAG.encode() in line for line in data.split(b'\n')[:5])


def with_header(data, suffix):
    """The bytes of a file with the line added, its line endings kept."""
    lines = data.split(b'\n')
    n = 0
    while n < min(2, len(lines)) and KEEP_FIRST.match(lines[n]):
        n += 1
    before, after = COMMENTS[suffix]
    end = b'\r' if lines[0].endswith(b'\r') else b''
    return b'\n'.join(lines[:n] + [f'{before}{LINE}{after}'.encode() + end] + lines[n:])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--check', action='store_true', help='change nothing, list the files without the line')
    args = p.parse_args()
    files = code_files()
    missing = [f for f in files if not has_header(f.read_bytes())]
    for f in missing:
        if args.check:
            print(f.relative_to(ROOT))
        else:
            f.write_bytes(with_header(f.read_bytes(), f.suffix))
    print(f'{len(missing)} of {len(files)} code files ' + ('have no license line' if args.check else 'got the license line'))
    sys.exit(bool(args.check and missing))


if __name__ == '__main__':
    main()
