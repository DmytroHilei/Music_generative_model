# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""tools/license_headers.py: where the line goes, and that every tracked code file has it."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))

from license_headers import LINE, code_files, has_header, with_header  # noqa: E402


def test_position():
    line = LINE.encode()
    assert with_header(b'"""Doc."""\n', '.py') == b'# ' + line + b'\n"""Doc."""\n'
    assert with_header(b'#!/bin/bash\nset -e\n', '.sh') == b'#!/bin/bash\n# ' + line + b'\nset -e\n'
    assert with_header(b"'use client';\n", '.tsx') == b'// ' + line + b"\n'use client';\n"
    assert with_header(b'<!doctype html>\n<html>\n', '.html') == b'<!doctype html>\n<!-- ' + line + b' -->\n<html>\n'
    assert with_header(b'x = 1\r\ny = 2\r\n', '.py') == b'# ' + line + b'\r\nx = 1\r\ny = 2\r\n'
    assert has_header(with_header(b'a {}\n', '.css')) and not has_header(b'a {}\n')


def test_every_code_file():
    try:
        files = code_files()
    except (OSError, subprocess.CalledProcessError):
        return  # not a git checkout
    missing = [str(f.relative_to(ROOT)) for f in files if not has_header(f.read_bytes())]
    assert not missing, f'no license line (run python tools/license_headers.py): {missing}'
