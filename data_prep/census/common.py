# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Shared paths and source order of the data census (data_prep/census/). Note hashes: data_prep/common/hashes.py; store
access: data_prep/common/store.py.
"""

from pathlib import Path

CACHE = Path('data/cache')
CENSUS = Path('census')
HASHES = CENSUS / 'hashes'
MANIFESTS = CENSUS / 'manifests'

# processing order = deduplication order (first copy wins)
SOURCES = ['gigamidi', 'discover', 'aria', 'pianocore', 'pijama', 'piast', 'pdmx', 'beat']
