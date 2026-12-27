#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Caption pilot step 2a: Claude Haiku through Claude Code on your Max subscription (no API key used).
# Usage: tools/caption_pilot/run_haiku.sh [N files, default 1000] [extra caption.py options, e.g. --parallel 3]
# Resumable: rerun the same command after a stop or a usage limit.
set -euo pipefail
cd "$(dirname "$0")/../.."
N="${1:-1000}"; shift || true
.venv/bin/python tools/caption_pilot/caption.py haiku --limit "$N" --batch 10 --parallel 3 "$@" \
    2>&1 | tee -a results/caption_pilot/haiku.log
