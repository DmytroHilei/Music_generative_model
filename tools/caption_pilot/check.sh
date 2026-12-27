#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Caption pilot step 3: automatic checks (summary.md) + blind review page (review.html).
# Usage: tools/caption_pilot/check.sh                      # haiku vs qwen
#        tools/caption_pilot/check.sh --picks ~/Downloads/caption_picks.json   # unblind your picks
set -euo pipefail
cd "$(dirname "$0")/../.."
.venv/bin/python tools/caption_pilot/check.py "$@"
