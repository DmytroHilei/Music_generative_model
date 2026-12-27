#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Caption pilot step 1: pick 5,000 files (the first 1,000 = the pilot) and write their facts.
# Usage: tools/caption_pilot/prepare.sh [extra prepare.py options]
set -euo pipefail
cd "$(dirname "$0")/../.."
.venv/bin/python tools/caption_pilot/prepare.py --out results/caption_pilot --n 5000 --pilot 1000 "$@"
