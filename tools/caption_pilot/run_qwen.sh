#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Caption pilot step 2b: local Qwen. Start your server first (see README.md), then:
#   tools/caption_pilot/run_qwen.sh [N files, default 1000] [extra caption.py options]
# Settings come from these variables (defaults for llama-server):
#   QWEN_URL=http://localhost:8080/v1  QWEN_MODEL=qwen  QWEN_BACKEND=openai  QWEN_PARALLEL=2
# Ollama: QWEN_BACKEND=ollama QWEN_URL=http://localhost:11434 QWEN_MODEL=<ollama tag>
# Resumable: rerun the same command after a stop.
set -euo pipefail
cd "$(dirname "$0")/../.."
N="${1:-1000}"; shift || true
.venv/bin/python tools/caption_pilot/caption.py qwen --limit "$N" --batch 10 \
    --url "${QWEN_URL:-http://localhost:8080/v1}" --model "${QWEN_MODEL:-qwen}" \
    --backend "${QWEN_BACKEND:-openai}" --parallel "${QWEN_PARALLEL:-2}" --max-tokens 12000 "$@" \
    2>&1 | tee -a results/caption_pilot/qwen.log
