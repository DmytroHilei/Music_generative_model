#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# llama-server with your local Qwen4 for captioning: thinking off, no tools, 64K q8_0 KV shared by 4 slots of 16K,
# no RAM prompt cache (it grew to 8 GB in the pilot and only the system prompt is ever reused, from the slot itself).
# Same GPU split as ~/models/qwen4/start_server.sh (-ngl 99 --n-cpu-moe 34). Runs in the foreground; Ctrl-C stops it.
# Only one server fits in 8 GB: stop your chat server first if it is up.
# Override: QWEN_GGUF, QWEN_PORT (8080), QWEN_CTX (65536), QWEN_SLOTS (4), QWEN_CPU_MOE (34),
#           QWEN_LOG (results/caption_qwen_server.log), QWEN_BG=1 (log only, nothing on the terminal)
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${QWEN_GGUF:-$HOME/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
PORT=${QWEN_PORT:-8080}
LOG=${QWEN_LOG:-results/caption_qwen_server.log}
if curl -s "localhost:$PORT/health" 2>/dev/null | grep -q ok; then
    echo "a server is already running on :$PORT; stop it first (pgrep -a llama-server, then kill <PID>)"; exit 1
fi
mkdir -p "$(dirname "$LOG")"
CMD=(~/llama.cpp/build/bin/llama-server -m "$MODEL" -ngl 99 --n-cpu-moe "${QWEN_CPU_MOE:-34}"
     -c "${QWEN_CTX:-65536}" -np "${QWEN_SLOTS:-4}" -ctk q8_0 -ctv q8_0 --cache-ram 0 --jinja --reasoning-budget 0
     --port "$PORT")
if [ -n "${QWEN_BG:-}" ]; then
    exec "${CMD[@]}" >> "$LOG" 2>&1
fi
exec "${CMD[@]}" 2>&1 | tee -a "$LOG"
