#!/usr/bin/env bash
# llama-server with your local Qwen4 for captioning: thinking off, no tools, 64K q8_0 KV shared by 2 slots.
# Same GPU split as ~/models/qwen4/start_server.sh (-ngl 99 --n-cpu-moe 34). Runs in the foreground; Ctrl-C stops it.
# Only one server fits in 8 GB: stop your chat server first if it is up.
# Override: QWEN_GGUF, QWEN_PORT (8080), QWEN_CTX (65536), QWEN_SLOTS (2), QWEN_CPU_MOE (34)
set -euo pipefail
cd "$(dirname "$0")/../.."
MODEL=${QWEN_GGUF:-$HOME/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
PORT=${QWEN_PORT:-8080}
if curl -s "localhost:$PORT/health" 2>/dev/null | grep -q ok; then
    echo "a server is already running on :$PORT; stop it first (pgrep -a llama-server, then kill <PID>)"; exit 1
fi
mkdir -p results/caption_pilot
exec ~/llama.cpp/build/bin/llama-server -m "$MODEL" -ngl 99 --n-cpu-moe "${QWEN_CPU_MOE:-34}" \
    -c "${QWEN_CTX:-65536}" -np "${QWEN_SLOTS:-2}" -ctk q8_0 -ctv q8_0 --jinja --reasoning-budget 0 \
    --port "$PORT" 2>&1 | tee results/caption_pilot/qwen_server.log
