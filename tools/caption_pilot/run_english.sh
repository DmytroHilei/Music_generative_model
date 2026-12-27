#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# English captions of the prepared sets with a small model that fits into the laptop GPU (Gemma 4 E4B Q4_K_M); the
# Ukrainian is translated from them afterwards. Resumes: the same command goes on where it stopped.
#   MEM=7G ON_AC=1 tools/caption_pilot/detached.sh caption-gemma tools/caption_pilot/run_english.sh 8 9 1 2 3 5 4 6 7
#   state  tail -3 /data/gemma_captions/run.log      stop  systemctl --user stop caption-gemma
# Speed (RTX 5060 laptop, 2026-12-24, same 96 to 144 files): JSON answers, 2 files per request, q8 KV cache 6,600 files/h; plain
# lines, 1 file per request 8,200; + tokens picked on the GPU (-bs; off with a grammar or --reasoning-budget) 8,900; + f16 KV
# cache 10,300; + compact facts 11,600. No gain: 20, 24 or 32 requests at once, -ub 1024, the MTP draft model.
# Output: $OUT/set<N>/gemma.jsonl. Files that Qwen already captioned (sets 3 and 4) are skipped.
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=${OUT:-/data/gemma_captions}; GGUF=${GGUF:-/data/small_captioners/models/gemma-4-E4B-it-Q4_K_M.gguf}
NAME=${NAME:-gemma}; SLOTS=${SLOTS:-16}; CTX=${CTX:-3072}; PORT=${PORT:-8090}; LIMIT=${LIMIT:-1000000}
mkdir -p "$OUT"; SERVER=
say() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$OUT/run.log"; }
serve() {
    if [ -n "$SERVER" ] && kill -0 "$SERVER" 2>/dev/null; then return; fi
    ~/llama.cpp/build/bin/llama-server -m "$GGUF" -ngl 99 -c $((SLOTS * CTX)) -np "$SLOTS" --cache-ram 0 -bs -rea off \
        ${SERVE_ARGS:-} --jinja --port "$PORT" --log-file "$OUT/server.log" > /dev/null 2>&1 &
    SERVER=$!
    for _ in $(seq 120); do curl -sf -m 2 "localhost:$PORT/health" | grep -q ok && return; sleep 1; done
    say "the model server did not start (GPU full?)"; return 1
}
trap '[ -n "$SERVER" ] && kill $SERVER 2>/dev/null' EXIT
left() { .venv/bin/python tools/caption_pilot/caption.py qwen --dir "$1" --name "$NAME" --also-done qwen --limit "$LIMIT" --status | awk '{print $1 - $2}'; }
for s in "$@"; do
    src=$PWD/results/caption_census$([ "$s" = 1 ] || echo "$s"); d=$OUT/set$s; mkdir -p "$d"
    ln -sfn "$src/facts.jsonl" "$d/facts.jsonl"; [ -s "$src/qwen.jsonl" ] && ln -sfn "$src/qwen.jsonl" "$d/qwen.jsonl"
    for try in 1 2 3 4; do                                                     # later passes: failed files, a server restart
        n=$(left "$d"); [ "$n" -gt 0 ] || break
        serve || { sleep 60; continue; }
        say "set $s, pass $try: $n files to caption"
        .venv/bin/python tools/caption_pilot/caption.py qwen --dir "$d" --name "$NAME" --also-done qwen --limit "$LIMIT" --plain --compact \
            --parallel "$SLOTS" --url "http://localhost:$PORT/v1" --model "$NAME" --max-tokens 1500 --timeout 300 --langs en \
            --prompt tools/caption_pilot/prompt_en_plain.md >> "$d/$NAME.log" 2>&1
    done
    say "set $s: $(left "$d") files left"
done
say "ALL DONE"
