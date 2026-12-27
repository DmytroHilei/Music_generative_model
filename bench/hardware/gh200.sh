#!/bin/bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# GH200 benchmark (one H100-class GPU with 96 GB on an ARM64 host): notes/s, FP8 vs BF16 and peak memory of the
# candidate shapes for a 40-60 h pretraining run (0.64-0.82B, 26x1536 first), the two H100 reference shapes and one
# profile of the 26x1536 step. Synthetic batches: no data, tokens or secrets needed.
#   git clone https://github.com/DmytroHilei/Music_generative_model.git music && cd music
#   bash bench/hardware/gh200.sh             # setup (ENV_ONLY) + all configs: ~30 min
#   SMOKE=1 bash bench/hardware/gh200.sh     # tiny shapes, a few minutes on any GPU: checks the script
#   SKIP_SETUP=1 ...                          # the venv is already there
# The configs run in order of importance: an early stop still leaves the reference and the 26x1536 numbers.
# Results: logs/gh200/{gpu.txt, bench.log, bench.jsonl, profile_26x1536.log, bench.md}.
# Copy back from the laptop: rsync -az <user>@<host>:music/logs/gh200/ logs/gh200/   then terminate the instance.
set -uo pipefail
cd "$(dirname "$0")/../.."
OUT=logs/gh200
mkdir -p $OUT
if [ "${SKIP_SETUP:-0}" != 1 ]; then
    # the pinned torch is a CUDA 13.0 build (driver >= 580); an older driver gets the same torch as a CUDA 12.6 build
    drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
    if [ "${drv:-0}" -lt 580 ] && [ ! -f .venv/.installed ]; then
        echo "driver $drv < 580: torch 2.14.0+cu126 instead of +cu130"
        export PATH="$HOME/.local/bin:$PATH"
        command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
        grep -v -E '^(nvidia-|cuda-)' cloud/setup/requirements-lock.txt | sed 's/^torch==.*/torch==2.14.0+cu126/' \
            > $OUT/requirements-cu126.txt
        uv venv --python 3.12 --python-preference only-managed .venv
        UV_HTTP_TIMEOUT=300 uv pip install --python .venv/bin/python -r $OUT/requirements-cu126.txt \
            --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match \
            || { echo "cu126 install failed"; exit 1; }
        touch .venv/.installed
    fi
    ENV_ONLY=1 bash cloud/setup/setup_instance.sh || { echo "setup failed"; exit 1; }
fi
PY=.venv/bin/python
{ uname -m; nproc; free -g | sed -n 2p
  nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm,clocks.max.mem --format=csv
} > $OUT/gpu.txt 2>&1
cat $OUT/gpu.txt

COMMON=(--block 2048 --pos_emb rope --norm rmsnorm --mlp swiglu --qk_norm 1 --n_programs 129 --optim muon_bf16
        --compile 1 --steps 6 --out $OUT/bench.jsonl)
LIMIT=15m
if [ "${SMOKE:-0}" = 1 ]; then
    COMMON=(--block 512 --pos_emb rope --norm rmsnorm --mlp swiglu --qk_norm 1 --n_programs 129 --optim muon_bf16
            --compile 0 --steps 2 --out $OUT/bench.jsonl)
    LIMIT=5m
fi
run() {
    echo "=== $(date +%T) $*" | tee -a $OUT/bench.log
    timeout -k 1m $LIMIT $PY bench/hardware/train_throughput.py "${COMMON[@]}" "$@" 2>&1 | grep -v -i warning | tee -a $OUT/bench.log
}
profile() {
    echo "=== $(date +%T) profile $*" | tee -a $OUT/bench.log
    timeout -k 1m $LIMIT $PY bench/hardware/train_throughput.py "${COMMON[@]}" "$@" --profile > $OUT/profile_26x1536.log 2>&1
    tail -5 $OUT/profile_26x1536.log
}

if [ "${SMOKE:-0}" = 1 ]; then
    run --n_layer 4 --n_embd 256 --n_head 4 --tokens_per_step 4096 --micro 2 4 --fp8 1 0
    profile --n_layer 4 --n_embd 256 --n_head 4 --tokens_per_step 4096 --micro 2 --fp8 1
else
    # H100 reference 1: musicar-L, BF16 micro 16 = 100,891 notes/s on the H100 SXM (docs/scaling/h100_bench_2026-11-22)
    run --n_layer 28 --n_embd 1152 --n_head 18 --tokens_per_step 65536 --micro 16 --fp8 0
    # the planned shape: FP8 and BF16, micro-batch up to the 96 GB
    run --n_layer 26 --n_embd 1536 --n_head 24 --tokens_per_step 65536 --micro 8 16 32 --fp8 1 0
    # H100 reference 2: 1B, FP8 micro 16 = 58,055 notes/s
    run --n_layer 28 --n_embd 1664 --n_head 26 --tokens_per_step 65536 --micro 16 --fp8 1
    # smaller choices for a 40 h budget
    run --n_layer 24 --n_embd 1536 --n_head 24 --tokens_per_step 65536 --micro 16 --fp8 1 0
    run --n_layer 26 --n_embd 1408 --n_head 22 --tokens_per_step 65536 --micro 16 --fp8 1 0
    # same size as the planned shape: deeper / narrower and shallower / wider
    run --n_layer 28 --n_embd 1472 --n_head 23 --tokens_per_step 65536 --micro 16 --fp8 1
    run --n_layer 22 --n_embd 1664 --n_head 26 --tokens_per_step 65536 --micro 16 --fp8 1
    # where the step's time goes: forward / backward / clip / optimizer and the top CUDA kernels
    profile --n_layer 26 --n_embd 1536 --n_head 24 --tokens_per_step 65536 --micro 16 --fp8 1
fi

[ -s $OUT/bench.jsonl ] || { echo "no results: see $OUT/bench.log"; exit 1; }
$PY - $OUT/bench.jsonl <<'EOF' | tee $OUT/bench.md
import json, sys
from pathlib import Path
recs = [json.loads(l) for l in Path(sys.argv[1]).read_text().splitlines() if l.strip()]
href = Path('docs/scaling/h100_bench_2026-11-22')
h100 = [json.loads(l) for f in ('bench.jsonl', 'bench_extra.jsonl') if (href / f).exists()
        for l in (href / f).read_text().splitlines() if l.strip()]
shape = lambda r: (r['n_layer'], r['n_embd'])
def best(rs, s, **want):
    ok = [r for r in rs if 'tok_s' in r and shape(r) == s and r.get('tokens_per_step') == 65536
          and all(r.get(k) == v for k, v in want.items())]
    return max(ok, key=lambda r: r['tok_s']) if ok else None
W = (-3.92e-07, 1.92e-10, 1.11e-13)   # s/note = W0 + W1 L d + W2 L d^2: fit of the H100's best rate per shape
print(f"# Benchmark: {recs[0]['device'] if recs else '?'}\n")
print('notes/s on one GPU, synthetic batches, 65,536 notes/step, train_throughput.py (forward + backward + optimizer), no '
      'memory cap. H100 = best rate of the same shape on the H100 SXM, or (fit) the H100 speed fit.\n')
print('| shape | params | BF16 notes/s (micro) | FP8 notes/s (micro) | peak GB | H100 | factor | notes in 40 / 50 h |')
print('|---|---|---|---|---|---|---|---|')
for s in dict.fromkeys(shape(r) for r in recs):
    b16, b8 = best(recs, s, fp8=0), best(recs, s, fp8=1)
    top = max(filter(None, (b16, b8)), key=lambda r: r['tok_s'], default=None)
    if not top:
        continue
    h = best(h100, s)
    ht, lab = (h['tok_s'], '') if h else (1 / (W[0] + W[1] * s[0] * s[1] + W[2] * s[0] * s[1] ** 2), ' (fit)')
    cell = lambda r: f"{r['tok_s']:,.0f} ({r['micro']})" if r else '-'
    print(f"| {s[0]}x{s[1]} | {top['params'] / 1e9:.2f}B | {cell(b16)} | {cell(b8)} | {top['peak_gb']:.0f} | "
          f"{ht:,.0f}{lab} | {top['tok_s'] / ht:.2f} | "
          f"{top['tok_s'] * 3600 * 40 * 0.95 / 1e9:.1f}B / {top['tok_s'] * 3600 * 50 * 0.95 / 1e9:.1f}B |")
print('\nNotes in 40 / 50 h at 95% efficiency (evaluations, checkpoints).')
failed = [r for r in recs if 'error' in r]
if failed:
    print('\nFailed:\n')
    for r in failed:
        print(f"- {r['n_layer']}x{r['n_embd']} fp8 {r['fp8']} micro {r['micro']}: {r['error']}")
EOF
echo "done $(date +%T): results in $OUT/"
