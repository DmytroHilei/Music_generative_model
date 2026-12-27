#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Grader check GPU part: waits for build_tiers.py to finish and the GPU to be idle for 2 min, then musicar
# generation (.venv-cuda) -> scoring (grader venv) -> analysis. Launch inside a scope (memory cap, OOM-avoid):
#   systemd-run --user --scope -p MemoryMax=12G -p ManagedOOMPreference=avoid bash eval/grader_check/run_gpu.sh RUN GRADER_VENV
set -u -o pipefail
RUN=$1
GV=$2
REPO=/home/dmytro-hilei/pythonProjects/MusicAutoregresiveModel
WT=$(cd "$(dirname "$0")/../.." && pwd)
USBG=/media/dmytro-hilei/40B0-A677/musicar/grader_check
cd "$WT"
until grep -q "clips -> " "$RUN/build_tiers.log" 2>/dev/null; do sleep 30; done
echo "$(date -Is) build_tiers done"
idle=0
while [ $idle -lt 4 ]; do
  if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then idle=$((idle + 1)); else idle=0; fi
  sleep 30
done
echo "$(date -Is) GPU idle, generating"
PYTHONPATH=.:$REPO/logs/gen_search/textpkgs $REPO/.venv-cuda/bin/python eval/grader_check/gen_musicar.py --out "$RUN" \
  2>&1 | grep -v "^Rendering\|^Saved" > "$RUN/gen_musicar.log" || { echo "gen failed"; exit 1; }
echo "$(date -Is) scoring"
HF_HOME=$USBG/hf HF_HUB_DISABLE_XET=1 "$GV/bin/python" eval/grader_check/score.py --run "$RUN" \
  --muqeval-src "$USBG/src_muqeval/MuQ-Eval-main" > "$RUN/score.log" 2>&1 || { echo "score failed"; exit 1; }
"$GV/bin/python" eval/grader_check/analyze.py --run "$RUN" > "$RUN/analyze.log" 2>&1 || { echo "analyze failed"; exit 1; }
echo "$(date -Is) GRADER_CHECK_DONE"
