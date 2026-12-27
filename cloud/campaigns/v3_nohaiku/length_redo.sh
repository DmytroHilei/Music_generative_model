#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# The length test again for V3 arms whose run did not finish it (pfinh, 2026-12-26: out of GPU memory at batch 32 with the
# 8,192-note cache; eval/compare/length_follow.py now halves its batch), then the results upload. Arms with a summary are skipped.
#   bash cloud/campaigns/v3_nohaiku/length_redo.sh pfinh pfinhl
set -u
cd "$(dirname "$0")/../../.."
[ -f cloud/secrets.env ] && { set -a; source cloud/secrets.env; set +a; }
export HF_HUB_DISABLE_XET=1
PY=${PY:-.venv/bin/python}
OUT=${OUT:-results/v3_nohaiku}
for a in "$@"; do
    D=checkpoints/r0_$a
    [ -s $OUT/$a/length_follow/summary.md ] && { echo "$a: length summary there"; continue; }
    [ -s $D/model_bf16.pt ] || { echo "$a: no $D/model_bf16.pt"; continue; }
    echo "=== [redo $(date +%T)] $a: length control again (30 / 60 / 120 s and none, 128 pieces each)" | tee -a $OUT/steps.log
    $PY eval/compare/length_follow.py --checkpoints $D --lengths 30,60,120 --rows 128 --batch 32 \
        --out $OUT/$a/length_follow > $OUT/$a/length_follow.log 2>&1
    echo "    exit $? $(date +%T)" | tee -a $OUT/steps.log
    grep -E "^\| (checkpoint|r0_$a) " $OUT/$a/length_follow/summary.md 2>/dev/null | sed 's/^/    /' | tee -a $OUT/steps.log
done
[ "${UPLOAD:-1}" = 1 ] && $PY cloud/sync/ckpt.py results --run v3-nohaiku --post-run-dir $OUT
exit 0
