#!/bin/bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Start (or resume) the long run in the background, detached from the SSH session:
#   - cloud/run/run_resumable.sh around train.py (restarts from checkpoints/<run>/ckpt.pt after a crash)
#   - cloud/sync/ckpt.py loop (pushes a newer checkpoint to the Hub every 60 min, final push at the end, then
#     stops the vast.ai instance if AUTO_STOP=1)
# Needs checkpoints/<run>/run.env from cloud/setup/preflight.py (or pulled from the Hub with `cloud/sync/ckpt.py pull`).
#   cloud/run/launch.sh [run name]            # default long_450m
# Extra train.py arguments: EXTRA_ARGS="--learning_rate=2e-3" cloud/run/launch.sh
# Another command after the run (instead of the settings sweep), its folder uploaded to <user>/<run>-results:
#   POST_RUN="bash cloud/campaigns/f1/f1_post.sh" POST_RUN_DIR=results/f1_post POST_RUN_LIMIT_MIN=150 cloud/run/launch.sh f1
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN=${1:-long_450m}
OUT=checkpoints/$RUN
[ -f "$OUT/run.env" ] || { echo "$OUT/run.env missing: run cloud/setup/preflight.py first (or cloud/sync/ckpt.py pull)"; exit 1; }
if [ -f cloud/secrets.env ]; then set -a; source cloud/secrets.env; set +a; fi
set -a; source "$OUT/run.env"; set +a
[ -f data/cache/.verified ] || { echo "data not verified: run cloud/setup/setup_instance.sh"; exit 1; }
PID_FILE=logs/$RUN.wrapper.pid
if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
    echo "already running (wrapper pid $(cat "$PID_FILE"))"; exit 1
fi
rm -f "$OUT/STOP"
mkdir -p logs
ARGS=("$CONFIG" "--out_dir=$OUT" "--wandb_run_name=$RUN" "--batch_size=$MICRO"
      "--gradient_accumulation_steps=$ACCUM" "--act_ckpt=$ACT_CKPT" "--max_iters=$MAX_ITERS"
      "--lr_decay_iters=$MAX_ITERS" "--learning_rate=$LR")
# shellcheck disable=SC2206
[ -n "${EXTRA_ARGS:-}" ] && ARGS+=($EXTRA_ARGS)
echo "train.py ${ARGS[*]}"
setsid nohup cloud/run/run_resumable.sh "logs/$RUN.log" 20 "${ARGS[@]}" > "logs/$RUN.wrapper.out" 2>&1 < /dev/null &
echo $! > "$PID_FILE"
sleep 2
STOP_FLAG=()
[ "${AUTO_STOP:-1}" = 1 ] && STOP_FLAG=(--auto-stop)
POST=()
# after a finished run: the per-style settings sweep (style_search.py), its results to <user>/<run>-results
if [ "${POST_SWEEP:-1}" = 1 ]; then
    POST=(--post-run ".venv/bin/python eval/settings/style_search.py --checkpoint $OUT/model_bf16.pt --out results/${RUN}_sweep"
          --post-run-dir "results/${RUN}_sweep")
fi
if [ -n "${POST_RUN:-}" ]; then
    POST=(--post-run "$POST_RUN" --post-run-dir "${POST_RUN_DIR:?POST_RUN needs POST_RUN_DIR}"
          --post-run-limit-min "${POST_RUN_LIMIT_MIN:-75}")
fi
setsid nohup .venv/bin/python cloud/sync/ckpt.py loop --run "$RUN" --every-min "${SYNC_EVERY_MIN:-60}" "${STOP_FLAG[@]}" \
    "${POST[@]}" >> "logs/$RUN.sync.log" 2>&1 < /dev/null &
echo $! > "logs/$RUN.sync.pid"
echo "started: wrapper pid $(cat "$PID_FILE"), sync pid $(cat "logs/$RUN.sync.pid")"
echo "watch:   cloud/status/status.sh $RUN      (or tail -f logs/$RUN.log)"
echo "stop:    cloud/run/stop.sh $RUN        (graceful: save, push, no restart)"
