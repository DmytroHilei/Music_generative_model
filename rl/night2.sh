#!/usr/bin/env bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Night 2, after rl/sweep.sh (sweep 1), until DEADLINE (epoch seconds; steps get `timeout` to it, none starts later):
#   1. winner of sweep 1 by rl/pick_winner.py (rule fixed before the results); none -> two conservative arms
#      (beta 300 lr 3e-6, beta 1000 lr 1e-5: held back by beta, not by an lr whose update bf16 saving rounds away)
#      through sweep.sh, pick again, stop if still none
#   2. winner retrained and saved (checkpoints/dpo/<arm>_keep)
#   3. MuQ-Eval gate rate on the drift-eval continuations (reference, winner, real) + caption checks (reference, winner)
#   4. round 2 (SPIN): self-play pairs rebuilt with the winner on unused pool rows (750 + 750 prompts), trained from the
#      winner (= new reference) with round 1's caption-check pairs (1500 / 1500 / 750), drift eval + caption checks
#   5. <dpo>/night2/summary.md
# Steps whose output exists are skipped (rerun = resume).
#   DEADLINE=$(date -d 'tomorrow 09:00' +%s) bash rl/night2.sh
set -u
cd "$(dirname "$0")/.."
REPO=/home/dmytro-hilei/pythonProjects/MusicAutoregresiveModel
PY=$REPO/.venv-cuda/bin/python
GPY=${GRADER_PY:-$HOME/.claude/jobs/82fed628/tmp/venv-grader/bin/python}
GC=/media/dmytro-hilei/40B0-A677/musicar/grader_check
export PYTHONPATH=.:$REPO/logs/gen_search/textpkgs:${AOPKGS:-$REPO/logs/rl/aopkgs}
D=${DPO_DIR:-/media/dmytro-hilei/40B0-A677/musicar/data/dpo}
L=$D/lists; S=$D/sweep1; N2=$D/night2; CK=$REPO/checkpoints/dpo
DEADLINE=${DEADLINE:?set DEADLINE (epoch seconds)}
LOG=$D/night2.log
mkdir -p "$N2" "$CK"
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
left() { echo $(( DEADLINE - $(date +%s) )); }
step() {  # step <done-file> <cmd...>: skipped when done, refused when under 2 min are left
  local done=$1; shift
  if [ -e "$done" ]; then say "skip $done"; return 0; fi
  if [ "$(left)" -lt 120 ]; then say "deadline: not starting $*"; return 1; fi
  say "run $*"
  timeout "$(left)" "$@" >> "$LOG.detail" 2>&1; local rc=$?
  say "rc $rc"
  return $rc
}
summary() {
  $PY - "$D" > "$N2/summary.md" <<'EOF'
import json, sys
from pathlib import Path
d = Path(sys.argv[1]); n2 = d / 'night2'
out = ['# DPO night 2', '']
for f in [d / 'sweep1' / 'pick.md', d / 'sweep1' / 'summary.md']:
    if f.exists():
        out += [f'## {f.parent.name}/{f.name}', '', f.read_text(), '']
for name in ['muq/muq.json'] + sorted(str(p.relative_to(n2)) for p in n2.glob('capeval_*/caption_eval.json')) + \
        ['round2/eval.json', 'round2/log_last_eval.json']:
    f = n2 / name
    if f.exists():
        out += [f'## {name}', '', '```', f.read_text().strip(), '```', '']
print('\n'.join(out))
EOF
  say "summary: $N2/summary.md"
}

winner=$($PY rl/pick_winner.py "$S" 2>>"$LOG.detail" || echo none)
say "sweep 1 pick: $winner"
if [ "$winner" = none ]; then
  [ "$(left)" -lt 120 ] && { say "deadline before the conservative arms"; exit 0; }
  ARMS="b300_lr3e-6 b1000_lr1e-5" timeout "$(left)" bash rl/sweep.sh >> "$LOG.detail" 2>&1
  winner=$($PY rl/pick_winner.py "$S" 2>>"$LOG.detail" || echo none)
  say "pick after the conservative arms: $winner"
  [ "$winner" = none ] && { summary; say "night 2 done (no winner)"; exit 0; }
fi
cp "$S/pick.md" "$N2/pick.md"
beta=${winner#b}; beta=${beta%%_*}; lr=${winner#*_lr}
PAIRS1=$D/sp_nocap:2000,$D/sp_cap:2000,$D/cap_check:1000
W=$CK/${winner}_keep

step "$W/model_bf16.pt" $PY rl/train_dpo.py --pairs "$PAIRS1" --beta "$beta" --lr "$lr" --alpha 1 --batch 32 \
  --epochs 1 --eval-every 40 --out "$W" || { summary; exit 1; }

step "$N2/muq/render.done" bash -c "$PY rl/muq_cont.py render --eval-dir $S/ref $S/$winner --pairs $D/eval \
  --out $N2/muq && touch $N2/muq/render.done"
step "$N2/muq/muq.json" env HF_HOME=$GC/hf $GPY rl/muq_cont.py score --out "$N2/muq" \
  --muqeval-src $GC/src_muqeval/MuQ-Eval-main
step "$N2/capeval_ref/caption_eval.json" $PY rl/caption_eval.py --model musicar-L-caption \
  --captions "$L/eval.jsonl" --out "$N2/capeval_ref"
step "$N2/capeval_${winner}/caption_eval.json" $PY rl/caption_eval.py --model "$W" --captions "$L/eval.jsonl" \
  --out "$N2/capeval_${winner}"
summary

R2N=$D/r2_${winner}_nocap; R2C=$D/r2_${winner}_cap; R2=$CK/r2_${winner}
step "$R2N/pairs.npz" $PY rl/real_cont_pairs.py --model "$W" --files "$L/pool_nocap.jsonl" --skip 1000 \
  --n-prompts 750 --samples 2 --seed 12 --out "$R2N" || { summary; exit 0; }
step "$R2C/pairs.npz" $PY rl/real_cont_pairs.py --model "$W" --files "$L/pool_cap.jsonl" --skip 1000 \
  --n-prompts 750 --samples 2 --seed 13 --out "$R2C" || { summary; exit 0; }
step "$R2/model_bf16.pt" $PY rl/train_dpo.py --init "$W" --pairs "$R2N:1500,$R2C:1500,$D/cap_check:750" \
  --beta "$beta" --lr "$lr" --alpha 1 --batch 32 --epochs 1 --eval-every 40 --out "$R2" || { summary; exit 0; }
mkdir -p "$N2/round2"
grep '"eval"' "$R2/log.jsonl" | tail -1 > "$N2/round2/log_last_eval.json"
step "$N2/round2/eval.json" $PY rl/eval_dpo.py --model "$R2" --pairs "$D/eval" --out "$N2/round2"
step "$N2/capeval_round2/caption_eval.json" $PY rl/caption_eval.py --model "$R2" --captions "$L/eval.jsonl" \
  --out "$N2/capeval_round2"
summary
say "night 2 done"
