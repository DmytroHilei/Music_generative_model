# cloud/campaigns/scaling/: scaling-study queue (2026-11-21/22)

`plan_queue.sh` ran the scaling study on one rented RTX 5090: a queue file of runs (`logs/plan_queue.txt`, one line
per run, popped from the top), with gates between stages (`tools/sweeps/plan_gates.py`), deferral of lines whose inputs
are missing, a budget / deadline guard for optional lines, background uploads and the auto-stop at the end. The
header of `plan_queue.sh` documents the line format and every environment variable. `plan_queue_seed.txt` is the
queue the study started from. Results: `docs/scaling/`.

Reusable for any long queue of runs on one machine: write a new seed file, keep the runner.

    cd /root/music && setsid nohup bash cloud/campaigns/scaling/plan_queue.sh >> logs/plan_queue.out 2>&1 < /dev/null &

Test (CPU, ~10 s, a fake queue in dry mode): `python tests/tools/test_plan_queue.py`.
