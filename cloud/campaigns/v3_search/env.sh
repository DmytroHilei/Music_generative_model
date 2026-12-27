# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# Sourced on the rented GPU by setup.sh and run.sh, from the repo root.
export PYTHONPATH=. PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export MUSICAR_CACHE=$PWD/weights/cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=results/v3_search
SEARCH=(.venv/bin/python tools/sweeps/gen_search_v3.py run --checkpoint weights/v3)
