#!/bin/bash
# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
# On the rented GPU, once: Python packages, a GPU check, then the whole search at toy size. Safe to run again.
#   cd ~/music && bash cloud/campaigns/v3_search/setup.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."
source cloud/campaigns/v3_search/env.sh

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH
[ -x .venv/bin/python ] || uv venv -q .venv --python 3.12
# the versions of the laptop, where the search was tested
uv pip install -q --python .venv torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
uv pip install -q --python .venv numpy==2.5.5 torchao==0.18.0 transformers==5.27.0 tokenizers==0.23.3 \
    safetensors==0.8.0 mido==1.3.3 pretty_midi tqdm huggingface_hub

.venv/bin/python - <<'PY'
import torch
x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
assert torch.isfinite(x @ x).all()
free, total = torch.cuda.mem_get_info()
print(f'{torch.cuda.get_device_name()}, torch {torch.__version__}, {free / 2**30:.0f} of {total / 2**30:.0f} GB free')
PY

rm -rf results/v3_smoke
"${SEARCH[@]}" --out results/v3_smoke --smoke --draws 50 > setup_smoke.log 2>&1 || { tail -20 setup_smoke.log; exit 1; }
rm -rf results/v3_smoke
echo "SETUP OK. Next: bash cloud/campaigns/v3_search/run.sh start"
