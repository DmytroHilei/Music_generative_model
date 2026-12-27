# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Table of a DPO sweep directory: per arm the last held-out pair eval of train_dpo.py (log.jsonl) and the drift eval
(eval.json, rl/eval_dpo.py); 'ref' = the reference model. Writes <dir>/summary.md.

    python rl/sweep_summary.py <sweep dir>
"""

import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
COLS = [('acc', 'pair acc'), ('dc', 'd chosen'), ('dr', 'd rejected'), ('nll', 'NLL chosen')]
EV = [('drift', 'drift'), ('ent_own', 'ent own'), ('ent_real', 'ent real'), ('nll_real', 'NLL real'), ('kl', 'KL'),
      ('rep_own', 'rep own'), ('rep_real', 'rep real'), ('early_eos', 'early EOS'), ('nps_own', 'nps own'),
      ('nps_real', 'nps real')]
lines = ['| arm | ' + ' | '.join(n for _, n in COLS + EV) + ' |', '|---|' + '---|' * (len(COLS) + len(EV))]
for arm in sorted(p for p in d.iterdir() if p.is_dir()):
    ev = [json.loads(line) for line in open(arm / 'log.jsonl') if '"eval"' in line] if (arm / 'log.jsonl').exists() \
        else []
    last = ev[-1] if ev else {}
    e = json.loads((arm / 'eval.json').read_text()) if (arm / 'eval.json').exists() else {}
    cell = lambda r, k: f'{r[k]:.3f}' if isinstance(r.get(k), float) else '–'  # noqa: E731
    lines.append(f'| {arm.name} | ' + ' | '.join(cell(last, k) for k, _ in COLS) + ' | ' +
                 ' | '.join(cell(e, k) for k, _ in EV) + ' |')
lines += ['', 'pair acc / d / NLL: held-out pairs at the end of training (d = policy - reference, nats per note). '
          'drift = ent own - ent real (target: towards 0 from above without rep own rising above rep real); '
          'NLL real must not rise much; KL = to the reference on own samples.']
(d / 'summary.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
