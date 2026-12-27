# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
Winner of a DPO sweep by the rule fixed before the results (2026-12-21): an arm passes when
  - NLL of the real continuations rises by at most --max-nll (0.02 nats / note) over the reference,
  - repetition of its own continuations stays at or below the real ones' (rep_own <= rep_real),
  - its notes / s stay within 15% of the real ones';
the winner is the passing arm with the smallest |drift| (own - real entropy per note), and only if that is below
the reference's |drift|. Prints the arm name or 'none'; writes <sweep>/pick.md.

    python rl/pick_winner.py <sweep dir>
"""

import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('sweep')
p.add_argument('--max-nll', type=float, default=0.02)
p.add_argument('--nps-tol', type=float, default=0.15)
a = p.parse_args()
d = Path(a.sweep)
ref = json.loads((d / 'ref' / 'eval.json').read_text())
rows, best = [], None
for arm in sorted(x for x in d.iterdir() if x.is_dir() and x.name != 'ref' and (x / 'eval.json').exists()):
    e = json.loads((arm / 'eval.json').read_text())
    checks = dict(nll=e['nll_real'] - ref['nll_real'] <= a.max_nll, rep=e['rep_own'] <= e['rep_real'],
                  nps=abs(e['nps_own'] / e['nps_real'] - 1) <= a.nps_tol, drift=abs(e['drift']) < abs(ref['drift']))
    ok = all(checks.values())
    rows.append(f"| {arm.name} | {e['drift']:+.3f} | {e['nll_real'] - ref['nll_real']:+.3f} | {e['rep_own']:.3f} / "
                f"{e['rep_real']:.3f} | {e['nps_own']:.1f} / {e['nps_real']:.1f} | "
                f"{', '.join(k for k, v in checks.items() if not v) or 'pass'} |")
    if ok and (best is None or abs(e['drift']) < best[1]):
        best = (arm.name, abs(e['drift']))
lines = [f"# Pick: {best[0] if best else 'none'}", '',
         f"reference: drift {ref['drift']:+.3f}, NLL real {ref['nll_real']:.3f}, rep own / real {ref['rep_own']:.3f} / "
         f"{ref['rep_real']:.3f}, nps own / real {ref['nps_own']:.1f} / {ref['nps_real']:.1f}", '',
         '| arm | drift | NLL real - ref | rep own / real | nps own / real | fails |', '|---|---|---|---|---|---|'] + rows
(d / 'pick.md').write_text('\n'.join(lines) + '\n')
print(best[0] if best else 'none')
