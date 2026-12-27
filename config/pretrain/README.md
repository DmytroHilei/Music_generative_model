# config/pretrain/

Pretraining from scratch. In date order:

| File | Date | What | Outcome |
|---|---|---|---|
| `pretrain.py` | 2026-09 | The first piano setup on MAESTRO (+ GiantMIDI): base of `config/smoke.py` | Superseded |
| `ladder.py` | 2026-09-29 | Scaling ladder S / M / L / XL (6M-65M) at one token budget; also the optimizer comparisons (Muon vs AdamW) | Muon at LR 1e-3 became the default |
| `big.py` | 2026-09-29 | 107M solo-piano run (~14 h, 2.33B notes), compute-optimal size from the ladder | The earlier piano model (`big_107M`), not public any more |
| `abl_2048.py` | 2026-10-03 | Checks before the long run at 42M and 2048 context: block variants, LR, an iso-FLOP triple | New block (RMSNorm + SwiGLU + QK-norm) adopted |
| `abl_2048_local.py` | 2026-10-23 | `abl_2048.py` on the stores on the laptop | Recipe of the Muon and block ablations, `tools/sweeps/muon_ab.py` |
| `long_450m.py` | 2026-10 | The long multi-instrument run on a rented RTX 5090 (8.3B notes). Launched only through `cloud/run/launch.sh` | Released as musicar-L |
| `rehearsal.py` | 2026-10 | `long_450m.py` with a tiny model and fast saves: tests the cloud pipeline end to end in minutes | Tool, kept |
| `scale_ladder.py` | 2026-11-17 | Laptop scaling ladder with `long_450m.py`'s recipe (size x notes seen), driven by `tools/sweeps/scale_ladder.py` | Input to the scaling study |
