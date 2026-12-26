# bench/

Benchmarks: how fast the models train and run on a given machine (`hardware/`), and how good they are next to other
MIDI models (`models/`). Every script runs from the repo root.

## hardware/

| File | What |
|---|---|
| `train_throughput.py` | Training throughput on synthetic batches (forward + backward + optimizer step): notes/s and peak memory per model shape, micro-batch, compile and FP8. Also used by `cloud/setup/preflight.py` and `tests/ci.py` |
| `report.py` | Markdown report of `train_throughput.py --out` files: best configuration per shape, FP8 vs BF16, speed factor against a reference GPU, hours of a planned run |
| `cpu_inference.py` | CPU inference: time to the first note and decode notes/s per model and thread count, plus memory bandwidth (baseline for the Raspberry Pi estimate) |
| `h100.sh` | One-shot run on a rented H100 for the compute request (musicar-L and the 1B / 1.8B shapes, 64 GB cap) |
| `gh200.sh` | One-shot run on a GH200 for the retrain's candidate shapes (0.64-0.96B) |

The `.sh` runners set up their own environment (`cloud/setup/setup_instance.sh` with `ENV_ONLY=1`), need no data or
secrets, and write `logs/<machine>/`. `SMOKE=1` checks a runner in minutes on any GPU.

Planned: inference benchmarks (generation notes/s, time to first note, memory) of the released models across consumer
and data-center GPUs and the Raspberry Pi 5, one runner per machine class, one shared report.

## models/

| File | What |
|---|---|
| `key_card_evals.sh` | The model-card evals of musicar-L-caption v2 (2026-12-10): the text head-to-head (28 captions x 16 pieces) scored with every stored system, and length control at 30 / 60 / 120 s |
- `models/v3_release_evals.sh`: release evals of musicar-L-caption version 3 on the laptop (the two fixed rules, then the card's
  measurements with the shipped presets); `models/v3_pair.py` = the paired MidiCaps comparison, `models/pos_probe.py` = loss by
  position to 8,192 notes.

Planned: a MIDI-model benchmark suite in the manner of LLM benchmark suites: several tasks and metrics (continuation,
text-to-MIDI, piano, structure, preference), every open model including ours on the same prompts, one table. The
pieces exist in `eval/compare/` (head-to-head, CLaMP 3 score, MidiCaps, length and text following) and
`eval/compare/h2h_baselines/` (other labs' models); the runners that tie them together go here.
