# rl/: DPO stage

The preference signal for musicar's RL stage (decided 2026-12-21 after `eval/grader_check/`: the open audio graders
catch broken output but can't rank two decent pieces). RL runs once, last, on the caption model; the base stays
untouched. Three pair kinds:

| kind | script | chosen | rejected |
|---|---|---|---|
| self-play, no caption | `real_cont_pairs.py` | the piece's real next notes | the model's own continuation of the same opening (SPIN, Chen et al. 2024) |
| self-play, captioned | `real_cont_pairs.py` (list rows with `caption`) | same, both scored with the piece's caption | same, generated with it |
| caption check | `caption_pairs.py` | best of 4 samples by generation's caption checks | worst of the 4 |

Pieces must be outside musicar-L-caption's training: `select_pieces.py` lists them from GigaMIDI clean validation
(DPO pool) and GigaMIDI held-out validation (eval), near-copy filtered against the trained files (census MinHash).
PDMX / XMIDI / Lakh / MAESTRO are mostly GigaMIDI train (md5 check 2026-12-21): not as DPO data.

| script | |
|---|---|
| `common.py` | teacher-forced scoring (`score_rows`, the forward generation's options match), pairs.npz reader, caption states |
| `select_pieces.py` | piece lists (eval / pool_cap / pool_nocap / check_captions jsonl) |
| `real_cont_pairs.py`, `caption_pairs.py` | pair builders (GPU) |
| `train_dpo.py` | DPO, per-note beta, RPO NLL on chosen, reference log-probs recomputed and cached per pair dir |
| `eval_dpo.py` | drift eval: policy entropy along its own vs real continuations, NLL of real, KL to the reference, repetition, notes/s, early EOS; writes MIDI for listening |
| `sweep.sh`, `sweep_summary.py` | sweep 1: data build + (beta, lr) arms + summary |

pairs.npz:

| array | shape | |
|---|---|---|
| `offsets` | (P + 1,) | opening of pair i = `prompt_tokens[offsets[i]:offsets[i + 1]]` (empty for caption-check pairs) |
| `prompt_tokens` | (sum, 5) | [pitch, velocity, duration, delta, program] (program 128 = drums), token format v0 |
| `chosen`, `rejected` | (P, M, 5) | continuation notes, valid up to `chosen_len` / `rejected_len` |
| `bos` | (P,) | the opening starts the piece: a BOS goes in front |
| `caption` | (P,) | the caption both sides are scored with ('' = none) |
| `ref_chosen`, `ref_rejected` | (P,) | builder's bf16 reference log-probs per note (diagnostic; train_dpo.py recomputes, `ref_<model>.npz`) |

Loss: `-logsigmoid(beta * (d_c - d_r)) - alpha * logp(chosen) / n`, d = (policy - reference) log-prob per note. Per-note
beta ~ summed-DPO beta x notes (beta 50 here ~ 0.1 summed over 512 notes). Knobs and their reading: see
`sweep_summary.py`; reference metrics first (`sweep1/ref`).

Env: `.venv-cuda` + `logs/gen_search/textpkgs` on PYTHONPATH (captions), plus torchao (AdamW8bit) from `.venv`
(`logs/rl/aopkgs`: symlinks to `torchao` and its `dist-info`). Pairs and lists stay private (song data): USB
`musicar/data/dpo/`.

Seen 2026-12-21:
- smoke test: the reference gives the real continuation more log-prob than its own T 1.0 samples, and its entropy
  along its own samples is higher (4.33 vs 3.55 nats / note): drift. On-policy check: rejected log-prob + entropy ~ 0.
- pilot (USB `pilot_l_caption`, PDMX + XMIDI, 171 pairs, 256 notes): ref prefers real 72%, +0.49 nats / note; gap by
  head pitch 45%, duration 24%, velocity 14%, delta 11%, program 6%. Contaminated: ~70-77% of those files are in
  GigaMIDI train. Kept only as a pipeline test.
