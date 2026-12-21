# Real-continuation DPO pairs

The preference signal for musicar's RL stage (decided 2026-12-21 after `eval/grader_check/`: the open audio graders
catch broken output but can't rank two decent pieces). A pair = the same opening of a real piece; chosen = its real
next notes, rejected = the model's own continuation (SPIN, Chen et al. 2024: self-play fine-tuning against the data).

`real_cont_pairs.py` builds them (GPU; see its docstring for the options and checks). Format of `<out>/pairs.npz`:

| array | shape | |
|---|---|---|
| `offsets` | (P + 1,) | opening of pair i = `prompt_tokens[offsets[i]:offsets[i + 1]]` |
| `prompt_tokens` | (sum, 5) | [pitch, velocity, duration, delta, program] (program 128 = drums), token format v0 |
| `chosen`, `rejected` | (P, M, 5) | the M continuation notes |
| `bos` | (P,) | the opening starts the piece: a BOS goes in front |
| `ref_chosen`, `ref_rejected` | (P,) | summed log-prob of the M notes under the reference model, all heads, drum durations masked, window condition 'none', no caption |
| `copy` | (P,) | share of positions where rejected plays the chosen's pitch at the same onset step (pairs >= 0.8 dropped) |

`pairs.jsonl`: source, name, start, seed per pair. `summary.md`: counts, reference nats per note, how often the
reference already prefers chosen.

DPO step with these pairs (to write; post-pretraining, 5090 or laptop): policy log-probs of both sides with the
same teacher-forced forward as `ref_logprob`, loss `-logsigmoid(beta * ((pc - ref_c) - (pr - ref_r)))`, plus a
weighted NLL on chosen (RPO / DPO+SFT) because plain DPO tends to lower the chosen's likelihood too; KL to the
reference via beta (start 0.1). SPIN-style rounds: after a round, rebuild the rejected side with the new policy.

Seen 2026-12-21 (smoke test, 8 pairs): the reference model gives the real continuation more log-prob than its own
T 1.0 samples in every pair; along its own samples its entropy per note is higher (4.33 vs 3.55 nats), i.e. its
continuations drift into states it is unsure about. On-policy check: rejected log-prob + entropy ~ 0 per pair.
Pilot (USB `musicar/data/dpo/pilot_l_caption`, musicar-L-caption, 100 prompts PDMX + XMIDI, 2 samples): 171 pairs,
no prompt mismatches or copies; the reference prefers chosen in 72% (PDMX 85%, XMIDI 63%), gap +0.49 nats / note.
PDMX lost files to the 384-note minimum before its n_notes filter (fixed after the pilot).
