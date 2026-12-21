# cloud/campaigns/encoders/: encoder comparison (2026-12-09/10)

The F1 caption phase (`config/f1/f1_cap.py` + `f1_enc.py`) from the long run's final weights, once per text encoder,
then the evals per arm; results to `<user>/enc-results` after every arm. Arms (`ARMS`): `labse` (frozen, the previous
setup), `labse_t2` (top 2 layers trained), `clamp3_t2` (CLaMP 3's text tower), `qwen3e_t3` (Qwen3-Embedding-0.6B), and
the `<arm>_key` variants with transposition and the key name moved with it (the key fix). The header of `enc_all.sh`
has every option.

Outcome: `clamp3_t2_key` was released as musicar-L-caption v2 (2026-12-10). Its model-card evals that `enc_all.sh`
does not run are `bench/models/key_card_evals.sh`.

Run (after `cloud/setup/setup_instance.sh` with the F1 stores, then from the laptop `cloud/run/f1_ship.sh code` and
`cloud/run/enc_ship.sh`):

    setsid nohup bash cloud/campaigns/encoders/enc_all.sh > logs/enc_all.log 2>&1 < /dev/null &

`heal.sh`: a healing pass after v2's caption phase (`config/f1/f1_heal.py`: 300 it at block 2048 from
`clamp3_t2_key`, low LR), then the card evals. It brought the held-out CE at block 2048 back from 1.914 to 1.891 and
fixed the 60 s length miss (v2: 56% of pieces within 20% of the asked length, v1 81%), but was not shipped: the
unhealed arm was released and the healed arm's MidiCaps / text evals were stopped. It is the known fix if a caption
phase again costs CE or length control.

For a new encoder search, start from `cloud/run/r0_caption.sh` (R0): it is this harness extended with caption-path arms,
a dashboard and the F1 weights from the Hub.
