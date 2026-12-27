# Silences in the MidiCaps first 200 (pretty_midi note times, whole files)

| system | files | opening > 1 s | opening > 3 s | inside gap > 4 s | inside gap > 8 s | longest inside gap (median) |
|---|---|---|---|---|---|---|
| real files | 200 | 0.48 | 0.14 | 0.01 | 0.01 | 0.26 s |
| v3, caption_v3 | 200 | 0.00 | 0.00 | 0.00 | 0.00 | 0.26 s |
| v2, caption_v2 0.3.10 | 200 | 0.00 | 0.00 | 0.00 | 0.00 | 0.38 s |
| MIDI-LLM | 200 | 0.10 | 0.03 | 0.01 | 0.01 | 0.13 s |
| Text2midi | 198 | 0.00 | 0.00 | 0.00 | 0.00 | 0.33 s |
