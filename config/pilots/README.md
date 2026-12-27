# config/pilots/

Short runs on the 107M models that settled one question each before a long run. Most are overlays: the header
names the files to load first. In date order:

| File | Date | Question | Outcome |
|---|---|---|---|
| `pilot_mi.py` | 2026-10-02 | Multi-instrument: grow the 107M piano model or train from scratch? | Growing won; `pilot_mi_grown` was the first musicar-S (Hub tag `v1`) and is the base of the caption pilots |
| `text_pilot.py` | 2026-10 | Does the 107M follow captions from a frozen LaBSE through an adapter, and must the trunk train? | It follows weakly, and only with the trunk training (a frozen trunk lost); led to the T2 prefix used since |
| `section_pilot.py` | 2026-10-20 | Section captions, short arms on top of `text_pilot.py`: prefix vs cross-attention, caption lead, slots | Cross-attention null; prefix mode with lead 0 kept |
| `section_long.py` | 2026-10-20 | The prefix arm (A256) for 8,000 it, with oversampled section changes | Null, stopped early; base of the next two |
| `section_long_change.py` | 2026-10-20 | Captions that always name what changed from the previous section | Kept in `section_v2.py` |
| `section_v2.py` | 2026-10-21 | Change-aware section captions on the new label tables | `v2_A0`: holds the first section's style, ignores later section captions |
| `section_forget.py` | 2026-10-22 | Fixes for that forgetting, one per arm | Splicing pieces together fixes it; the recipe (`s50_v2`) went into F1 |
