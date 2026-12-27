# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""
docs/listen MIDI -> web/public/listen/<name>.json in the engine's note wire format, plus index.json for the page.

The page's mock engine replays these files as event streams, and the home page draws its sample cards from them.
Notes: [onset_s, program, pitch, duration_s, velocity], program 128 = drums, sorted by onset (as the engine sends).

Run from the repository root: .venv/bin/python web/scripts/listen_to_json.py
"""

import json
from pathlib import Path

import pretty_midi

SRC, DST = Path('docs/listen'), Path('web/public/listen')
SAMPLES = [  # (prompt, file, instruments in the result) as in docs/listen/README.md
    ('An epic cinematic soundtrack in C minor at 120 BPM in 4/4 time, led by strings with brass, choir, timpani and drums. It begins quietly in the low register with a sparse texture. After about fifteen seconds the dynamics become loud and the texture thick, and busy drums drive the piece to a loud ending.',
     'cinematic', 'strings · brass · choir · timpani · drums'),
    ('A solemn baroque piece in D minor, Adagio at 66 BPM in 3/4 time, led by harpsichord with violin, cello and recorder. It opens softly in the middle register with a thin texture. After about twenty seconds the texture thickens over the chords Dm, Gm, A7 and Dm, before a quiet, sparse ending.',
     'baroque', 'harpsichord · violin · cello · recorder'),
    ('A relaxing jazz piece in F major at a moderate 110 BPM in 4/4 time, led by piano with double bass and drums. The piano plays thick, soft chords in the middle register over Fmaj7, Dm7, Gm7 and C7. Later the rhythm becomes busier and the melody moves to the high register.',
     'jazz', 'piano · double bass · drums'),
    ('An energetic pop-rock track in E major at 140 BPM, driven by drums, electric bass and distorted guitar with a busy, thick texture.',
     'pop_rock', 'guitar · bass · drums'),
    ('A happy folk tune in D major in 3/4 time at a moderate tempo, led by accordion with acoustic guitar and double bass.',
     'folk', 'accordion · guitar · double bass · banjo'),
    ("Ніжна романтична класична п'єса у фа мажорі: веде скрипка, з арфою та струнними; розріджена фактура й тиха динаміка.",
     'uk_violin', 'violin · harp · strings'),
    ("Тиха, розріджена сольна п'єса для фортепіано в ре мінорі",
     'uk_piano', 'piano'),
    ('Гучна темна метал-композиція в мі мінорі, алегро, 160 уд/хв, розмір 4/4: ударні, гітара з дисторшном та бас-гітара. Щільна, насичена фактура в нижньому регістрі.',
     'uk_metal', 'guitar · bass · drums'),
]


def notes_of(path):
    pm = pretty_midi.PrettyMIDI(str(path))
    notes = [[round(float(n.start), 3), 128 if ins.is_drum else int(ins.program), int(n.pitch),
              round(float(n.end - n.start), 3), int(n.velocity)] for ins in pm.instruments for n in ins.notes]
    return sorted(notes)


def main():
    DST.mkdir(parents=True, exist_ok=True)
    index = []
    for prompt, name, instruments in SAMPLES:
        notes = notes_of(SRC / f'{name}.mid')
        (DST / f'{name}.json').write_text(json.dumps(notes, separators=(',', ':')))
        index.append(dict(name=name, prompt=prompt, instruments=instruments, n_notes=len(notes),
                          duration_s=round(max(n[0] + n[3] for n in notes), 1)))
    (DST / 'index.json').write_text(json.dumps(index, ensure_ascii=False, indent=1))
    print(f'{len(index)} files -> {DST}')


if __name__ == '__main__':
    main()
