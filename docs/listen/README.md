# Listen: musicar text-to-MIDI samples

Pieces written by [musicar-L-caption](https://huggingface.co/Dimitri-206265/musicar-L-caption) version 3 from a text
prompt alone: no notes are borrowed from existing music.

| prompt | listen | instruments in the result |
|---|---|---|
| An epic cinematic soundtrack in C minor at 120 BPM in 4/4 time, led by strings with brass, choir, timpani and drums. It begins quietly in the low register with a sparse texture. After about fifteen seconds the dynamics become loud and the texture thick, and busy drums drive the piece to a loud ending. | [MP3](cinematic.mp3) · [MIDI](cinematic.mid) | strings, brass, choir, timpani, drums |
| A solemn baroque piece in D minor, Adagio at 66 BPM in 3/4 time, led by harpsichord with violin, cello and recorder. It opens softly in the middle register with a thin texture. After about twenty seconds the texture thickens over the chords Dm, Gm, A7 and Dm, before a quiet, sparse ending. | [MP3](baroque.mp3) · [MIDI](baroque.mid) | harpsichord, violin, cello, recorder |
| A relaxing jazz piece in F major at a moderate 110 BPM in 4/4 time, led by piano with double bass and drums. The piano plays thick, soft chords in the middle register over Fmaj7, Dm7, Gm7 and C7. Later the rhythm becomes busier and the melody moves to the high register. | [MP3](jazz.mp3) · [MIDI](jazz.mid) | piano, double bass, drums |
| An energetic pop-rock track in E major at 140 BPM, driven by drums, electric bass and distorted guitar with a busy, thick texture. | [MP3](pop_rock.mp3) · [MIDI](pop_rock.mid) | guitar, bass, drums |
| A happy folk tune in D major in 3/4 time at a moderate tempo, led by accordion with acoustic guitar and double bass. | [MP3](folk.mp3) · [MIDI](folk.mid) | accordion, guitar, double bass, banjo |
| Ніжна романтична класична п'єса у фа мажорі: веде скрипка, з арфою та струнними; розріджена фактура й тиха динаміка. | [MP3](uk_violin.mp3) · [MIDI](uk_violin.mid) | violin, harp, strings |
| Тиха, розріджена сольна п'єса для фортепіано в ре мінорі | [MP3](uk_piano.mp3) · [MIDI](uk_piano.mid) | piano |
| Гучна темна метал-композиція в мі мінорі, алегро, 160 уд/хв, розмір 4/4: ударні, гітара з дисторшном та бас-гітара. Щільна, насичена фактура в нижньому регістрі. | [MP3](uk_metal.mp3) · [MIDI](uk_metal.mid) | guitar, bass, drums |

Settings: preset `caption_v3`, `length_seconds=60`. Each piece was picked by ear from several takes; no hand editing.
The MP3s are rendered by FluidSynth with the FluidR3 General MIDI soundfont.

Licence: CC BY-NC-SA 4.0, as the models.
