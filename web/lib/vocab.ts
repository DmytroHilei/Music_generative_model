// Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
// The words of the captions the model was trained on: the home page's blocks, the example captions, the random prompt and
// the composer's checks. The captions are free text of three lengths (about 9, 22 and 56 words) that name dynamics, tempo,
// genre, key, lead and other instruments, texture, register, metre, chords and how the sections change. Words they hardly
// ever use (walking bass, arpeggio, counterpoint, crescendo) are left out: the model has not learned them.

import type { Key, Lang } from './i18n';

const R = <T,>(a: T[]) => a[Math.floor(Math.random() * a.length)];

export type Level = 'short' | 'medium' | 'rich';
export const LEVELS: { id: Level; label: Key }[] = [
  { id: 'short', label: 'short' }, { id: 'medium', label: 'descriptive' }, { id: 'rich', label: 'rich' },
];

// written for the page in the style of the training captions; musicar-L-caption version 3 follows each of them
export const EXAMPLES: Record<Lang, Record<Level, string[]>> = {
  en: {
    short: [
      'Soft, sparse solo piano piece in D minor',
      'Loud, fast rock with distorted guitar and drums',
      'Gentle acoustic guitar and flute in G major',
      'Dark cinematic strings and choir in C minor',
    ],
    medium: [
      'A gentle, romantic classical piece in F major, led by violin with harp and strings, with a sparse texture and soft dynamics throughout.',
      'An energetic pop-rock track in E major at 140 BPM, driven by drums, electric bass and distorted guitar with a busy, thick texture.',
      'A quiet jazz piece in C minor at a slow tempo, led by saxophone over electric piano, double bass and soft drums.',
      'A happy folk tune in D major in 3/4 time at a moderate tempo, led by accordion with acoustic guitar and double bass.',
    ],
    rich: [
      'A solemn baroque piece in D minor, Adagio at 66 BPM in 3/4 time, led by harpsichord with violin, cello and recorder. It opens softly in the middle register with a thin texture. After about twenty seconds the texture thickens over the chords Dm, Gm, A7 and Dm, before a quiet, sparse ending.',
      'An epic cinematic soundtrack in C minor at 120 BPM in 4/4 time, led by strings with brass, choir, timpani and drums. It begins quietly in the low register with a sparse texture. After about fifteen seconds the dynamics become loud and the texture thick, and busy drums drive the piece to a loud ending.',
      'A relaxing jazz piece in F major at a moderate 110 BPM in 4/4 time, led by piano with double bass and drums. The piano plays thick, soft chords in the middle register over Fmaj7, Dm7, Gm7 and C7. Later the rhythm becomes busier and the melody moves to the high register.',
      'A dreamy electronic piece in A minor at 100 BPM in 4/4 time, with synth pad, electric bass and drums. It starts with a thin texture and soft dynamics; then a synth lead enters in the high register over the chords Am, F, C and G. The middle section is busy and loud, and the ending is sparse.',
      'A loud, dark metal track in E minor, Allegro at 160 BPM in 4/4 time, driven by drums, distorted guitar and electric bass. The texture is thick and busy in the low register. Around the middle the rhythm becomes sparse for a few seconds, then the full band returns.',
    ],
  },
  uk: {
    short: [
      "Тиха, розріджена сольна п'єса для фортепіано в ре мінорі",
      'Швидкий гучний рок з електрогітарою та ударними',
      'Ніжна акустична гітара та флейта в соль мажорі',
      'Темний саундтрек зі струнними та хором у до мінорі',
    ],
    medium: [
      "Ніжна романтична класична п'єса у фа мажорі: веде скрипка, з арфою та струнними; розріджена фактура й тиха динаміка.",
      'Енергійна поп-рок композиція в мі мажорі, 140 уд/хв: ударні, бас-гітара та гітара з дисторшном, щільна й насичена фактура.',
      "Тиха повільна джазова композиція в до мінорі: веде саксофон, з електропіаніно, контрабасом та м'якими ударними.",
      'Весела фолк-композиція в ре мажорі, розмір 3/4, помірний темп: веде акордеон, з акустичною гітарою та контрабасом.',
    ],
    rich: [
      "Урочиста класична п'єса в стилі бароко, ре мінор, адажіо, 66 уд/хв, розмір 3/4: веде клавесин, зі скрипкою, віолончеллю та блокфлейтою. Починається тихо, у середньому регістрі, з тонкою фактурою; приблизно через двадцять секунд фактура стає щільною, а завершення тихе й розріджене.",
      "Епічний кінематографічний саундтрек у до мінорі, 120 уд/хв, розмір 4/4. Починається тихо: струнні та литаври в нижньому регістрі. Приблизно через п'ятнадцять секунд вступають ударні, мідні духові та хор, динаміка стає гучною, а фактура щільною.",
      "Розслаблена джазова п'єса у фа мажорі, помірний темп 110 уд/хв, розмір 4/4: веде фортепіано, з контрабасом та ударними. Тихі щільні акорди в середньому регістрі; пізніше ритм пожвавлюється, а мелодія переходить у верхній регістр.",
      'Мрійлива електронна композиція в ля мінорі, 100 уд/хв, розмір 4/4: синтезаторний фон, бас-гітара та ударні. Починається тихо, з тонкою фактурою; далі у верхньому регістрі вступає лід-синтезатор. Середина гучна й насичена, а кінець розріджений.',
      'Гучна темна метал-композиція в мі мінорі, алегро, 160 уд/хв, розмір 4/4: ударні, гітара з дисторшном та бас-гітара. Щільна, насичена фактура в нижньому регістрі.',
    ],
  },
};

export type Field = 'mood' | 'genre' | 'tempo' | 'inst' | 'key' | 'dynamics' | 'texture' | 'register' | 'metre' | 'bpm';
type Single = Exclude<Field, 'inst'>;
// id: how an English caption says it; uk: the Ukrainian block; form: how a Ukrainian caption says it (adjectives agree with
// «композиція», instruments follow «з»); stem: what parse finds in Ukrainian text; chip: a shorter English block
type Word = { id: string; uk: string; form: string; stem: string; chip?: string };
const w = (id: string, uk: string, form: string, stem: string, chip?: string): Word => ({ id, uk, form, stem, chip });
const adj = (id: string, uk: string, stem: string) => w(id, uk, uk, stem);
const same = (id: string, uk = id) => w(id, uk, uk, uk);

// any: every value of the field a caption can hold, not only the blocks' (a key, a metre, a tempo in BPM)
type Row = { field: Field; label: Key; words: Word[]; more?: boolean; any?: RegExp };
export const INGREDIENTS: Row[] = [
  { field: 'mood', label: 'Mood', words: [
    adj('gentle', 'ніжна', 'ніжн'), adj('happy', 'весела', 'весел'), adj('energetic', 'енергійна', 'енергійн'),
    adj('romantic', 'романтична', 'романтичн'), adj('dark', 'темна', 'темн'), adj('epic', 'епічна', 'епічн'),
    adj('dreamy', 'мрійлива', 'мрійлив'), adj('meditative', 'медитативна', 'медитативн'),
  ] },
  { field: 'genre', label: 'Genre', words: [
    w('pop', 'поп', 'поп-композиція', 'поп'), w('rock', 'рок', 'рок-композиція', 'рок'),
    w('classical', 'класика', 'класична композиція', 'класи[чк]'), w('jazz', 'джаз', 'джазова композиція', 'джаз'),
    w('folk', 'фолк', 'фолк-композиція', 'фолк'), w('electronic', 'електроніка', 'електронна композиція', 'електронн|електроніка'),
    w('soundtrack', 'саундтрек', 'саундтрек-композиція', 'саундтрек'), w('metal', 'метал', 'метал-композиція', 'метал'),
  ] },
  { field: 'tempo', label: 'Tempo', words: [
    adj('slow', 'повільна', 'повільн'), adj('moderate', 'помірна', 'помірн'), adj('fast', 'швидка', 'швидк'),
  ] },
  { field: 'inst', label: 'Instruments', words: [
    w('piano', 'фортепіано', 'фортепіано', 'фортепіано|піаніно'), w('electric piano', 'електропіаніно', 'електропіаніно', 'електропіаніно'),
    w('acoustic guitar', 'акустична гітара', 'акустичною гітарою', 'акустичн[а-яіїє]* гітар'),
    w('electric guitar', 'електрогітара', 'електрогітарою', 'електрогітар'),
    w('distorted guitar', 'гітара з дисторшном', 'гітарою з дисторшном', 'гітар[а-яіїє]* з дисторшном'),
    w('electric bass', 'бас-гітара', 'бас-гітарою', 'бас-гітар'), w('double bass', 'контрабас', 'контрабасом', 'контрабас'),
    w('drums', 'ударні', 'ударними', 'ударн|барабан'), w('strings', 'струнні', 'струнними', 'струнн'),
    w('violin', 'скрипка', 'скрипкою', 'скрипк'), w('flute', 'флейта', 'флейтою', 'флейт'),
    w('saxophone', 'саксофон', 'саксофоном', 'саксофон'), w('trumpet', 'труба', 'трубою', 'труб[аоиу]'),
    w('choir', 'хор', 'хором', 'хор(?:ом|у)?(?![а-щьюяґєії])'), w('harp', 'арфа', 'арфою', 'арф'),
    w('harpsichord', 'клавесин', 'клавесином', 'клавесин'),
  ] },
  { field: 'key', label: 'Key', any: /[A-G](?:b|#|-flat|-sharp)? (?:major|minor)(?! key)|(?:[ув] )?(?:до|ре|мі|фа|соль|ля|сі)(?:-(?:дієз|бемоль))? (?:мажор|мінор)і?/, words: [
    w('C major', 'до мажор', 'в до мажорі', 'до мажор'), w('G major', 'соль мажор', 'в соль мажорі', 'соль мажор'),
    w('F major', 'фа мажор', 'у фа мажорі', 'фа мажор'), w('D major', 'ре мажор', 'в ре мажорі', 'ре мажор'),
    w('A minor', 'ля мінор', 'в ля мінорі', 'ля мінор'), w('E minor', 'мі мінор', 'в мі мінорі', 'мі мінор'),
    w('D minor', 'ре мінор', 'в ре мінорі', 'ре мінор'), w('C minor', 'до мінор', 'в до мінорі', 'до мінор'),
  ] },
  { field: 'dynamics', label: 'Dynamics', more: true, words: [adj('soft', 'тиха', 'тих'), adj('loud', 'гучна', 'гучн')] },
  { field: 'texture', label: 'Texture', more: true, words: [
    w('sparse texture', 'розріджена', 'розріджена фактура', 'розріджен', 'sparse'), w('thin texture', 'тонка', 'тонка фактура', 'тонк', 'thin'),
    w('thick texture', 'щільна', 'щільна фактура', 'щільн', 'thick'), w('busy texture', 'насичена', 'насичена фактура', 'насичен', 'busy'),
  ] },
  { field: 'register', label: 'Register', more: true, words: [
    w('low register', 'нижній', 'нижній регістр', 'нижн[а-яіїє]+ регістр', 'low'),
    w('middle register', 'середній', 'середній регістр', 'середн[а-яіїє]+ регістр', 'middle'),
    w('high register', 'верхній', 'верхній регістр', 'верхн[а-яіїє]+ регістр', 'high'),
  ] },
  { field: 'metre', label: 'Metre', more: true, any: /\d{1,2}\/(?:2|4|8|16)(?!\d)/, words: [same('4/4'), same('3/4'), same('6/8')] },
  { field: 'bpm', label: 'BPM', more: true, any: /\d{2,3} ?(?:BPM|bpm|уд\/хв)/, words: [
    same('70 BPM', '70 уд/хв'), same('100 BPM', '100 уд/хв'), same('120 BPM', '120 уд/хв'), same('150 BPM', '150 уд/хв'),
  ] },
];
export const chipLabel = (x: Word, lang: Lang) => (lang === 'uk' ? x.uk : x.chip ?? x.id);

export type Selection = Record<Single, string | null> & { inst: string[] };

const row = (f: Field) => INGREDIENTS.find((r) => r.field === f)!;
// a word as whole words (an 's' may follow), in English or Ukrainian; keys keep their capital, so 'a minor key' is not
// A minor. Groups 1 / 2: the character before it (no lookbehind: older iPhones don't have it)
const finder = (f: Field, x: Word) =>
  new RegExp(`(^|[^a-z0-9])${x.id}s?(?![a-z0-9]${f === 'key' ? '| key' : ''})|(^|[^а-щьюяґєії'’])(?:${x.stem})`, f === 'key' ? 'g' : 'gi');

// the field's blocks in the text, in the order they stand there (the first instrument leads)
function found(text: string, f: Field): string[] {
  let left = text; // the longest names first, blanked out: 'electric piano' is not a piano
  const at = new Map<string, number>();
  for (const x of [...row(f).words].sort((a, b) => b.id.length - a.id.length)) {
    left = left.replace(finder(f, x), (hit, ...rest) => {
      const pos = rest.find((v) => typeof v === 'number') as number;
      at.set(x.id, Math.min(at.get(x.id) ?? Infinity, pos));
      return ' '.repeat(hit.length);
    });
  }
  return [...at.keys()].sort((a, b) => at.get(a)! - at.get(b)!);
}

const SINGLES = INGREDIENTS.map((r) => r.field).filter((f): f is Single => f !== 'inst');

// the blocks a prompt already has, in either language (a block clicked after switching language keeps the others)
export function parse(text: string): Selection {
  const sel = { inst: found(text, 'inst') } as Selection;
  for (const f of SINGLES) sel[f] = found(text, f)[0] ?? null;
  return sel;
}

const joinAnd = (xs: string[], and = 'and') => (xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} ${and} ${xs[xs.length - 1]}`);
const an = (s: string) => (/^[aeiou]/i.test(s) ? 'An ' : 'A ') + s;
const some = (xs: (string | null | false | undefined)[]) => xs.filter(Boolean) as string[];

// «зі» before two consonants: зі скрипкою, зі струнними
const withUk = (x: string) => (/^с[кт]/.test(x) ? 'зі ' : 'з ') + x;

function buildUk(sel: Selection): string {
  const word = (f: Field, id: string | null) => row(f).words.find((x) => x.id === id);
  const form = (f: Single) => word(f, sel[f])?.form;
  if (!sel.inst.length && SINGLES.every((f) => !sel[f])) return '';
  const adjs = some([form('dynamics'), form('tempo'), form('mood')]).join(', ');
  let s = some([adjs, form('genre') ?? 'композиція', form('key')]).join(' ');
  s = some([s, form('bpm'), sel.metre && `розмір ${sel.metre}`]).join(', ');
  if (sel.inst.length) {
    const lead = word('inst', sel.inst[0])!.uk;
    s += `: ${/і$/.test(lead) ? 'ведуть' : 'веде'} ${lead}`;
    if (sel.inst.length > 1) s += `, ${withUk(joinAnd(sel.inst.slice(1).map((i) => word('inst', i)!.form), 'та'))}`;
  }
  const more = some([form('texture'), form('register')]).join(', ');
  const up = (x: string) => x[0].toUpperCase() + x.slice(1);
  return more ? `${up(s)}. ${up(more)}.` : up(s);
}

export function build(sel: Selection, lang: Lang): string {
  if (lang === 'uk') return buildUk(sel);
  if (!sel.inst.length && SINGLES.every((f) => !sel[f])) return '';
  let s = an(some([some([sel.dynamics, sel.tempo, sel.mood]).join(', '), sel.genre, 'piece']).join(' '));
  s += some([sel.key && ` in ${sel.key}`, sel.bpm && ` at ${sel.bpm}`, sel.metre && ` in ${sel.metre} time`]).join('');
  if (sel.inst.length) s += `, led by ${sel.inst[0]}`;
  if (sel.inst.length > 1) s += ` with ${joinAnd(sel.inst.slice(1))}`;
  if (sel.texture) return `${s}. It has a ${sel.texture}${sel.register ? ` in the ${sel.register}` : ''}.`;
  return sel.register ? `${s}. It stays in the ${sel.register}.` : s;
}

// what a block adds at the end of a prompt written by hand
function phrase(f: Field, x: Word, lang: Lang): string {
  if (lang === 'uk') return f === 'inst' ? withUk(x.form) : f === 'metre' ? `розмір ${x.id}` : x.form;
  if (f === 'inst') return `with ${x.id}`;
  if (f === 'key') return `in ${x.id}`;
  if (f === 'register') return `in the ${x.id}`;
  if (f === 'metre') return `in ${x.id} time`;
  if (f === 'bpm') return `at ${x.id}`;
  return f === 'texture' ? `with a ${x.id}` : x.id;
}

// `old` in the text -> `next`, with its capital and the right a / an before it
function swap(text: string, old: string, next: string): string {
  const to = /^[A-ZА-ЯІЇЄҐ]/.test(old) ? next[0].toUpperCase() + next.slice(1) : next;
  const at = text.indexOf(old);
  const before = text.slice(0, at).replace(/\b([Aa])n? $/, (_, a) => a + (/^[aeiou]/i.test(to) ? 'n ' : ' '));
  return before + to + text.slice(at + old.length);
}
const root = (x: Word) => /^[а-щьюяґєії]+/.exec(x.stem)?.[0] ?? '';

// A block clicked: text made of blocks is built again; a prompt written by hand (or an example) keeps its words: the block
// takes the place of the value the prompt has, or is added at the end, and a block that is on stays on (edit the words).
export function toggle(text: string, field: Field, id: string, lang: Lang): string {
  const sel = parse(text);
  const on = field === 'inst' ? sel.inst.includes(id) : sel[field] === id;
  const now = text.trim();
  if (!now || now === build(sel, 'en') || now === build(sel, 'uk')) {
    if (field === 'inst') sel.inst = on ? sel.inst.filter((x) => x !== id) : [...sel.inst, id];
    else sel[field] = on ? null : id;
    return build(sel, lang);
  }
  if (on) return text;
  const { words, any } = row(field);
  const x = words.find((y) => y.id === id)!;
  if (field !== 'inst') {
    const had = any?.exec(now)?.[0];
    if (had) return swap(now, had, /[а-яіїєґ]/i.test(had) ? x.form : x.id);
    const old = words.find((y) => y.id === sel[field]);
    if (old) {
      const en = new RegExp(`\\b${old.id}\\b`, 'i').exec(now)?.[0];
      if (en) return swap(now, en, x.id);
      const uk = field !== 'genre' && new RegExp(root(old), 'i').exec(now)?.[0]; // the ending stays: повільн|ий -> швидк|ий
      if (uk) return swap(now, uk, root(x));
    }
  }
  const end = /[.!?]$/.exec(now)?.[0] ?? '';
  return `${now.slice(0, now.length - end.length)}, ${phrase(field, x, lang)}${end}`;
}

// instruments that go together, for the random prompt
const BANDS: Record<string, string[][]> = {
  pop: [['piano', 'electric bass', 'drums'], ['acoustic guitar', 'strings', 'drums'], ['electric piano', 'electric bass', 'drums']],
  rock: [['electric guitar', 'electric bass', 'drums'], ['distorted guitar', 'electric bass', 'drums']],
  classical: [['piano'], ['violin', 'strings'], ['harpsichord', 'violin'], ['flute', 'harp', 'strings']],
  jazz: [['piano', 'double bass', 'drums'], ['saxophone', 'electric piano', 'double bass', 'drums'], ['trumpet', 'piano', 'double bass']],
  folk: [['acoustic guitar', 'flute'], ['acoustic guitar', 'violin', 'double bass']],
  electronic: [['electric piano', 'electric bass', 'drums'], ['strings', 'electric bass', 'drums']],
  soundtrack: [['strings', 'choir'], ['piano', 'strings'], ['harp', 'strings', 'choir']],
  metal: [['distorted guitar', 'electric bass', 'drums']],
};
const MOODS: Record<string, string[]> = {
  pop: ['gentle', 'happy', 'energetic', 'romantic'], rock: ['energetic', 'happy', 'dark', 'epic'],
  classical: ['gentle', 'romantic', 'energetic', 'dark', 'epic'], jazz: ['gentle', 'happy', 'energetic', 'romantic'],
  folk: ['gentle', 'happy', 'energetic', 'romantic'], electronic: ['happy', 'energetic', 'dark', 'epic', 'dreamy', 'meditative'],
  soundtrack: ['gentle', 'happy', 'energetic', 'romantic', 'dark', 'epic', 'dreamy', 'meditative'], metal: ['dark', 'energetic', 'epic'],
};
const MAJOR = ['C major', 'G major', 'F major', 'D major'], MINOR = ['A minor', 'E minor', 'D minor', 'C minor'];
// words that don't go together, from pairs the training captions seldom have and from plain sense; each pair stands once
const CLASH: Record<string, string[]> = {
  gentle: ['fast', '150 BPM', 'loud', 'thick texture', 'busy texture'],
  romantic: ['fast', '150 BPM', 'loud', 'busy texture'],
  meditative: ['fast', '120 BPM', '150 BPM', 'loud', 'busy texture'],
  dreamy: ['fast', '150 BPM', 'loud'],
  happy: ['slow', '70 BPM', ...MINOR],
  energetic: ['slow', '70 BPM', 'soft', 'sparse texture', 'thin texture'],
  epic: ['soft', 'thin texture'],
  dark: MAJOR,
  metal: ['slow', '70 BPM', '100 BPM', 'soft', 'sparse texture', 'thin texture', 'high register', '3/4', '6/8', ...MAJOR],
  rock: ['slow', '70 BPM', 'soft', 'high register', '3/4', '6/8'],
  pop: ['low register', '3/4', '6/8'],
  electronic: ['low register', '3/4', '6/8'],
  jazz: ['low register', '6/8'],
  soft: ['thick texture', 'busy texture'],
  loud: ['sparse texture', 'thin texture'],
  slow: ['busy texture'],
  '70 BPM': ['busy texture'],
  'high register': ['electric bass', 'double bass'],
  'low register': ['flute', 'violin', 'trumpet', 'harp'],
};
const clash = (a: string, b: string) => !!(CLASH[a]?.includes(b) || CLASH[b]?.includes(a));

// 45% an example, else blocks drawn one after another, each among the values that go with the ones before it
export function randomPrompt(lang: Lang): string {
  if (Math.random() < 0.45) return R(EXAMPLES[lang][R<Level>(['short', 'medium', 'rich', 'rich'])]);
  const genre = R(Object.keys(BANDS)), inst = R(BANDS[genre]), mood = R(MOODS[genre]);
  const said = [genre, mood, ...inst];
  const pick = (f: Single, p = 1) => {
    const fit = row(f).words.map((x) => x.id).filter((id) => !said.some((s) => clash(s, id)));
    if (!fit.length || Math.random() >= p) return null;
    said.push(R(fit));
    return said[said.length - 1];
  };
  const key = pick('key'), bpm = pick('bpm', 0.35);
  return build({
    genre, inst, mood, key, bpm, tempo: bpm ? null : pick('tempo', 0.7), dynamics: pick('dynamics', 0.5),
    texture: pick('texture', 0.5), register: pick('register', 0.3), metre: pick('metre', 0.3),
  }, lang);
}

// what the composer checks for (English and Ukrainian word stems)
const CHECKS: Record<string, string[]> = {
  mood: ['gentle', 'happy', 'energetic', 'romantic', 'dark', 'epic', 'dream', 'meditative', 'calm', 'sad', 'lively', 'tense', 'warm', 'quiet', 'relax', 'solemn', 'cinematic', 'bright', 'ніжн', 'весел', 'енергійн', 'романтичн', 'темн', 'епічн', 'мрійлив', 'медитативн', 'спокійн', 'сумн', 'жвав', 'напружен', 'тепл', 'лагідн', 'розслаблен', 'урочист', 'кінематографічн'],
  tempo: ['slow', 'fast', 'mid-tempo', 'moderate', 'bpm', 'allegro', 'adagio', 'andante', 'повільн', 'швидк', 'помірн', 'уд/хв', 'алегро', 'адажіо', 'анданте'],
  instruments: ['piano', 'bass', 'drum', 'guitar', 'sax', 'string', 'violin', 'cello', 'flute', 'trumpet', 'brass', 'choir', 'organ', 'harp', 'accordion', 'synth', 'фортепіано', 'піаніно', 'бас', 'ударн', 'барабан', 'гітар', 'скрипк', 'віолончел', 'флейт', 'труб', 'духов', 'хор', 'струнн', 'саксофон', 'орган', 'арф', 'клавесин', 'акордеон', 'синт'],
  key: ['minor', 'major', 'мінор', 'мажор'],
  texture: ['texture', 'sparse', 'busy', 'thick', 'thin', 'register', 'soft', 'loud', 'фактур', 'розріджен', 'насичен', 'щільн', 'регістр', 'тих', 'гучн'],
};
const HINTS: Record<string, Key> = {
  tempo: 'Add a tempo: “slow”, “fast”, “120 BPM”.',
  mood: 'Add a mood: “gentle”, “energetic”, “dark”.',
  instruments: 'Name an instrument: piano, guitar, drums…',
  key: 'Optional: “in D minor”.',
  texture: 'Optional: “soft”, “sparse texture”, “high register”.',
};
// the model reads 128 tokens: about 420 characters of English, 330 of Ukrainian
const LIMIT = { en: 420, uk: 330 };

// field names and the hint are keys of lib/i18n.ts, shown in the page's language
export function check(text: string): { fields: { name: Key; ok: boolean }[]; hint: Key } {
  const low = text.toLowerCase();
  const fields = (Object.keys(CHECKS) as Key[]).map((name) => ({ name, ok: CHECKS[name].some((x) => low.includes(x)) }));
  if (text.length > LIMIT[/[а-яіїєґ]/i.test(text) ? 'uk' : 'en']) return { fields, hint: 'The model may not read the end of such a long caption.' };
  const missing = fields.find((f) => !f.ok);
  return { fields, hint: missing ? HINTS[missing.name] : 'Reads like a caption the model knows.' };
}

export function titleOf(prompt: string): string {
  return prompt.replace(/[.,!?]+$/, '').split(/\s+/).slice(0, 4).join(' ');
}
