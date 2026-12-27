# Copyright (c) 2026 Dmytro Hilei | SPDX-License-Identifier: MIT
"""Rules of clean.py: which Ukrainian words are music terms or fixable misspellings, phrase fixes, which LanguageTool
rules may edit or reject a caption, and the checks of a caption against its facts. No LLM. Tuned 2026-12-22 on the
Haiku / Qwen captions of results/caption_census*."""
import re

I = re.I
WORD_UK = re.compile(r"[A-Za-zЀ-ӿ']*[Ѐ-ӿ][A-Za-zЀ-ӿ']*(?:-[A-Za-zЀ-ӿ']+)*")
ADJ = r'(ий|а|е|і|ого|ої|ому|ій|у|ою|им|их|ими|о)'

# ------------------------------------------------------------------------------------------- words unknown to the speller
# Correct music vocabulary LanguageTool does not know (whole words; a hyphenated word needs every part known).
OK = re.compile(r"""(?:
    уд | х | ї | джазово | блюзово | класично | акордово | ретро | соло | поп | рок | інді | синт | синті | лід(?:ом|а|и|у|і)? | слеп | слап | пан | дисторшн\w{0,3} | фретлес |
    пад(?:ом|и|у|ів|ами|а|і)? | хаус(?:у|ом|і)? | техно | чилаут\w{0,2} | синтпоп\w{0,2} | електропоп\w{0,2} | електророк\w{0,2} | ска | груув |
    синтезаторн\w{1,3} | безладов\w{1,3} | клавінет\w{0,2} | калімб\w{1,3} | ситар\w{0,3} | сямісен\w{0,3} | шехна[йяюєї]\w? | кото |
    сякухаті | окарин\w{1,3} | панфлейт\w{1,3} | а?ембієнт\w{0,4} | амбієнт\w{0,4} | інструментал\w{0,2} | саундтреков\w{1,3} | саундтрек\w{0,3} |
    однонотн\w{1,3} | одноголосн\w{1,3} | саксофонов\w{1,3} | органов\w{1,3} | арфов\w{1,3} | сурдинн\w{1,3} | блюз\w{0,3} |
    грув\w{0,3} | рагтайм\w{0,2} | регтаймов\w{1,3} | реґ?гі | реггі | рок-н-рол\w{0,2} | ритм-н-блюз\w{0,2} | ритм-енд-блюз\w{0,3} |
    баритон | тенор | альт | сопрано | дульцимер\w{0,2} | блюграс\w{0,2} | брейкбіт\w{0,2} | фанк\w{0,2} | свінг\w{0,2} | кантрі | латин |
    сорокасекундн\w{1,3} | \w+хвилинн\w{1,3} | \w+секундн\w{1,3} | соль-дієз | аранжувальн\w{1,3} | вечірков\w{1,3} |
    помірнішає | розрідже\w+ | рубато | сфорцандо | стакато | легато | крещендо | димінуендо | престисимо
)""", re.X | I)
# misspelling -> replacement (whole word, lower case; re.sub templates)
FIX = [(re.compile(f'(?:{a})', I), b) for a, b in [
    (r'прест[іи]сс?[іи]м?мо|пресстісімо', 'престисимо'), (r'аллегро', 'алегро'), (r'вівачче|виваче|вівакче|вівачє', 'віваче'),
    (r'прешто|презто', 'престо'), (r'моденато|модераттo', 'модерато'), (r'лярго', 'ларго'), (r'адагіо', 'адажіо'),
    (r'сякухачі|шакухачі', 'сякухаті'), (r'шамісен', 'сямісен'), (r'(?:флейта-)?пікк+[ао]ло|(?:флейта-)піккола', 'флейта-піколо'),
    (r'окаріна', 'окарина'), (r'окаріни', 'окарини'), (r'окаріною', 'окариною'), (r'окаріну', 'окарину'), (r'сітар', 'ситар'),
    (r'маринба|марімба', 'маримба'), (r'марімбою', 'маримбою'), (r'целеста', 'челеста'), (r'челесты', 'челести'), (r'обой', 'гобой'),
    (r'гобоем', 'гобоєм'), (r'літаври', 'литаври'), (r'літавр|литаврів', 'литавр'), (r'літаврами', 'литаврами'), (r'рожок', 'ріжок'),
    (r"п[іи]єс(а|и|у|і|ою)|пєс(а|и|у|і|ою)", r"п'єс\1\2"), (r'р[іи]фф?(и|ів|ами|ом|у)?', r'риф\1'), (r'рагтайм|рег-тайм', 'регтайм'),
    (r'груув|груів', 'грув'), (r'саундтриков(ий|а|е)', r'саундтреков\1'), (r'соундтрек', 'саундтрек'), (r'трио', 'тріо'),
    (r'барокк?ов' + ADJ, r'бароков\1'), (r'бароч?н' + ADJ, r'бароков\1'), (r'баррокова', 'барокова'),
    (r'розслаб(?:лив|н|ляч|лююч|ляюч|люч)' + ADJ, r'розслаблен\1'), (r'заключн' + ADJ, r'завершальн\1'), (r'заключний', 'завершальний'),
    (r'мотивуюч' + ADJ, r'мотиваційн\1'), (r'солов(ого|ої|ий|а)|солірн(ого|ий|а)', r'сольн\1\2'), (r'около', 'близько'), (r'чуть', 'трохи'),
    (r'ближе', 'ближче'), (r'ровн(ий|им|ому|ого|а|о)', r'рівн\1'), (r'набросок', 'ескіз'), (r'наброском', 'ескізом'), (r'наброску', 'ескізу'),
    (r'тесс?[иі]тура', 'теситура'), (r'акорда', 'акорду'), (r'минут[іи]', 'хвилині'), (r'минуту', 'хвилину'), (r'півмін?н?ути', 'пів хвилини'),
    (r'редшає|редіє|рідіє', 'рідшає'), (r'голосніє', 'гучнішає'), (r'голосніють', 'гучнішають'), (r'спокійніє', 'спокійнішає'),
    (r'жвавіє', 'жвавішає'), (r'щільніє', 'щільнішає'), (r'щільніють', 'щільнішають'), (r'помірніє', 'помірнішає'),
    (r'сорокій|сорокавій', 'сороковій'), (r'(?:семи|сем)десяти', 'сімдесяти'), (r'восьмидесяти', 'вісімдесяти'), (r'семнадцяти', 'сімнадцяти'),
    (r'семнадцятої', 'сімнадцятої'), (r'восьмидесятої', 'вісімдесятої'), (r"сорок(?:а)?((?:п'ят|дев'ят|перш|друг|трет|четверт|шост|сьом|восьм)\w+)", r'сорок \1'),
    (r'(додають|додає|звучанню|йому|їй)ваги', r'\1 ваги'), (r'завтривалістю', 'тривалістю'), (r'ритможвавлюється', 'ритм жвавішає'),
    (r'(до|ре|мі|фа|соль|ля|сі)-?(бемоль|дієз)(мажорі|мінорі|мажор|мінор)', r'\1-\2 \3')]]
SOROKA = re.compile(r"сорока?(п'яти|дев'яти|двох|трьох|чотирьох|шести|семи|восьми)", I)
LATIN = str.maketrans('aeiopcyxkvnmrtuldbgfzsAEIOPCYXKMHBT', 'аеіорсухквнмртулдбгфзсАЕІОРСУХКМНВТ')
# LanguageTool reads these as something else: correct here
KEEP = {'безладова', 'лід', 'ситар'}


def known(word, bad):
    """bad: lower-case forms the speller rejects. A hyphenated word passes when each part does."""
    w = word.lower()
    if w not in bad or OK.fullmatch(w):
        return True
    parts = w.split('-')
    return len(parts) > 1 and all(p and (p not in bad or OK.fullmatch(p)) for p in parts)


def candidates(word):
    """Replacements to try for a rejected word, best first (lower case)."""
    w = word.lower()
    if re.search('[a-z]', w):                                      # Latin letters inside a Cyrillic word
        yield w.replace('i', 'и').translate(LATIN)
        w = w.translate(LATIN)
        yield w
    m = SOROKA.fullmatch(w)
    if m and m.group(1) in ('двох', 'трьох', 'чотирьох', 'шести', 'семи', 'восьми', "п'яти", "дев'яти"):
        yield 'сорока ' + m.group(1)
    for rx, to in FIX:
        m = rx.fullmatch(w)
        if m:
            yield re.sub(r'\\[12]', lambda g: m.group(int(g.group()[1])) or '', to)
    if '-' in w:
        parts = [next(iter(fix_word(p)), p) for p in w.split('-')]
        if '-'.join(parts) != w:
            yield '-'.join(parts)


def fix_word(p):
    for rx, to in FIX:
        m = rx.fullmatch(p)
        if m:
            yield re.sub(r'\\[12]', lambda g: m.group(int(g.group()[1])) or '', to)


def like(src, dst):
    return dst[:1].upper() + dst[1:] if src[:1].isupper() else dst


# -------------------------------------------------------------------------------------------------------- phrase fixes
KEY = r'(?:до|ре|мі|фа|соль|ля|сі)'
HALF = r"(?:дві|два|три|чотири|п'ять|шість|сім|вісім)"
PHRASES = [(re.compile(a, I), b) for a, b in [
    (r"[`´ʼ′’‘]", "'"), (r'\s{2,}', ' '),
    # keys: 'в сі-бемолі мінорі', 'у до мінор'
    (rf'(?<!\w)({KEY}-)бемол(?:і|ю|у|я|ем|ом)(?= (?:мінор|мажор))', r'\1бемоль'),
    (rf'(?<!\w)({KEY}-)дієз(?:і|у|а|ом)(?= (?:мінор|мажор))', r'\1дієз'),
    (rf'(?<!\w)([ву] {KEY}(?:-(?:дієз|бемоль))? )(мінор|мажор)(?!\w)', r'\1\2і'),
    # 'at half a minute' and other time points
    (r'(?<!\w)на півхвилині(?!\w)', 'через пів хвилини'), (r'(?<!\w)на пів хвилині(?!\w)', 'через пів хвилини'),
    (r'(?<!\w)(?:на|в) півтор(?:и|а|ій|і) хвилин[іи](?!\w)', 'через півтори хвилини'),
    (r'(?<!\w)близько півтор(?:ої|ій|і|а) хвилин[аи](?!\w)', 'близько півтори хвилини'),
    (r'(?<!\w)півтор(?:а|і|ів|ої) хвилини(?!\w)', 'півтори хвилини'), (r'(?<!\w)півхвилин(?:и|у)(?!\w)', 'пів хвилини'),
    (r'(?<!\w)два (з половиною|з чвертю) хвилини(?!\w)', r'дві \1 хвилини'),
    (rf'(?<!\w)приблизно на ({HALF}(?: з половиною)?) (хвилині|хвилинах)(?!\w)', r'приблизно через \1 хвилини'),
    # wrong sense: 'рідкісний' = rare (sparse was meant), 'зайнятий' = occupied (busy was meant), 'одиночні ноти'
    (r'(?<!\w)рідкісн' + ADJ + r'(?!\w)', r'розріджен\1'), (r'(?<!\w)зайнят' + ADJ + r'(?!\w)', r'насичен\1'),
    (r'(?<!\w)одиночн' + ADJ + r'(?= (?:мелод\w+ )?нот)', r'окрем\1'),
    # calques the speller accepts
    (r'(?<!\w)бароч?н' + ADJ + r'(?!\w)', r'бароков\1'), (r'(?<!\w)барокков' + ADJ + r'(?!\w)', r'бароков\1'),
    (r'(?<!\w)розслабл(?:яюч|ююч)' + ADJ + r'(?!\w)', r'розслаблен\1'), (r'(?<!\w)заключн' + ADJ + r'(?!\w)', r'завершальн\1'),
    (r'(?<!\w)надихаюч' + ADJ + r'(?!\w)', r'надихальн\1'),
    (r'(?<!\w)мотивуюч' + ADJ + r'(?!\w)', r'мотиваційн\1'), (r'(?<!\w)просторн' + ADJ + r'(?!\w)', r'простор\1'),
    (r'(?<!\w)около(?!\w)', 'близько'), (r'(?<!\w)чуть(?!\w)', 'трохи'), (r'(?<!\w)англійськ(ий|ого|им|ому) рож(ок|ка|ком|ку)(?!\w)', r'англійськ\1 ріж\2'),
    (r'(?<!\w)усе время(?!\w)', 'увесь час'), (r'(?<=з )half(?!\w)', 'половиною'), (r'(?<!\w)нарастання(?!\w)', 'наростання'),
    # the translator's (Gemma's English): 'рок-трек, веде гітара', 'протягом усієї двох хвилин', 'ритмічний ритм'
    (r'((?:^|[.!?]\s+)[^:.!?]*?), (веде|ведуть)(?= (?!до |за |себе ))', r'\1: \2'),
    (r"(?<!\w)(?:усієї|всієї|усього|всього) (?=(?:майже |близько |понад )?(?:двох|трьох|чотирьох|п'яти|шести|семи|восьми|дев'яти|\w+(?:дцяти|десяти|сорока))(?: \w+){0,4} (?:хвилин|секунд))", 'усіх '),
    (r'(?<!\w)ритмічн(?:ий|ого|ому|им) (?=ритм)', ''),
    # Italian tempo words in Latin letters
    (r'(?<!\w)allegro(?!\w)', 'алегро'), (r'(?<!\w)andante(?!\w)', 'анданте'), (r'(?<!\w)moderato(?!\w)', 'модерато'),
    (r'(?<!\w)adagio(?!\w)', 'адажіо'), (r'(?<!\w)largo(?!\w)', 'ларго'), (r'(?<!\w)presto(?!\w)', 'престо'),
    (r'(?<!\w)vivace(?!\w)', 'віваче'), (r'(?<!\w)prestissimo(?!\w)', 'престисимо'), (r'(?<!\w)grave(?!\w)', 'граве')]]
PHRASES_EN = [(re.compile(a, I), b) for a, b in [
    (r'\bpitched instruments\b', 'instruments'), (r'\s{2,}', ' ')]]


def phrases(t, lang='uk'):
    for rx, to in PHRASES if lang == 'uk' else PHRASES_EN:
        t = rx.sub(lambda m: like(m.group(), m.expand(to)), t)
    return t.strip()


# ------------------------------------------------------------------------------------------------ LanguageTool's grammar
# These may edit the text (their replacement is unambiguous), the next ones only reject the sentence. All others (style,
# euphony, the 2019 spelling of 'поп-пісня') are off: the training templates and people's prompts use those forms.
LT_FIX = {'piv_okremo_2019', 'na_protyazi', 'bilya_num', 'UK_MIXED_ALPHABETS'}
LT_REJECT = {'UK_ADJ_NOUN_INFLECTION_AGREEMENT', 'UK_VERB_NOUN_INFLECTION_AGREEMENT', 'UK_NOUN_VERB_INFLECTION_AGREEMENT',
             'UK_PREP_NOUN_INFLECTION_AGREEMENT', 'UK_NUMR_NOUN_INFLECTION_AGREEMENT', 'PREP_BEFORE_VERB', 'SUBSTANDARD_FORMS'}
GENITIVE = {'кларнету': 'кларнета', 'клавесину': 'клавесина', 'гобою': 'гобоя', 'фаготу': 'фагота', 'тромбону': 'тромбона',
            'саксофону': 'саксофона', 'вібрафону': 'вібрафона', 'ксилофону': 'ксилофона', 'акордеону': 'акордеона'}
# correct phrases the agreement rules reject
FALSE_ALARM = {
    'UK_ADJ_NOUN_INFLECTION_AGREEMENT': re.compile(
        r"-|^(?:без )?(?:безладн|безладов|ударн|струнн|духов|перкусійн|мідн)\w* |(?:луп|лід|ситар\w*|баса?|басу|піку|відрізку|пад\w*|грув\w*|"
        r"синтезатор\w*|контрабасу|хору|гра|хаус\w*)$", I),
    'UK_VERB_NOUN_INFLECTION_AGREEMENT': re.compile(
        r"(?:більшу|меншу|всю|усю|першу|другу|решту|останн\w+|середньої|помірної|високої|низької|ситар|кото|банджо|сякухаті|калімба|акордами|піку|раз|хвилину|весь|увесь)$", I),
    'UK_NOUN_VERB_INFLECTION_AGREEMENT': re.compile(r'^(?:він|вона|воно|вони) ', I),
    'UK_PREP_NOUN_INFLECTION_AGREEMENT': re.compile(
        r"бемоль|дієз|^соло-|^(?:піку|відеоігри|ситара|басу|контрабасу|хору|грува|падом|падами)$", I),
    # 'близько хвилини двадцяти звучання рідшає' = at 1:20
    'UK_NUMR_NOUN_INFLECTION_AGREEMENT': re.compile(r'^(?!.*(?:хвилин|секунд|нот|такт|частин)).*$', I), 'PREP_BEFORE_VERB': re.compile(r'(?!)'),
    'SUBSTANDARD_FORMS': re.compile(r'(?!)')}


def grammar(t, matches):
    """Apply LanguageTool matches [(rule, offset, length, replacements)] to t: (text, [(offset, rule)] of the ones
    that reject). Offsets of the returned rejects are in the returned text."""
    rejects, edits = [], []
    for rule, o, n, rep in matches:
        s = t[o:o + n]
        if rule in LT_FIX:
            if rule == 'na_protyazi':
                edits.append((o, n, like(s, 'протягом')))
            elif rep and re.fullmatch(r"[Ѐ-ӿ' -]+", rep[0]):
                edits.append((o, n, like(s, rep[0])))
            else:
                rejects.append((o, rule))
        elif rule in LT_REJECT:
            if rule == 'UK_PREP_NOUN_INFLECTION_AGREEMENT' and s.lower() in GENITIVE:
                edits.append((o, n, GENITIVE[s.lower()]))
            elif FALSE_ALARM[rule].search(s):
                continue
            elif rule == 'UK_NOUN_VERB_INFLECTION_AGREEMENT' and re.search(r'(?<!\w)(?:і|й|та|,)(?: [\w\'-]+){0,2} $', t[:o], I):
                continue                              # 'ударні та бас-гітара задають': a compound subject
            else:
                rejects.append((o, rule))
    for o, n, new in sorted(edits, reverse=True):
        t = t[:o] + new + t[o + n:]
        rejects = [(p + len(new) - n if p > o else p, r) for p, r in rejects]
    return t, rejects


# --------------------------------------------------------------------------------------------- caption against its facts
SYN = {'synth lead', 'synth pad', 'synth strings', 'synth bass', 'synth effects', 'synth brass', 'synth voice'}
BASS = {'electric bass', 'double bass', 'fretless bass', 'slap bass', 'synth bass'}
GTR = {'acoustic guitar', 'electric guitar', 'distorted guitar'}
GTR_B = GTR | {'electric bass', 'fretless bass', 'slap bass'}
STR = {'strings', 'synth strings', 'violin', 'viola', 'cello', 'double bass', 'harp'}
BRS = {'trumpet', 'trombone', 'tuba', 'french horn', 'brass section', 'synth brass', 'muted trumpet'}
FLT = {'flute', 'piccolo', 'recorder', 'pan flute', 'ocarina', 'shakuhachi', 'whistle'}
SAX = {'alto saxophone', 'tenor saxophone', 'soprano saxophone', 'baritone saxophone'}
WW = FLT | SAX | {'clarinet', 'oboe', 'bassoon', 'english horn', 'shehnai', 'bagpipe'}
DRUMS = {'drums', 'percussion', 'timpani', 'orchestra hit', 'sound effects'}
VOX = {'choir', 'synth voice'}
PNO = {'piano', 'electric piano'}
INSTRUMENTS = dict(
    en=[('electric pianos?', {'electric piano'}), ('(?<!electric )pianos?', PNO), ('harpsichord', {'harpsichord'}),
        ('organs?', {'organ', 'church organ'}), ('accordion', {'accordion'}), ('harmonica', {'harmonica'}),
        ('(?<!bass )guitars?', GTR_B), ('bass(?! clef| register| line| note| range| drum)', BASS | {'baritone saxophone', 'tuba'}),
        ('violins?|fiddle', {'violin', 'strings'}), ('viola', {'viola', 'strings'}), ('cellos?', {'cello', 'strings'}),
        ('(?<!synth )strings?(?! quartet)', STR), ('(?<!synth )brass', BRS), ('trumpets?', {'trumpet', 'muted trumpet', 'brass section'}),
        ('trombones?', {'trombone', 'brass section'}), ('french horns?', {'french horn'}), ('tubas?', {'tuba'}), ('flutes?', FLT),
        ('oboes?', {'oboe'}), ('clarinets?', {'clarinet'}), ('bassoons?', {'bassoon'}), ('sax(?:ophone)?s?', SAX), ('woodwinds?', WW),
        ('choir|choral', VOX), ('synth(?:s|esi[sz]ers?)?', SYN | {'electric piano', 'clavinet'}), ('vibraphone', {'vibraphone'}),
        ('marimba', {'marimba'}), ('xylophone', {'xylophone'}), ('harp', {'harp'}), ('timpani', {'timpani'}),
        ('drums?|percussion|drumming', DRUMS), ('banjo', {'banjo'}), ('sitar', {'sitar'})],
    uk=[(r'електропіаніно', {'electric piano'}), (r'фортепіан\w*|піаніно', PNO), (r'клавесин\w*', {'harpsichord'}),
        (r'орган(?:а|у|ом|і|и)?', {'organ', 'church organ'}), (r'акордеон\w*', {'accordion'}), (r'губн\w+ гармоні\w+', {'harmonica'}),
        (r'гітар\w*', GTR_B), (r'бас-гітар\w*', BASS), (r'контрабас\w*', {'double bass'}), (r'скрипк\w*|скрипок', {'violin', 'strings'}),
        (r'віолончел\w*', {'cello', 'strings'}), (r'(?<!синтезаторні )(?<!синтезаторних )(?<!синтезаторними )струнн\w*', STR),
        (r'мідн\w*', BRS), (r'труб(?:а|и|у|ою|і)', {'trumpet', 'muted trumpet', 'brass section'}), (r'тромбон\w*', {'trombone', 'brass section'}),
        (r'валторн\w*', {'french horn'}), (r'туб(?:а|и|у|ою|і)', {'tuba'}), (r'флейт\w*', FLT), (r'гобо[йюєя]\w*', {'oboe'}),
        (r'кларнет\w*', {'clarinet'}), (r'фагот\w*', {'bassoon'}), (r'саксофон\w*', SAX), (r'хор(?:у|ом|і|ові)?|хоров\w+', VOX),
        (r'синтезатор\w*', SYN | {'electric piano', 'clavinet'}), (r'вібрафон\w*', {'vibraphone'}), (r'маримб\w*', {'marimba'}),
        (r'ксилофон\w*', {'xylophone'}), (r'арф(?:а|и|у|ою|і)', {'harp'}), (r'литавр\w*', {'timpani'}), (r'ударн\w*|барабан\w*|перкус\w*', DRUMS)])
INSTRUMENTS = {l: [(re.compile(rf"(?<![\w'-])(?:{p})(?![\w'-])", I), acc) for p, acc in v] for l, v in INSTRUMENTS.items()}
NEG = dict(en=re.compile(r"\b(?:no|not|without|never|absent|absence|lack\w*|free of|minus|instead of|nor|neither|like|as if|suggest\w*|"
                         r"reminiscent)\b[^.;:]{0,70}$", I),
           uk=re.compile(r"(?<!\w)(?:без|ані|ні|не|жодн\w+|замість|немає|відсутн\w+|ніби|наче|мов|нагаду\w+)(?!\w)[^.;:]{0,70}$", I))
NEG_AFTER = dict(en=re.compile(r"^[^.;:,]{0,25}\b(?:absent|missing|never (?:appear|enter|play)|do(?:es)? not|don't|are not|aren't)", I),
                 uk=re.compile(r"^[^.;:,]{0,30}(?<!\w)(?:немає|нема|відсутн\w+|не (?:звуч|вступ|гра|з'явл|бер)\w*|мовчать)", I))
NO_DRUMS = dict(en=re.compile(r"\b(?:no|without(?: any)?) (?:drums|percussion|drum\b)|\bdrumless|drum-free", I),
                uk=re.compile(r"без (?:жодних )?(?:ударн|барабан|перкус)|(?:ударн|барабан)\w+ (?:немає|нема|відсутн)", I))
PC = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
PC_UK = {'до': 0, 'ре': 2, 'мі': 4, 'фа': 5, 'соль': 7, 'ля': 9, 'сі': 11}
KEY_EN = re.compile(r'\b([A-G])(#|b|♯|♭|[- ]sharp|[- ]flat)?[ -](major|minor)\b')
KEY_UK = re.compile(r'(?<!\w)(до|ре|мі|фа|соль|ля|сі)(?:[- ]?(дієз|бемоль)\w*)?[- ](мажор|мінор)\w*', I)  # not the 'до' of 'до ре мажору'
BPM = re.compile(r'(\d{2,3})\s*(?:bpm|beats per minute|уд\.?\s*/\s*хв|удар\w* (?:на|за) хвилину)', I)
METER = re.compile(r'(?<![\d/])(\d{1,2}/(?:2|4|8|16))(?![\d/])')
SCRIPT = re.compile('[ऀ-ॿ぀-ヿ一-鿿가-힯؀-ۿ֐-׿Ͱ-Ͽ]')
CYRILLIC = re.compile('[Ѐ-ӿ]{2}')
META = re.compile(r"\blabels?\b|the facts|pitched instruments|onsets|not (?:given|specified|provided)|\d+%|(?<!\w)мітк\w+|```", I)
RUSSIAN = re.compile(r"[ыэъё]|(?<![\w'-])(?:и|с|со|что|это|как|или|очень|только|также|тоже|под|нет|когда|звучит|время|после|начинается|"
                     r"становится|более|его|она|они|музыка|начало)(?![\w'-])", I)
CHORD = re.compile(r'[A-G][#b]?(?:m|maj|min|dim|aug|sus|add|M|ø|°|\+)?\d*(?:(?:maj|sus|add|b|#|dim|M)\d+)*(?:/[A-G][#b]?)?')
NOTE = re.compile(r'[A-G][#b]?\d')
GENRES = {'pop': r'pop|поп', 'rock': r'rock|рок', 'jazz': r'jazz\w*|джаз\w*', 'classical': r'classical|класичн\w+', 'folk': r'folk|фолк\w*|народн\w+',
          'electronic': r'electronic|електронн\w+', 'blues': r'blues\w*|блюз\w*', 'country': r'country|кантрі', 'baroque': r'baroque|барок\w*'}
GENRES = {k: re.compile(rf'(?<!\w)(?:{p})(?!\w)', I) for k, p in GENRES.items()}
DIGIT = {w: i for i, w in enumerate('zero one two three four five six seven eight nine ten eleven twelve'.split())}
DIGIT_UK = {'одн': 1, 'дв': 2, 'три': 3, 'трьо': 3, 'чотир': 4, "п'ят": 5, 'шест': 6, 'шіст': 6, 'сім': 7, 'сем': 7, 'восьм': 8, 'вісім': 8,
            "дев'ят": 9, 'десят': 10}
ORDINAL_UK = {'перш': 1, 'друг': 2, 'трет': 3, 'четверт': 4, 'шост': 6, 'сьом': 7}
LENGTH_EN = re.compile(r'(?:lasting|lasts|running|runs) (?:about |around |roughly |just over |just under |nearly |almost |over |under )?'
                       r'(\w+)( and a half)? minutes?|\b(\w+)( and a half)? minutes? (?:long|in length)', I)
LENGTH_UK = re.compile(r"трива(?:лістю|є)\s+(?:(?:близько|приблизно|понад|майже|трохи|більше|менше|менш|ніж|до|як|більш)\s+)*"
                       r"([а-яіїєґ']+|\d{1,2})( з половиною)? хвилин", I)


def keys(t, lang):
    if lang == 'en':
        return [((PC[a] + (b in ('#', '♯') or 'sharp' in b) - (b in ('b', '♭') or 'flat' in b)) % 12, m) for a, b, m in KEY_EN.findall(t)]
    return [((PC_UK[a.lower()] + (b.lower() == 'дієз') - (b.lower() == 'бемоль')) % 12, 'major' if m.lower() == 'мажор' else 'minor')
            for a, b, m in KEY_UK.findall(t)]


def lengths(t, lang):
    out = []
    for g in (LENGTH_EN if lang == 'en' else LENGTH_UK).findall(t):
        w, half = (g[0] or g[2], g[1] or g[3]) if lang == 'en' else g
        w = w.lower()
        if w.isdigit():
            v = int(w)
        elif lang == 'en':
            v = DIGIT.get(w)
        elif re.match('двадцят|тридцят|сорок', w):      # 'двадцяти п'яти': the units are cut off, so no check
            v = None
        else:
            v = next((n for s, n in DIGIT_UK.items() if w.startswith(s)), None)
            v = v + 10 if v and 'надцят' in w else v
        if v:
            out.append(v * 60 + 30 * bool(half))
    return out


UNITS = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()
TENS = dict(zip('twenty thirty forty fifty'.split(), (20, 30, 40, 50)))
NUMBER = {w: i for i, w in enumerate(UNITS)} | {t + sep + u if u else t: n + k for t, n in TENS.items() for k, u in enumerate([''] + UNITS[1:10])
                                                for sep in '- '}
_N = '|'.join(sorted(NUMBER, key=len, reverse=True)) + r'|\d{1,2}'
TIME_EN = re.compile(rf"(?<![\w/:-])(?:(?P<m>a|{_N})(?P<mu>[- ]minutes?(?:,? and |,? ))(?:a )?)?(?P<s>{_N})(?P<u>[- ]seconds?)(?!\w)", I)
ABOUT = re.compile(r"\b(?:about|around|after|approximately|roughly|nearly|almost|over|under|near|past|before|until|by|the|its|a)(?: the| a)? ?$", I)


def round_times(t):
    """'After about thirty-four seconds' -> 'After about thirty-five seconds': seconds above 12 to the nearest 5, 'about' in front of a
    length that was exact. The translator writes round numbers right far more often."""
    def words(n, digits):
        if digits:
            return str(n)
        return UNITS[n] if n < 20 else next(w for w, k in NUMBER.items() if k == n)

    def one(m):
        s, lead = m['s'], m.string[:m.start()]
        n = int(s) if s.isdigit() else NUMBER[s.lower()]
        if n <= 12 or n % 5 == 0 or n > 59:
            return m.group()
        r = 5 * round(n / 5)
        exact = '' if ABOUT.search(lead) or lead[-1:] == '-' or not lead.strip() or m['u'][0] == '-' else 'about '
        if r == 60:
            if m['m'] is None:
                return exact + ('one-minute' if m['u'][0] == '-' else 'one minute')
            k = 1 if m['m'].lower() == 'a' else int(m['m']) if m['m'].isdigit() else NUMBER[m['m'].lower()]
            return exact + words(k + 1, m['m'].isdigit()) + ('-minute' if m['u'][0] == '-' else ' minutes')
        return exact + (m['m'] + m['mu'] if m['m'] else '') + words(r, s.isdigit()) + m['u']
    return TIME_EN.sub(one, t)


TENS_UK = {'двадцят': 20, 'тридцят': 30, 'сорок': 40, "п'ятдесят": 50}
TEENS_UK = {'десят': 10, 'одинадцят': 11, 'дванадцят': 12, 'тринадцят': 13, 'чотирнадцят': 14, "п'ятнадцят": 15, 'шістнадцят': 16,
            'сімнадцят': 17, 'вісімнадцят': 18, "дев'ятнадцят": 19}


def number_uk(word):
    """A Ukrainian numeral in any case, also the first part of 'сорокап'ятисекундний'; None = no number."""
    if m := re.match(r'\d+', word):
        return int(m.group())
    n = next((v for s, v in TEENS_UK.items() if word.startswith(s)), None)
    if n is None:
        tens = next(((s, v) for s, v in TENS_UK.items() if word.startswith(s)), None)
        if tens:
            rest = re.sub('^(?:ьма|ьох|ьом|ь|и|а|ма|ох)', '', word[len(tens[0]):])
            return tens[1] + (next((v for s, v in (DIGIT_UK | ORDINAL_UK).items() if rest.startswith(s)), 0) if rest else 0)
        n = next((v for s, v in (DIGIT_UK | ORDINAL_UK).items() if word.startswith(s)), None)
    return n


def seconds(t, lang):
    """The seconds a (rounded) caption names, as a set: 'one minute and thirty seconds' -> {30}."""
    if lang == 'en':
        return {int(m['s']) if m['s'].isdigit() else NUMBER[m['s'].lower()] for m in TIME_EN.finditer(t)}
    out = {30} if re.search(r'(?<!\w)(?:пів ?|полов\w+ )хвилин|половин\w*|півтор|півхвилин', t, I) else set()
    for m in re.finditer(r"((?:[\w'-]+ ){1,2})секунд|([\w']+?)-?секундн", t.lower()):
        ns = [number_uk(w) for w in (m.group(1) or m.group(2)).split()]
        if ns[-1] is not None:
            out.add(ns[-1] + (ns[0] if len(ns) == 2 and ns[0] in TENS_UK.values() and ns[-1] < 10 else 0))
    return out


class Facts:
    """What the checks need of a file's facts."""

    def __init__(self, f):
        self.f = f
        self.names = {i['name'] for i in f['instruments']}
        secs = f.get('sections') or []
        self.all = self.names | {n for s in secs for n in s['instruments']}
        self.drums_throughout = 'drums' in self.names and all(s['drums'] != 'without drums' for s in secs)
        self.key = None
        if f.get('key'):
            tonic, mode = f['key'].split()
            self.key = (PC[tonic[0]] + tonic.count('#') - tonic[1:].count('b')) % 12, mode
        self.composer = f"{f.get('composer_or_artist') or ''} {f.get('composer_or_artist_uk') or ''}".lower().replace('’', "'")


def problems(t, lang, facts):
    """What contradicts the facts or does not belong in a caption, as a list of names; [] = keep."""
    f, out = facts.f, []
    t = re.sub(r"drum and bass|drum'n'bass|драм-н-бейс", 'electronic' if lang == 'en' and f['genre'] else '', t, flags=I)  # a genre
    for rx, accepted in INSTRUMENTS[lang]:
        if not accepted & facts.all:
            for m in rx.finditer(t):
                if not NEG[lang].search(t[max(0, m.start() - 90):m.start()]) and not NEG_AFTER[lang].search(t[m.end():m.end() + 60]):
                    out.append('instrument')
                    break
    if NO_DRUMS[lang].search(t) and facts.drums_throughout:
        out.append('no drums')
    ks = keys(t, lang)
    if ks and facts.key not in ks:
        out.append('key')
    bpm = BPM.findall(t)
    if bpm and (not f.get('tempo_bpm') or all(abs(int(b) - f['tempo_bpm']) > 2 for b in bpm)):
        out.append('tempo')
    meter = METER.findall(t)
    if meter and f.get('time_signature') not in meter:
        out.append('time signature')
    if any(abs(x - f['seconds']) > max(75, 0.3 * f['seconds']) for x in lengths(t, lang)):
        out.append('length')
    if SCRIPT.search(t) or (lang == 'en' and CYRILLIC.search(t)):
        out.append('foreign script')
    if META.search(t):
        out.append('meta')
    if not f['genre'] and not facts.composer.strip():
        fair = {'rock'} if facts.all & {'distorted guitar', 'electric guitar'} and 'drums' in facts.all else set()
        fair |= {'electronic'} if facts.all & SYN else set()   # what the instruments themselves say
        if any(rx.search(t) and k not in fair and not any(k in m.lower() for m in f['mood']) for k, rx in GENRES.items()):
            out.append('genre invented')
    if lang == 'uk':
        for w in re.findall(r"(?<![Ѐ-ӿ'])[A-Za-z][A-Za-z0-9#/+'-]*(?![Ѐ-ӿ])", t):
            if w.lower() not in facts.composer and not all(CHORD.fullmatch(p) or NOTE.fullmatch(p) for p in re.split('[-/]', w) if p):
                out.append('Latin word')
                break
        if RUSSIAN.search(t):
            out.append('Russian')
    return out
