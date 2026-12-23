"""Caption set around the rarer instruments: the files of the prepared, not yet captioned sets 6-7 (MidiCaps pool), always
next a file with the instrument that has the fewest captioned files so far; few instruments and a large share first.
The facts lose tempi that are 120 (the MIDI default), < 50 or >= 200, and `ensemble` names the characteristic instruments
first (the captioner follows it, prompt_v2.md).

    .venv/bin/python tools/caption_pilot/prepare_rare.py [in_list.json]      # -> results/caption_census8

in_list.json: {"6/<id>": true if the file is in the final training list}. files.jsonl keeps the source row (`from`):
leave those files out when sets 6-7 are captioned later.
"""
import json, collections, sys
from pathlib import Path
COMMON={'piano','drums','acoustic guitar','electric bass','strings','electric guitar','double bass','distorted guitar','electric piano','percussion','sound effects'}
N=40000; O=Path('results/caption_census8'); O.mkdir(exist_ok=True)
OK=json.load(open(sys.argv[1])) if len(sys.argv)>1 else None; assert not (O/'haiku.jsonl').exists()
R=[]
for i in (6,7):
    D=Path(f'results/caption_census{i}'); L=lambda f:[json.loads(l) for l in open(D/f)]
    for a,b,c in zip(L('facts.jsonl'),L('files.jsonl'),L('reference.jsonl')): 
        assert a['id']==b['id']==c['id']
        if OK is None or OK[f'{i}/{a["id"]}']: R.append((i,a,b,c))
sh=lambda x: float(str(x.get('share','0')).strip('%<>~ ') or 0)
have=collections.Counter()
for i in ('',2,3,4,5):
    d=Path(f'results/caption_census{i}'); done={json.loads(l)['id'] for f in ('haiku.jsonl','qwen.jsonl') if (d/f).exists() for l in open(d/f)}
    for l in open(d/'facts.jsonl'):
        r=json.loads(l)
        if r['id'] in done: have.update({x['name'] for x in r['facts']['instruments'] if sh(x)>=5})
by=collections.defaultdict(list)
for k,(i,a,b,c) in enumerate(R):
    ins=a['facts']['instruments']
    for x in ins:
        if x['name'] not in COMMON and sh(x)>=5: by[x['name']].append((len(ins),-sh(x),k))
for v in by.values(): v.sort(reverse=True)   # pop(): few instruments, a large part of the notes first
count=collections.Counter({n:have[n] for n in by}); taken=[]; seen=set(); new=collections.Counter()
while len(taken)<N:
    live=[n for n in by if by[n]]
    if not live: break
    n=min(live,key=lambda n:count[n]); k=by[n].pop()[2]   # the instrument with the fewest captioned files so far
    if k in seen: continue
    seen.add(k); taken.append(k)
    for x in R[k][1]['facts']['instruments']:
        if x['name'] in by and sh(x)>=5: count[x['name']]+=1; new[x['name']]+=1
import re
num=lambda v: float(re.search(r'[\d.]+',str(v)).group())
drop=0
for k in taken:   # tempi the file only states by default or that can't be right: no tempo in the caption
    F=R[k][1]['facts']
    if F.get('tempo_bpm') and (num(F['tempo_bpm'])==120 or not 50<=num(F['tempo_bpm'])<200): F.pop('tempo_bpm'); F.pop('tempo_word',None); drop+=1
for k in taken:
    F=R[k][1]['facts']; big=[x for x in F['instruments'] if sh(x)>=5] or F['instruments'][:1]
    if len(F['instruments'])<2: continue                 # solo files keep their own summary
    rare=sorted((x for x in big if x['name'] not in COMMON),key=lambda x:(-min(sh(x),20),have[x['name']])); common=[x for x in big if x['name'] in COMMON]
    med=(common[:1]+rare[:4]+common[1:])[:5]; med.sort(key=lambda x:-sh(x))
    a=[x['name'] for x in med if x['name'] not in COMMON]; b=[x['name'] for x in med if x['name'] in COMMON]
    if a: F['ensemble']=(', '.join(a[:-1])+' and '+a[-1] if len(a)>1 else a[0])+(' with '+', '.join(b) if b else '')
print('tempo left out of',drop,'files')
f=[open(O/n,'w') for n in ('facts.jsonl','files.jsonl','reference.jsonl')]
for j,k in enumerate(taken):
    i,a,b,c=R[k]; nid=f'{j:05d}'
    for h,r in zip(f,(a,{**b,'from':f'caption_census{i}/{a["id"]}'},c)): h.write(json.dumps({**r,'id':nid},ensure_ascii=False)+'\n')
for h in f: h.close()
(O/'prepare.log').write_text(f'{len(taken)} files of caption_census6-7, rarest captioned instruments first (tools/caption_pilot/prepare_rare.py)\nexit 0\n')
print(len(taken),'files | instrument (>= 5% of the notes): captioned before -> after'); print(' | '.join(f'{n} {have[n]} -> {have[n]+new[n]}' for n in sorted(by,key=lambda n:have[n])))
first=collections.Counter(x['name'] for k in taken[:15000] for x in R[k][1]['facts']['instruments'] if x['name'] in by and sh(x)>=5); print('first 15,000 files alone:',' | '.join(f'{n} +{first[n]}' for n in ('synth brass','tenor saxophone','oboe','timpani','synth voice','tuba','slap bass','french horn','viola','recorder')))
