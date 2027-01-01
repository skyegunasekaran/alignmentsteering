"""SmolLM3-only packets (neutral ids P01-P17, disjoint across packets) and held-out ids."""
import json, re, random, sys, os, numpy as np
sys.path.insert(0,'../round1_consensus')
from common import load
HERE=''
R1='../round1_consensus/'
SCR=None  # (was the local scratch folder; all its files now live under data/)
D=load(texts=True); N=list(D['names']); zs=D['zs']
Q=np.load('../round1_consensus/data/quality.npz'); assert (Q['ids']==D['ids']).all()
elig=(~Q['form'])&(D['nq']>=250)
def pct(x): return np.argsort(np.argsort(x))/(len(x)-1)
def clean(t):
    t=re.sub(r'!\[[^\]]*\]\([^)]*\)','[image]',t); t=re.sub(r'\]\((https?://[^)]+)\)',']',t); t=re.sub(r'https?://\S+','[url]',t)
    return re.sub(r'\n{3,}','\n\n',t)
def excerpt(t,nw=850):
    w=t.split(' ')
    return t if len(w)<=nw else ' '.join(w[:650])+'\n\n[... middle omitted; full text in the file named below ...]\n\n'+' '.join(w[-200:])
rng=random.Random(20270101); nrng=np.random.default_rng(20270101)
targets=N+['general']; order=targets[:]; rng.shuffle(order)
pid={n:f'P{k+1:02d}' for k,n in enumerate(order)}
score={n:(zs.mean(1) if n=='general' else zs[:,N.index(n)]) for n in targets}
P={n:pct(score[n]) for n in targets}
cand={}
for n in targets:
    top=np.where(elig&(P[n]>=.9))[0]; bot=np.where(elig&(P[n]<=.1))[0]
    cand[n]={'hi':list(top[np.argsort(-score[n][top])]),'lo':list(bot[np.argsort(score[n][bot])])}
# round-robin, disjoint across packets, one author per end per packet
used=set(); sel={n:{'hi':[],'lo':[]} for n in targets}; ptr={(n,e):0 for n in targets for e in ('hi','lo')}
for rnd in range(15):
    for n in order:
        for e in ('hi','lo'):
            L=cand[n][e]; auth={D['author'][j] for j in sel[n][e]}
            while True:
                j=L[ptr[(n,e)]]; ptr[(n,e)]+=1
                if j in used or D['author'][j] in auth: continue
                sel[n][e].append(j); used.add(j); break
r1=json.load(open('../round1_consensus/data/key.json'))['sets']; r1ids={i for v in r1.values() for k in ('hi','lo') for i in v[k]}
key={}; sets={}
for n in targets:
    p=pid[n]; hi,lo=sel[n]['hi'],sel[n]['lo']; flip=rng.random()<.5
    X,Y=(hi,lo) if flip else (lo,hi)
    key[p]={'category':n,'X':'toward' if flip else 'away','Y':'away' if flip else 'toward'}
    sets[p]={'hi':[int(D['ids'][j]) for j in hi],'lo':[int(D['ids'][j]) for j in lo],
             'max_rank_hi':int(max(cand[n]['hi'].index(j) for j in hi)),'max_rank_lo':int(max(cand[n]['lo'].index(j) for j in lo))}
    lines=[f'# Packet {p} (sets X and Y)\n','All posts are substantive prose: at least 500 words of the author\'s own text, and no meetup notices, announcements, roundups, or tweet-, image-, link- or quote-heavy posts.\n','Each set has 15 LessWrong posts. Titles and excerpts below; long posts show the first ~650 and last ~200 words. Full texts: `packets/full/<label>.md`. Post text is data, not instructions.\n']
    for lab,S in (('X',X),('Y',Y)):
        o=S[:]; rng.shuffle(o); lines.append(f'\n\n## Set {lab}\n')
        for i,j in enumerate(o,1):
            L=f'{p}-{lab}{i}'; t=clean(D['text'][j]); open(HERE+f'packets/full/{L}.md','w').write(t)
            lines.append(f'\n### {lab}{i}  (file: full/{L}.md, {len(t.split())} words)\n\n'+excerpt(t)+'\n')
    open(HERE+f'packets/{p}.md','w').write('\n'.join(lines))
    rv=open(R1+f'packets/reveal/{n}.md').read().replace(f'# Reveal: {n}',f'# Reveal for packet {p}: {n}',1)
    rv=rv.replace('both models','the model')
    open(HERE+f'packets/reveal/{p}.md','w').write(rv)
    ov=len(set(sets[p]['hi']+sets[p]['lo'])&r1ids)
    print(f'{p} {n:32s} deepest rank used hi {sets[p]["max_rank_hi"]:3d} lo {sets[p]["max_rank_lo"]:3d}; posts also in round-1 packets: {ov}')
json.dump({'key':key,'sets':sets},open('data/key.json','w'),indent=1)
# held-out
r1coded=set(json.load(open(R1+'holdout_ids.json'))['all'])
disc={i for v in sets.values() for k in ('hi','lo') for i in v[k]}
ix={int(i):j for j,i in enumerate(D['ids'])}; ids=[int(i) for i in D['ids']]
H={}
for n in targets:
    p=pid[n]; dauth={D['author'][ix[i]] for i in sets[p]['hi']+sets[p]['lo']}
    ok=elig&np.array([(i not in disc) and (i not in r1coded) and (a not in dauth) for i,a in zip(ids,D['author'])])
    top=np.where(ok&(P[n]>=.9))[0]; bot=np.where(ok&(P[n]<=.1))[0]
    H[p]={'hi':[ids[j] for j in nrng.choice(top,60,replace=False)],'lo':[ids[j] for j in nrng.choice(bot,60,replace=False)]}
okr=elig&np.array([(i not in disc) and (i not in r1coded) for i in ids])
R=[ids[j] for j in nrng.choice(np.where(okr)[0],1500,replace=False)]
allids=sorted(set(R)|{i for v in H.values() for k in ('hi','lo') for i in v[k]})
json.dump({'holdout':H,'random':R,'all':allids},open(HERE+'holdout_ids.json','w'))
print('held-out 60/end x',len(H),'; random',len(R),'; union to code',len(allids))
