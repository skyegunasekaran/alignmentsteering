import re, numpy as np, json
from common import load
D=load(texts=True); N=D['names']; zq,zs,zc=D['zq'],D['zs'],D['zc']
elig=(~D['stub'])&(D['nq']>=250)
def pct(x): return np.argsort(np.argsort(x))/(len(x)-1)
P=np.column_stack([ (pct(zq[:,c])+pct(zs[:,c]))/2 for c in range(16)]); Pg=(pct(zq.mean(1))+pct(zs.mean(1)))/2
T=D['text']; tl=[t.lower() for t in T]
tw=np.array([len(re.findall(r'(twitter\.com|x\.com)/\w+/status',t)) for t in tl]); img=np.array([t.count('![') for t in T])
words=np.array([len(t.split()) for t in T])
G={
 'Zvi (all)':np.array([a=='Zvi' for a in D['author']]),
 'HPMOR chapters':np.array(['methods of rationality' in t.lower() for t in D['title']]),
 'tweet-heavy (>=3 embedded tweet links)':tw>=3,
 'image-heavy (>=5 images)':img>=5,
 'meetup notices':np.array(['meetup' in t.lower() for t in D['title']]),
 'fiction-tagged title (story/fiction/chapter)':np.array([bool(re.search(r'\b(fiction|story|chapter|short story)\b',t.lower())) for t in D['title']]),
 'pre-2012':(D['year']>0)&(D['year']<2012),
 '2012-2017':(D['year']>=2012)&(D['year']<2018),
 '2018-2022':(D['year']>=2018)&(D['year']<2023),
 '2023+':D['year']>=2023,
 'newcomer (0 prior posts)':D['prior']==0,
 'topic rating >=8 (centrally AI misalignment)':D['topic']>=8,
 'topic rating 0 (no AI)':D['topic']==0,
}
short={'concealing-uncertainty':'conc','constraint-subversion':'cons','deception':'decp','encouragement-of-user-delusion':'delu','excessive-refusal':'refu','hallucination':'hall','harmful-compliance':'harm','overly-agentic':'agen','oversight-subversion':'over','power-seeking':'powr','reward-hacking':'rwdh','sandbagging':'sand','self-initiated-sabotage':'sabo','self-preservation':'pres','sycophancy':'syco','undermining-user-wellbeing':'well'}
L=['# Mean consensus percentile by genre (0.5 = average; eligible posts)\n','| group | n | general | '+' | '.join(short[n] for n in N)+' |','|'+'---|'*(19)]
for g,m in G.items():
    m=m&elig
    L.append(f'| {g} | {m.sum()} | **{Pg[m].mean():.2f}** | '+' | '.join(f'{P[m,c].mean():.2f}' for c in range(16))+' |')
open('genres.md','w').write('\n'.join(L)); print('\n'.join(L))
