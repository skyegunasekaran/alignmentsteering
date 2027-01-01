"""Prose-quality filter. A post goes to the FORM bucket if any rule fires; otherwise it is PROSE."""
import re, json, numpy as np
from common import load, CL
D=load(texts=True)
ow=np.load(CL/'lists/own_words.npz'); owm=dict(zip(ow['ids'].tolist(),ow['own_words'].tolist()))
own=np.array([owm.get(int(i),0) for i in D['ids']])
T=D['text']
tweets=np.array([len(re.findall(r'(?:twitter\.com|x\.com)/\w+/status',t)) for t in T])
imgs=np.array([t.count('![') for t in T])
urls=np.array([len(re.findall(r'https?://',t)) for t in T])
lines=[t.split('\n') for t in T]
bq=np.array([sum(len(l) for l in L if l.lstrip().startswith('>'))/max(sum(len(l) for l in L),1) for L in lines])
title=[t.lower() for t in D['title']]
meet=np.array([bool(re.search(r'meetup|meet-up|meetups|dojo|book club|reading group|picnic|solstice|unconference|meetups everywhere|schelling day',t)) for t in title])
announce=np.array([bool(re.search(r'\b(announcing|applications? (open|due)|we\'re hiring|is hiring|job opening|call for|open thread|link ?post|links? for|weekly|monthly|roundup|digest|newsletter|ai #\d+|covid-19: |#\d+:)',t)) for t in title])
rules={
 'short (<500 own words)':own<500,
 'meetup / event notice':meet,
 'announcement, roundup or thread (title)':announce,
 'embedded tweets (>=3)':tweets>=3,
 'image-heavy (>=1 image per 150 own words)':imgs*150>=np.maximum(own,1),
 'link-dense (>=1 URL per 40 own words)':urls*40>=np.maximum(own,1),
 'quote-heavy (>=35% of text in blockquotes)':bq>=0.35,
}
form=np.zeros(len(T),bool)
for k,m in rules.items(): form|=m
form|=D['stub']
np.savez('data/quality.npz',ids=D['ids'],form=form,own=own,tweets=tweets,imgs=imgs,urls=urls,bq=bq,**{f'r{j}':m for j,m in enumerate(rules.values())})
json.dump({'rules':list(rules)},open('quality_rules.json','w'))
print('posts',len(T),'FORM',form.sum(),f'({form.mean():.0%})','PROSE',(~form).sum())
for k,m in rules.items(): print(f'  {k:45s} {m.sum():6d}  (unique to this rule: {(m & (sum(mm for kk,mm in rules.items() if kk!=k)==0)).sum()})')
# how many current discovery posts are FORM?
K=json.load(open('data/key_round0.json'))['sets']
pos={int(i):j for j,i in enumerate(D['ids'])}
tot=0;f=0
for n,s in K.items():
    for e in ('hi','lo'):
        x=[form[pos[i]] for i in s[e]]; tot+=len(x); f+=sum(x)
    print(f"  packet {n:32s} FORM share: toward-end {np.mean([form[pos[i]] for i in s['hi']]):.0%}  away-end {np.mean([form[pos[i]] for i in s['lo']]):.0%}")
print('current packets FORM share overall',f/tot)
