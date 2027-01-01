import json, numpy as np
from common import load
KEY='data/key.json'
D=load(); N=D['names']; zq,zs,zc=D['zq'],D['zs'],D['zc']
K=json.load(open(KEY))['sets']
Q=np.load('data/quality.npz'); assert (Q['ids']==D['ids']).all()
elig=(~Q['form'])&(D['nq']>=250)
def pct(x): return np.argsort(np.argsort(x))/(len(x)-1)
ix={int(i):j for j,i in enumerate(D['ids'])}
rng=np.random.default_rng(20261231)
gq,gs=zq.mean(1),zs.mean(1)
H={}
for n in list(N)+['general']:
    if n=='general': pq,ps=pct(gq),pct(gs)
    else: c=N.index(n); pq,ps=pct(zq[:,c]),pct(zs[:,c])
    disc=set(K[n]['hi']+K[n]['lo']); dauth={D['author'][ix[i]] for i in disc}
    ok=elig&np.array([(int(i) not in disc) and (a not in dauth) for i,a in zip(D['ids'],D['author'])])
    top=np.where(ok&(pq>=.9)&(ps>=.9))[0]; bot=np.where(ok&(pq<=.1)&(ps<=.1))[0]
    H[n]={'hi':[int(D['ids'][j]) for j in rng.choice(top,60,replace=False)],'lo':[int(D['ids'][j]) for j in rng.choice(bot,60,replace=False)]}
R=[int(D['ids'][j]) for j in rng.choice(np.where(elig)[0],1500,replace=False)]
allids=sorted(set(R)|{i for v in H.values() for k in ('hi','lo') for i in v[k]})
json.dump({'holdout':H,'random':R,'all':allids},open('holdout_ids.json','w'))
print('held-out posts per end 60 x',len(H),'; random',len(R),'; union',len(allids))
