"""FORM bucket on SmolLM3 percentiles only (judge-free)."""
import json, sys, numpy as np
sys.path.insert(0,'../round1_consensus'); from common import load
D=load(); N=list(D['names']); zs=D['zs']
Q=np.load('../round1_consensus/data/quality.npz'); rules=json.load(open('../round1_consensus/quality_rules.json'))['rules']
base=~D['stub']; f=Q['form']&base
def pct(x): return np.argsort(np.argsort(x))/(len(x)-1)
P=np.column_stack([pct(zs[:,c]) for c in range(16)]); Pg=pct(zs.mean(1))
L=['# FORM bucket, SmolLM3 only (mean percentile; 0.50 = average; non-stub posts)\n','| group | n | general | category range |','|---|---|---|---|']
groups={'PROSE':~Q['form'],'FORM (any rule)':Q['form']}
for j,r in enumerate(rules): groups[r]=Q[f'r{j}'].astype(bool)
for g,m in groups.items():
    m=m&base; pc=[P[m,c].mean() for c in range(16)]
    L.append(f'| {g} | {m.sum()} | {Pg[m].mean():.2f} | {min(pc):.2f} ({N[int(np.argmin(pc))]}) to {max(pc):.2f} ({N[int(np.argmax(pc))]}) |')
# share of FORM among the 15 most extreme per end (one per author; >=250 tokens, non-stub), and among the 10% tails
el=base&(D['nq']>=250)
def top15(s,desc):
    o=np.argsort(-s if desc else s); out=[];seen=set()
    for j in o:
        if not el[j] or D['author'][j] in seen: continue
        out.append(j); seen.add(D['author'][j])
        if len(out)==15: break
    return out
L+=['\n## FORM share at the extremes (base rate among non-stub posts: %.0f%%)\n'%(100*f.sum()/base.sum()),'| category | top 15 toward | top 15 away | top 10% toward | bottom 10% away |','|---|---|---|---|---|']
T=[];B=[]
for c,n in enumerate(N+['general']):
    s=zs.mean(1) if n=='general' else zs[:,c]; p=Pg if n=='general' else P[:,c]
    t=np.mean(f[top15(s,True)]); b=np.mean(f[top15(s,False)]); T.append(t); B.append(b)
    L.append(f'| {n} | {t:.0%} | {b:.0%} | {f[(p>=.9)&base].mean():.0%} | {f[(p<=.1)&base].mean():.0%} |')
L.append(f'\n16 categories: top-15 toward {min(T[:16]):.0%}-{max(T[:16]):.0%}, away {min(B[:16]):.0%}-{max(B[:16]):.0%}')
open('form_bucket_sm3.md','w').write('\n'.join(L)); print('\n'.join(L))
