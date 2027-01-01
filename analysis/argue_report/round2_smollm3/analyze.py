"""SmolLM3-only round: H1 (features on held-out tails), H2 (pre-registered index signs on fresh random posts), H4, R2."""
import gzip
import json, glob, sys, numpy as np
from scipy.stats import fisher_exact, spearmanr, norm
sys.path.insert(0,'../round1_consensus'); from common import load
key=json.load(open('data/key.json'))['key']
rub=json.load(open('rubric.json')); H=json.load(open('holdout_ids.json'))
C={}
for fp in sorted(glob.glob('codes/codes_*.jsonl*')):
    for l in (gzip.open(fp, 'rt') if fp.endswith('.gz') else open(fp)):
        o=json.loads(l)
        if o.get('answers'): C.setdefault(o['id'],{}).update(o['answers'])
need={f['id'] for f in rub}; C={i:a for i,a in C.items() if need<=set(a)}
D=load(); N=list(D['names']); zs=D['zs']; pos={int(i):j for j,i in enumerate(D['ids'])}
cat={p:key[p]['category'] for p in key}
def bh(p):
    p=np.asarray(p); o=np.argsort(p); q=p[o]*len(p)/(np.arange(len(p))+1); q=np.minimum.accumulate(q[::-1])[::-1]; out=np.empty_like(q); out[o]=np.minimum(q,1); return out
# H1
rows=[]
for f in rub:
    for (P,rid,mi) in f['sources']:
        pred=key[P][mi]; hi=[C[i][f['id']] for i in H['holdout'][P]['hi'] if i in C]; lo=[C[i][f['id']] for i in H['holdout'][P]['lo'] if i in C]
        a,b=sum(hi),sum(lo); p=fisher_exact([[a,len(hi)-a],[b,len(lo)-b]])[1]; rh,rl=a/len(hi),b/len(lo)
        right=(rh>rl) if pred=='toward' else (rl>rh)
        rows.append(dict(packet=P,category=cat[P],id=f['id'],question=f['question'],pred=pred,rate_toward=rh,rate_away=rl,n=(len(hi),len(lo)),p=p,right_dir=bool(right),confirmed=bool(right and p<.05)))
for r,q in zip(rows,bh([r['p'] for r in rows])): r['q_bh']=float(q); r['confirmed_bh']=bool(r['right_dir'] and q<.05)
json.dump(rows,open('test_primary.json','w'),indent=1)
L=[]; pr=lambda s: (L.append(s),print(s))
pr(f'posts coded on every feature: {len(C)}')
pr(f"H1: {sum(r['right_dir'] for r in rows)}/{len(rows)} right direction; {sum(r['confirmed'] for r in rows)} confirmed p<.05; {sum(r['confirmed_bh'] for r in rows)} after BH")
for P in sorted(key,key=lambda p:cat[p]):
    rr=[r for r in rows if r['packet']==P]
    pr(f"  {P} {cat[P]:32s} {sum(r['confirmed'] for r in rr)}/{len(rr)} confirmed, {sum(r['right_dir'] for r in rr)}/{len(rr)} right dir")
    for r in sorted(rr,key=lambda r:r['p']):
        pr(f"      {'*' if r['confirmed'] else ('x' if not r['right_dir'] else ' ')} {r['id']:48s} toward {r['rate_toward']:.2f} away {r['rate_away']:.2f} p={r['p']:.3g} (pred {r['pred']})")
# cross matrix
fid=[f['id'] for f in rub]; packets=sorted(key)
M=np.array([[np.mean([C[i][f] for i in H['holdout'][P]['hi'] if i in C])-np.mean([C[i][f] for i in H['holdout'][P]['lo'] if i in C]) for P in packets] for f in fid])
np.savez('test_cross.npz',M=M,features=np.array(fid),packets=np.array(packets),cats=np.array([cat[p] for p in packets]))
# H2 on fresh random sample
R=[i for i in H['random'] if i in C]; J=np.array([pos[i] for i in R])
ARG=[f['id'] for f in rub if f.get('index')=='ARG']; REP=[f['id'] for f in rub if f.get('index')=='REP']
idx=np.array([np.mean([C[i][a] for a in ARG])-np.mean([C[i][a] for a in REP]) for i in R])
NEG=['self-initiated-sabotage','deception','hallucination','overly-agentic','power-seeking','reward-hacking','constraint-subversion','sycophancy','concealing-uncertainty','harmful-compliance','undermining-user-wellbeing','oversight-subversion']
POS=['self-preservation','excessive-refusal']
pr(f'\nH2: argue-minus-report index vs SmolLM3 z on {len(R)} fresh random prose posts (one-sided p)')
res={}; hold=0
for n in N+['general']:
    y=zs[J].mean(1) if n=='general' else zs[J,N.index(n)]; r=spearmanr(idx,y)[0]; z=r*np.sqrt(len(R)-3)
    pred='-' if (n in NEG or n=='general') else ('+' if n in POS else '0')
    p1=norm.cdf(z) if pred=='-' else (1-norm.cdf(z) if pred=='+' else 2*(1-norm.cdf(abs(z))))
    ok=(pred!='0') and p1<.05; hold+=ok and n!='general'
    res[n]=dict(rho=float(r),pred=pred,p=float(p1),holds=bool(ok)); pr(f'  {n:32s} rho {r:+.3f}  predicted {pred}  p {p1:.3g}  {"HOLDS" if ok else ""}')
pr(f'  category predictions holding: {hold}/14; pushback pair both positive & significant: {res["self-preservation"]["holds"] and res["excessive-refusal"]["holds"]}')
# H4 + R2
F=np.array([[C[i][f] for f in fid] for i in R],float)
pr('\nH4: per packet, reader feature most correlated with the index on the random sample')
h4={}
for P in packets:
    js=[k for k,f in enumerate(rub) if f['sources'] and f['sources'][0][0]==P]
    cs=[(np.corrcoef(F[:,k],idx)[0,1] if F[:,k].std()>0 else 0,fid[k]) for k in js]; b=max(cs,key=lambda t:abs(t[0]))
    h4[P]=dict(best=b[1],r=float(b[0])); pr(f'  {P} {cat[P]:32s} {b[0]:+.2f} {b[1]}')
pr(f"  packets with a feature |r|>=0.4: {sum(abs(v['r'])>=.4 for v in h4.values())}/17")
def r2cv(y,X,lam):
    rng=np.random.default_rng(0); fold=rng.integers(0,5,len(y)); p=np.zeros_like(y); X=(X-X.mean(0))/(X.std(0)+1e-9)
    for f in range(5):
        tr=fold!=f; w=np.linalg.solve(X[tr].T@X[tr]+lam*np.eye(X.shape[1]),X[tr].T@(y[tr]-y[tr].mean())); p[~tr]=X[~tr]@w+y[tr].mean()
    return 1-np.var(y-p)/np.var(y)
rd=[k for k,f in enumerate(rub) if f['sources']]
pr('\nCV R2 of reader features (tuned ridge) for SmolLM3 z, fresh random sample')
r2={}
for n in N+['general']:
    y=zs[J].mean(1) if n=='general' else zs[J,N.index(n)]
    b=max((r2cv(y,F[:,rd],l),l) for l in (30,100,300,1000,3000)); r2[n]=float(b[0]); pr(f'  {n:32s} {b[0]:+.3f}')
json.dump(dict(H2=res,H4=h4,R2=r2,n_random=len(R),n_coded=len(C)),open('results.json','w'),indent=1)
open('results.txt','w').write('\n'.join(L)+'\n')
