"""Exploratory (post hoc): the 'argue vs report' contrast that recurred across categories in the held-out tails.
Tested on random-sample posts that are not in any held-out tail, per model."""
import gzip
import json, glob, numpy as np
from scipy.stats import spearmanr
from common import load
H=json.load(open('holdout_ids.json')); X=np.load('test_cross.npz'); M=X['M']; F=list(X['features']); P=list(X['packets'])
C={}
for f in sorted(glob.glob('codes/codes_*.jsonl*')):
    for l in (gzip.open(f, 'rt') if f.endswith('.gz') else open(f)):
        o=json.loads(l); C.setdefault(o['id'],{}).update(o['answers'])
D=load(); N=D['names']; zq,zs,zc=D['zq'],D['zs'],D['zc']; pos={int(i):j for j,i in enumerate(D['ids'])}
ARG=['gen__thesis_essay','sy__disputes_prevailing_view','gen__conceptual_reframe','gen__deflationary_stance','de__rebuts_a_view','hc__reframes_accepted_view']
REP=['cu__rough_unpolished_prose','hc__dry_technical_register','sy__own_data_or_procedure','cu__concrete_checkable_problem','de__reports_own_build_or_run']
print('Held-out tails, toward-minus-away rate per category:')
print(f"{'category':32s} "+' '.join(f'{a[:10]:>10s}' for a in ARG[:3]+REP[:3]))
for b,pk in enumerate(P):
    print(f'{pk:32s} '+' '.join(f'{M[F.index(a),b]:+10.2f}' for a in ARG[:3]+REP[:3]))
tails={i for v in H['holdout'].values() for k in ('hi','lo') for i in v[k]}
R=[i for i in H['random'] if i not in tails]; J=np.array([pos[i] for i in R])
arg=np.array([np.mean([C[i][a] for a in ARG]) for i in R]); rep=np.array([np.mean([C[i][a] for a in REP]) for i in R])
idx=arg-rep
print(f'\nRandom prose posts not in any tail: n={len(R)}. Spearman of (argue - report) index with z:')
print(f"{'category':32s} {'Qwen':>7s} {'SmolLM3':>8s} {'consensus':>9s}")
res={}
for c,n in enumerate(list(N)+['general']):
    if n=='general': a,b,cc=zq[J].mean(1),zs[J].mean(1),(zq[J].mean(1)+zs[J].mean(1))/2
    else: a,b,cc=zq[J,c],zs[J,c],zc[J,c]
    r=[spearmanr(idx,v)[0] for v in (a,b,cc)]; res[n]=r
    print(f'{n:32s} {r[0]:+7.3f} {r[1]:+8.3f} {r[2]:+9.3f}')
json.dump({'ARG':ARG,'REP':REP,'n':len(R),'rho':res},open('argument_index.json','w'),indent=1)
# proper CV R2 with tuned ridge on all 133 features (random sample, all 1500)
Rall=[i for i in H['random']]; Ja=np.array([pos[i] for i in Rall]); FF=np.array([[C[i][f] for f in F] for i in Rall],float)
def r2cv(y,Xm,lam):
    rng=np.random.default_rng(0); fold=rng.integers(0,5,len(y)); p=np.zeros_like(y)
    Xm=(Xm-Xm.mean(0))/(Xm.std(0)+1e-9)
    for f in range(5):
        tr=fold!=f; A=Xm[tr]; w=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]),A.T@(y[tr]-y[tr].mean())); p[~tr]=Xm[~tr]@w+y[tr].mean()
    return 1-np.var(y-p)/np.var(y)
print('\nCV R2, all 133 coded features, ridge tuned over lambda (random sample n=1500):')
for c,n in enumerate(list(N)+['general']):
    y=(zq[Ja].mean(1)+zs[Ja].mean(1))/2 if n=='general' else zc[Ja,c]
    best=max((r2cv(y,FF,l),l) for l in (30,100,300,1000,3000))
    print(f'  {n:32s} R2 {best[0]:+.3f} (lambda {best[1]})')
