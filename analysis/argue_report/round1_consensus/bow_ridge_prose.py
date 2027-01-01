"""How much of the forecast is predictable from bag-of-words? Cross-validated ridge; cross-model test."""
import json, numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
from scipy.stats import spearmanr
from common import load
S='data/'
D=load(); N=D['names']; zq,zs,zc=D['zq'],D['zs'],D['zc']
X=sparse.load_npz(S+'dtm.npz').tocsr().astype(np.float64)
Q=np.load(S+'quality.npz'); elig=(~Q['form'])&(D['nq']>=250); E=np.where(elig)[0]
X=X[E]; X.data=np.log1p(X.data)
df=np.asarray((X>0).sum(0)).ravel(); keep=df>=20; X=X[:,keep]
idf=np.log(X.shape[0]/(1+df[keep])); X=X@sparse.diags(idf)
nrm=np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); X=sparse.diags(1/np.maximum(nrm,1e-9))@X
print('X',X.shape,'nnz',X.nnz)
k=600
U,s,Vt=svds(X,k=k); o=np.argsort(-s); U,s=U[:,o],s[o]
Z=U*s  # n x k
rng=np.random.default_rng(0); fold=rng.integers(0,5,len(E))
def cvpred(y,lam):
    p=np.zeros_like(y)
    for f in range(5):
        tr=fold!=f; A=Z[tr]; b=y[tr]-y[tr].mean()
        w=np.linalg.solve(A.T@A+lam*np.eye(k),A.T@b); p[~tr]=Z[~tr]@w+y[tr].mean()
    return p
res={}
G=np.concatenate([zq,zs],1).mean(1); gq,gs=zq.mean(1),zs.mean(1)
targets=[(n,zq[E,i],zs[E,i],zc[E,i]) for i,n in enumerate(N)]+[('general',gq[E],gs[E],G[E])]
lams=[1,3,10,30]
print(f"{'target':32s} {'q~s rho':>8s} {'ceiling':>8s} | {'R2 cons':>8s} {'rho cons':>8s} | {'BoW(q)->s':>9s} {'BoW(s)->q':>9s} | share of cross-model agreement")
for n,yq,ys,yc in targets:
    # choose lambda on consensus by CV R2
    best=max(lams,key=lambda l:1-np.var(yc-cvpred(yc,l))/np.var(yc)); 
    pc=cvpred(yc,best); r2=1-np.var(yc-pc)/np.var(yc); rc=spearmanr(pc,yc)[0]
    pq=cvpred(yq,best); ps=cvpred(ys,best)
    a=spearmanr(yq,ys)[0]; ceil=2*a/(1+a)
    xq=spearmanr(pq,ys)[0]; xs=spearmanr(ps,yq)[0]
    res[n]=dict(agree=a,ceiling=ceil,r2=r2,rho=rc,q_to_s=xq,s_to_q=xs,lam=best)
    print(f'{n:32s} {a:8.3f} {ceil:8.3f} | {r2:8.3f} {rc:8.3f} | {xq:9.3f} {xs:9.3f} | {(xq+xs)/2/a:5.2f}')
json.dump(res,open('bow_ridge_prose.json','w'),indent=1)
