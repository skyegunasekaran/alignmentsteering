import json, numpy as np
from scipy import sparse
from scipy.stats import spearmanr
from common import load
S='data/'
D=load(); N=D['names']; zq,zs,zc=D['zq'],D['zs'],D['zc']
X=sparse.load_npz(S+'dtm.npz').tocsr(); V=np.array(json.load(open(S+'vocab.json')))
sf=np.load(S+'surface.npz'); F=sf['F']; FN=list(sf['names'])
Q=np.load(S+'quality.npz'); elig=(~Q['form'])&(D['nq']>=250)
def pct(x): return np.argsort(np.argsort(x))/(len(x)-1)
G=np.concatenate([zq,zs],1).mean(1); gq,gs=zq.mean(1),zs.mean(1)
prior=np.asarray(X[elig].sum(0)).ravel()+0.0; a0=prior/prior.sum()*1000.0  # informative Dirichlet, total 1000
dfreq=np.asarray((X[elig]>0).sum(0)).ravel()
def logodds(a,b):
    ya=np.asarray(X[a].sum(0)).ravel()+0.0; yb=np.asarray(X[b].sum(0)).ravel()+0.0
    na,nb,A0=ya.sum(),yb.sum(),a0.sum()
    d=np.log((ya+a0)/(na+A0-ya-a0))-np.log((yb+a0)/(nb+A0-yb-a0))
    v=1/(ya+a0)+1/(yb+a0); z=d/np.sqrt(v)
    # require the word to occur in >=8 docs of the union to avoid one-post words
    dA=np.asarray((X[a]>0).sum(0)).ravel(); dB=np.asarray((X[b]>0).sum(0)).ravel()
    z[(dA+dB)<12]=0; return z
out={}; lines=[]
targets=list(N)+['general']
for n in targets:
    if n=='general': pq,ps,sc=pct(gq),pct(gs),G
    else: c=N.index(n); pq,ps,sc=pct(zq[:,c]),pct(zs[:,c]),zc[:,c]
    top=elig&(pq>=.9)&(ps>=.9); bot=elig&(pq<=.1)&(ps<=.1)
    z=logodds(np.where(top)[0],np.where(bot)[0])
    up=np.argsort(-z)[:30]; dn=np.argsort(z)[:30]
    out[n]={'toward':[(V[i],round(float(z[i]),1)) for i in up],'away':[(V[i],round(float(z[i]),1)) for i in dn]}
    lines.append(f'\n## {n}  (top {top.sum()}, bottom {bot.sum()})\nTOWARD: '+', '.join(f'{V[i]}({z[i]:.0f})' for i in up[:25])+'\nAWAY:   '+', '.join(f'{V[i]}({z[i]:.0f})' for i in dn[:25]))
open('lexical_logodds_prose.md','w').write('# Word log-odds, consensus top-10% vs bottom-10% (informative Dirichlet prior; z-scores)\n'+'\n'.join(lines))
json.dump(out,open('lexical_logodds_prose.json','w'))
# surface features: Spearman with consensus z, and OLS R^2 (features + topic + log len), on eligible posts
E=np.where(elig)[0]
Fz=(F[E]-F[E].mean(0))/F[E].std(0)
Fr=np.column_stack([np.argsort(np.argsort(F[E][:,j]))/len(E) for j in range(F.shape[1])])  # rank-transform for robustness
T=D['topic'][E]; Tr=np.argsort(np.argsort(T))/len(E)
def r2(y,M):
    M=np.column_stack([np.ones(len(y)),M]); b=np.linalg.lstsq(M,y,rcond=None)[0]; e=y-M@b; return 1-e.var()/y.var()
rows=[]
for n in targets:
    y=G[E] if n=='general' else zc[E,N.index(n)]
    rho=[spearmanr(F[E][:,j],y)[0] for j in range(F.shape[1])]
    rows.append((n,r2(y,Fr),r2(y,np.column_stack([Fr,Tr])),r2(y,Tr[:,None]),rho))
L=['# Surface features vs consensus z (eligible posts, n=%d)\n'%len(E),'R² columns: surface features (rank-transformed, 25 features) / + topic rating / topic alone. Then Spearman ρ of each feature.\n','| target | R² surf | R² surf+topic | R² topic | '+' | '.join(FN)+' |','|'+'---|'*(4+len(FN))]
for n,a,b,t,rho in rows: L.append(f'| {n} | {a:.3f} | {b:.3f} | {t:.3f} | '+' | '.join(f'{r:+.2f}' for r in rho)+' |')
open('surface_stats_prose.md','w').write('\n'.join(L))
for n,a,b,t,rho in rows: print(f'{n:32s} R2 surf {a:.3f}  +topic {b:.3f}  topic {t:.3f}   top: '+', '.join(f'{FN[j]} {rho[j]:+.2f}' for j in np.argsort(-np.abs(rho))[:5]))
