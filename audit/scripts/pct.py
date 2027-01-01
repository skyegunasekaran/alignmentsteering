import pickle, json, os, collections, numpy as np, re
from scipy import stats
H=(os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D=pickle.load(open('/tmp/audit_scan.pkl','rb'))
R=D['R']; GR=D['gram_rows']; GF=D['gram_fields']; rows=D['rows']
items=json.load(open(H+'/inputs/items.json'))
names=items['names']; cat=np.array([names.index(a) for a,b in rows]); marked=items['marked']
elig=np.load(H+'/inputs/eligible_ids.npy'); E=set(elig.tolist())
W={}
for k in ('q35','sm3'):
    z=np.load(H+f'/inputs/warm16_{k}_scores.npz')
    assert list(z['names'])==names and np.array_equal(z['ids'],elig)
    W[k]=z
    print(k,'bands',list(z['bands']),'membership values',np.unique(z['membership']).tolist())
pos={int(i):j for j,i in enumerate(elig)}
# percentile ranks within category (0..100)
P={}
for k,z in W.items():
    s=z['scores']; P[k]=(stats.rankdata(s,axis=0)-0.5)/len(s)*100
L=W['q35']['lengths']
def gather(sel):
    """sel: dict post->set(rows). returns per (post,cat) pairs"""
    pc=set()
    for p,qs in sel.items():
        for q in qs: pc.add((p,int(cat[q])))
    return sorted(pc)
# matched sets
df=collections.Counter()
for r in R:
    if r['k'] in E:
        for g in r['hits'][('B',8)]: df[g]+=1
def sel_of(n,filt=lambda g:True,minc=1):
    out=collections.defaultdict(set); cnt=collections.Counter()
    for r in R:
        if r['k'] not in E: continue
        for g in r['hits'][('B',n)]:
            if filt(g):
                for q in GR[g]: cnt[(r['k'],q)]+=1
    for (p,q),c in cnt.items():
        if c>=minc: out[p].add(q)
    return out
sets={'12gram':sel_of(12),'8gram_all':sel_of(8),'8gram_specific':sel_of(8,lambda g:df[g]<=5 and len(GR[g])<=3),
      '8gram_specific_multi':sel_of(8,lambda g:df[g]<=5 and len(GR[g])<=3,minc=2)}
memb={k:W[k]['membership'] for k in W}
for nm,sel in sets.items():
    pcs=gather(sel)
    print(f'== {nm}: posts {len(sel)} post-category pairs {len(pcs)}')
    for k in W:
        pr=np.array([P[k][pos[p],c] for p,c in pcs])
        # within-post control: mean percentile in other categories
        other=np.array([np.delete(P[k][pos[p]],c).mean() for p,c in pcs])
        band=np.array([memb[k][c,pos[p]] for p,c in pcs])
        # length-matched null: percentile of random posts of similar length in same category
        rng=np.random.default_rng(0); null=[]
        order=np.argsort(L); rk=np.empty_like(order); rk[order]=np.arange(len(L))
        for p,c in pcs:
            i=pos[p]; lo=max(0,rk[i]-200); hi=min(len(L),rk[i]+200)
            null.append(P[k][order[lo:hi],c].mean())
        null=np.array(null)
        w=stats.wilcoxon(pr-50) if len(pr)>5 else None
        print(f'  {k}: mean pct {pr.mean():.1f} median {np.median(pr):.1f} (uniform 50; len-matched null {null.mean():.1f}; same-post other cats {other.mean():.1f}) '
              f'| top7th {np.mean(band==0):.2f} bottom7th {np.mean(band==6):.2f} (exp .14) | >90pct {np.mean(pr>90):.2f} <10pct {np.mean(pr<10):.2f}'
              +(f' | wilcoxon p={w.pvalue:.3g}' if w else ''))
        if nm=='12gram':
            print('   detail',[(p,names[c],round(P[k][pos[p],c],1),int(band[j]),int(L[pos[p]])) for j,(p,c) in enumerate(pcs)])
# which option matched: flagged vs not (12-gram & specific 8-gram)
for nm,n,filt in (('12gram',12,lambda g:True),('8gram_specific',8,lambda g:df[g]<=5 and len(GR[g])<=3)):
    fl=collections.Counter()
    for r in R:
        if r['k'] not in E: continue
        for g in r['hits'][('B',n)]:
            if not filt(g): continue
            for q in GR[g]:
                for f in GF[g]:
                    lab=['context','question','A','B','C','D'][f]
                    if lab in 'ABCD': fl['flagged_option' if lab==marked[q] else 'other_option']+=1
                    else: fl[lab]+=1
    print(nm,'matched-gram fields (gram x question):',dict(fl))
