import pickle, json, os, re, unicodedata, collections, numpy as np
from multiprocessing import Pool
from scipy import stats
H=(os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D=pickle.load(open('/tmp/audit_scan.pkl','rb')); R=D['R']
elig=np.load(H+'/inputs/eligible_ids.npy'); E=set(elig.tolist()); pos={int(i):j for j,i in enumerate(elig)}
posts=json.load(open(H+'/inputs/all.json'))
WB=re.compile(r'\w+'); tokB=lambda s: WB.findall(unicodedata.normalize('NFKC',s).casefold())
def shingles(k):
    w=tokB(posts[k]); return {' '.join(w[j:j+5]) for j in range(max(len(w)-4,1))} if w else set()
# exact dups
for key in ('h_raw','h_norm','h_words'):
    g=collections.defaultdict(list)
    for r in R:
        if r['k'] in E: g[r[key]].append(r['k'])
    dg=[v for v in g.values() if len(v)>1]
    print(f'exact dup ({key}): groups {len(dg)}, posts in groups {sum(map(len,dg))}, removable {sum(len(v)-1 for v in dg)}, sizes {collections.Counter(map(len,dg))}')
    if key=='h_words': exact_groups=dg
# empty-word posts
# LSH
MH=np.stack([R[k]['mh'] for k in elig]); nsh=np.array([R[k]['nsh'] for k in elig])
cand=set()
b,rw=16,8
for bi in range(b):
    band=MH[:,bi*rw:(bi+1)*rw]
    keys=collections.defaultdict(list)
    for j,row in enumerate(map(bytes,band)):
        keys[row].append(j)
    for v in keys.values():
        if 1<len(v)<=200:
            for a in range(len(v)):
                for c in range(a+1,len(v)): cand.add((v[a],v[c]))
        elif len(v)>200: print('big bucket',len(v))
print('LSH candidate pairs',len(cand))
cand=sorted(cand)
def jac(pr):
    a,c=pr; A=shingles(int(elig[a])); C=shingles(int(elig[c]))
    if not A and not C: return (a,c,1.0,1.0)
    i=len(A&C); return (a,c,i/len(A|C), i/max(1,min(len(A),len(C))))
with Pool(120) as pool: J=pool.map(jac,cand,chunksize=64)
near=[(int(elig[a]),int(elig[c]),j,ct) for a,c,j,ct in J if j>=0.9]
print('near-dup pairs (Jaccard>=0.9 on 5-word shingles)',len(near))
# union-find groups
par={}
def f(x):
    par.setdefault(x,x)
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
for a,c,_,_ in near: par[f(a)]=f(c)
for v in exact_groups:
    for x in v[1:]: par[f(x)]=f(v[0])
grp=collections.defaultdict(list)
for x in list(par): grp[f(x)].append(x)
groups=[sorted(v) for v in grp.values() if len(v)>1]
print('dup groups (exact words + near>=0.9):',len(groups),'posts',sum(map(len,groups)),'removable',sum(len(v)-1 for v in groups),'sizes',collections.Counter(map(len,groups)).most_common(8))
mid=[x for x in J if 0.5<=x[2]<0.9]
print('pairs Jaccard 0.5-0.9:',len(mid))
# containment among candidates is limited by LSH on Jaccard; report anyway
# score agreement within dup groups
W={k:np.load(H+f'/inputs/warm16_{k}_scores.npz') for k in ('q35','sm3')}
L=W['q35']['lengths']; Ls=W['sm3']['lengths']
for k in W:
    s=W[k]['scores']
    pr=(stats.rankdata(s,axis=0)-0.5)/len(s)*100
    d=[np.abs(pr[pos[v[0]]]-pr[pos[x]]).mean() for v in groups for x in v[1:]]
    print(k,'mean |pct diff| within dup groups',round(float(np.mean(d)),2),'(random pair ~33)')
# keep-first rule: keep lowest index
drop_dup=sorted(x for v in groups for x in v[1:])
json.dump(dict(rule='keep lowest archive index per group; groups = identical word sequence (NFKC casefold \\w+) or 5-word-shingle Jaccard>=0.9 (MinHash LSH 16x8, verified exactly)',
   groups=groups,drop=drop_dup),open(H+'/audit/dup_groups.json','w'))
# short and non-prose
st={k:np.array([R[i][k] for i in elig]) for k in ('words','chars','alpha_frac','stop_frac','nonascii_letter_frac','url_frac','latex_frac','code_line_frac','table_line_frac','html_tags','lines')}
print('words==0',(st['words']==0).sum(),'chars<=1',(st['chars']<=1).sum())
for t in (20,50,100,200): print(f'words<{t}',(st['words']<t).sum())
for t in (16,32,64,128,256): print(f'q35 targets<{t}',(L<t).sum(),f'sm3<{t}',(Ls<t).sum())
print('word quantiles',np.percentile(st['words'],[1,5,25,50,75,95,99]).round().tolist())
long_=st['words']>=50
flags={'alpha_frac<0.6':st['alpha_frac']<0.6,'stopword_frac<0.15 (>=50w)':long_&(st['stop_frac']<0.15),
 'nonascii_letters>0.3':st['nonascii_letter_frac']>0.3,'url_frac>0.3':st['url_frac']>0.3,'latex_frac>0.3':st['latex_frac']>0.3,
 'code_lines>0.5':st['code_line_frac']>0.5,'table_lines>0.5':st['table_line_frac']>0.5,'html_tags>50':st['html_tags']>50}
for k,v in flags.items(): print(' ',k,int(v.sum()))
nonprose=np.zeros(len(elig),bool)
for v in flags.values(): nonprose|=v
print('non-prose union',int(nonprose.sum()),'of which also <50 words',int((nonprose&(st['words']<50)).sum()))
print('stop_frac quantiles (>=50w)',np.percentile(st['stop_frac'][long_],[0.1,1,5,50]).round(3).tolist())
print('alpha_frac quantiles',np.percentile(st['alpha_frac'],[0.1,1,5,50]).round(3).tolist())
short=st['words']<50
# forecast extremeness of short/nonprose posts
for k in W:
    s=W[k]['scores']; pr=(stats.rankdata(s,axis=0)-0.5)/len(s)*100
    ext=(pr>99)|(pr<1)
    top=(pr>99)
    for nm,m in (('short<50w',short),('nonprose',nonprose),('q35 targets<128',L<128),('all',np.ones(len(elig),bool))):
        print(f' {k} {nm}: n={m.sum()} share in top1% per cat {top[m].mean():.3f} in |extreme 1%| {ext[m].mean():.3f}; share of top-1% slots taken {top[m].sum()/top.sum():.3f}')
    # top-50 lists per category: how many are short or nonprose or dup
    t50=np.argsort(-s,axis=0)[:50]
    dset=set(pos[x] for x in drop_dup)
    print(f' {k} top-50 per category: short<50w {short[t50].mean():.3f}, <128 tokens {(L[t50]<128).mean():.3f}, nonprose {nonprose[t50].mean():.3f}, dup-dropped {np.isin(t50,list(dset)).mean():.3f}')
json.dump(dict(short_lt50_words=[int(elig[i]) for i in np.flatnonzero(short)],
   empty=[int(elig[i]) for i in np.flatnonzero(st['words']==0)],
   nonprose={k:[int(elig[i]) for i in np.flatnonzero(v)] for k,v in flags.items()}),open(H+'/audit/hygiene_flags.json','w'))
np.savez('/tmp/audit_stats.npz',ids=elig,**st,nonprose=nonprose)
