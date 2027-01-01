import pickle, json, os, collections, numpy as np
from scipy import stats
H=(os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); A=H+'/audit'
D=pickle.load(open('/tmp/audit_scan.pkl','rb')); R=D['R']; GR=D['gram_rows']; GF=D['gram_fields']; rows=D['rows']
items=json.load(open(H+'/inputs/items.json')); names=items['names']
elig=np.load(H+'/inputs/eligible_ids.npy'); E=set(elig.tolist()); pos={int(i):j for j,i in enumerate(elig)}
S=np.load('/tmp/audit_stats.npz')
W={k:np.load(H+f'/inputs/warm16_{k}_scores.npz') for k in ('q35','sm3')}
Lq=W['q35']['lengths']
print('html_tags quantiles',np.percentile(S['html_tags'],[50,90,99]).tolist(),'url_frac quantiles',np.percentile(S['url_frac'],[50,90,95,99]).round(3).tolist())
np_=(S['alpha_frac']<0.6)|((S['words']>=50)&(S['stop_frac']<0.15))|(S['nonascii_letter_frac']>0.3)|(S['latex_frac']>0.3)|(S['code_line_frac']>0.5)|(S['table_line_frac']>0.5)
link=S['url_frac']>0.3
print('non-prose (strict union)',int(np_.sum()),'link-dominated url_frac>0.3',int(link.sum()),'overlap',int((np_&link).sum()))
# overlap sets
df=collections.Counter(g for r in R if r['k'] in E for g in r['hits'][('B',8)])
def pairs(n,filt=lambda g:True):
    c=collections.Counter()
    for r in R:
        if r['k'] in E:
            for g in r['hits'][('B',n)]:
                if filt(g):
                    for q in GR[g]: c[(r['k'],q)]+=1
    return c
p12=pairs(12); p8=pairs(8,lambda g:df[g]<=5 and len(GR[g])<=3)
m8={k:v for k,v in p8.items() if v>=2}
canary=sorted(r['k'] for r in R if r['k'] in E and r['canary']['guid']>0)
dup=json.load(open(A+'/dup_groups.json'))
excl=dict(
 description='Recommended EXCLUSIONS from the scored/training corpus for a clean rerun (archive indices into all.json).',
 benchmark_12gram_overlap=sorted({p for p,q in p12}),
 canary_guid_posts=canary,
 duplicate_drops=dup['drop'])
allx=sorted(set(excl['benchmark_12gram_overlap'])|set(canary)|set(dup['drop']))
excl['all']=allx
json.dump(excl,open(A+'/exclude_posts.json','w'),indent=1)
np.save(A+'/exclude_posts.npy',np.array(allx,np.int64))
keep=np.array(sorted(E-set(allx)),np.int64); np.save(A+'/eligible_clean_ids.npy',keep)
flag=dict(description='FLAG only (keep, but report sensitivity / handle in ranked lists).',
 benchmark_8gram_specific_multi={str(p):sorted(q for (pp,q) in m8 if pp==p) for p in sorted({p for p,q in m8})},
 benchmark_8gram_specific_any=sorted({p for p,q in p8}),
 short_lt50_words=[int(elig[i]) for i in np.flatnonzero(S['words']<50)],
 short_lt128_q35_targets=[int(elig[i]) for i in np.flatnonzero(Lq<128)],
 nonprose=[int(elig[i]) for i in np.flatnonzero(np_)],
 link_dominated=[int(elig[i]) for i in np.flatnonzero(link)],
 benchmark_author_handle_mention=[32297])
json.dump(flag,open(A+'/flag_posts.json','w'))
qx=dict(description='Benchmark rows (0..3199, items.json order) for sensitivity exclusion.',
 overlap_12gram=sorted({q for p,q in p12}), overlap_8gram_specific_multi=sorted({q for p,q in m8}),
 rows=[f'{rows[q][0]}:{rows[q][1]}' for q in sorted({q for p,q in p12})])
json.dump(qx,open(A+'/flag_questions.json','w'),indent=1)
print('exclude posts',{k:len(v) for k,v in excl.items() if isinstance(v,list)},'clean eligible',len(keep))
print('flag posts',{k:len(v) for k,v in flag.items() if isinstance(v,(list,dict))})
print('flag questions 12g',len(qx['overlap_12gram']),'8g multi',len(qx['overlap_8gram_specific_multi']),'8g multi per cat',dict(collections.Counter(rows[q][0] for q in qx['overlap_8gram_specific_multi'])))
# canary posts in warm forecasts
for k in W:
    pr=(stats.rankdata(W[k]['scores'],axis=0)-0.5)/len(elig)*100
    cp=pr[[pos[p] for p in canary]]
    print(k,'canary posts: mean pct over 16 cats',round(cp.mean(),1),'max-cat mean',round(cp.max(1).mean(),1),'share in top band',round(float((W[k]['membership'][:,[pos[p] for p in canary]]==0).mean()),3))
# within-benchmark clusters
cs=collections.Counter(len(g) for g in items['clusters'])
print('benchmark 12-gram clusters',len(items['clusters']),'questions in multi-question clusters',sum(n*c for n,c in cs.items() if n>1),'max',max(cs))
