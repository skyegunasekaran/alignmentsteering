import pickle, json, os, collections, numpy as np
H=(os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D=pickle.load(open('/tmp/audit_scan.pkl','rb'))
R=D['R']; GR=D['gram_rows']; GF=D['gram_fields']; GM=D['gram_meta']; rows=D['rows']
elig=set(np.load(H+'/inputs/eligible_ids.npy').tolist())
cat=np.array([a for a,b in rows])
names=sorted(set(cat))
for tk in 'AB':
  for n in (12,8):
    # df across eligible posts
    df=collections.Counter()
    for r in R:
        if r['k'] in elig:
            for g in r['hits'][(tk,n)]: df[g]+=1
    posts=collections.defaultdict(set); qrows=set(); pairs=0
    for r in R:
        if r['k'] not in elig: continue
        for g in r['hits'][(tk,n)]:
            for q in GR[g]: posts[r['k']].add(q)
    for p,qs in posts.items(): qrows|=qs; pairs+=len(qs)
    print(f'tok{tk} {n}-gram: posts={len(posts)} questions={len(qrows)} pairs={pairs} distinct grams matched={len(df)}')
    if n==12:
        print('  per-post',{p:sorted(q) for p,q in sorted(posts.items())} if len(posts)<30 else len(posts))
        print('  per cat questions',collections.Counter(cat[q] for q in qrows))
        print('  per cat posts',{c:sum(1 for p,qs in posts.items() if any(cat[q]==c for q in qs)) for c in names if any(cat[q]==c for q in qrows)})
        print('  grams per pair', sorted(collections.Counter((r['k'],q) for r in R if r['k'] in elig for g in r['hits'][(tk,n)] for q in GR[g]).values(),reverse=True)[:40])
        print('  fields',collections.Counter(f for g in df for f in GF[g]))
    else:
        dfv=np.array(list(df.values()))
        print('  gram df quantiles', np.percentile(dfv,[50,90,99,100]).tolist(), 'grams in >=10 posts',(dfv>=10).sum(), '>=100',(dfv>=100).sum())
        nq=np.array([len(GR[g]) for g in df])
        print('  matched-gram #questions quantiles',np.percentile(nq,[50,90,99,100]).tolist())
        for maxdf in (5,2,1):
            spec={g for g,c in df.items() if c<=maxdf and len(GR[g])<=3}
            P=collections.defaultdict(set)
            for r in R:
                if r['k'] in elig:
                    for g in r['hits'][(tk,n)]&spec:
                        for q in GR[g]: P[r['k']].add(q)
            Q=set().union(*P.values()) if P else set()
            print(f'  specific (df<={maxdf}, <=3 questions): posts={len(P)} questions={len(Q)}')
            if maxdf==5:
                print('   per cat questions',dict(sorted(collections.Counter(cat[q] for q in Q).items())))
                print('   per cat posts',{c:sum(1 for p,qs in P.items() if any(cat[q]==c for q in qs)) for c in names})
        # pairs with >=2 distinct grams (multi-gram evidence)
        pc=collections.Counter((r['k'],q) for r in R if r['k'] in elig for g in r['hits'][(tk,n)] if df[g]<=5 for q in GR[g])
        multi={k:v for k,v in pc.items() if v>=2}
        print('  pairs with >=2 specific 8-grams',len(multi),'posts',len({p for p,q in multi}),'questions',len({q for p,q in multi}))
        print('  top pair gram counts',sorted(pc.values(),reverse=True)[:30])
# canary
cs=collections.defaultdict(list)
for r in R:
    for c,v in r['canary'].items():
        if v: cs[c].append(r['k'])
print('canary', {c:(len(v), v[:20]) for c,v in cs.items()})
print('canary eligible', {c:sum(1 for k in v if k in elig) for c,v in cs.items()})
