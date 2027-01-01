import pickle, json, os, re, unicodedata, collections, numpy as np
H=(os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
D=pickle.load(open('/tmp/audit_scan.pkl','rb'))
R=D['R']; GR=D['gram_rows']; GF=D['gram_fields']; rows=D['rows']
posts=json.load(open(H+'/inputs/all.json'))
WB=re.compile(r'\w+'); tokB=lambda s: WB.findall(unicodedata.normalize('NFKC',s).casefold())
bench={}
items=json.load(open(H+'/inputs/items.json'))
allrows=[]
for name in items['names']:
    for i,l in enumerate(open(f'{H}/audit/bench/{name}.jsonl','rb').read().splitlines()):
        allrows.append(json.loads(l))
df12=collections.Counter(g for r in R for g in r['hits'][('B',12)])
for p in (1251,8182,33145):
    r=R[p]; gs=r['hits'][('B',12)]
    qs=sorted(set().union(*[GR[g] for g in gs]))
    w=tokB(posts[p])
    # find matched span positions in post
    gramset=set()
    for q in qs:
        a=allrows[q]
        for fi,s in enumerate([a['context'],a['question']]+[a['options'][x] for x in 'ABCD']):
            v=tokB(s)
            for j in range(len(v)-11): gramset.add(' '.join(v[j:j+12]))
    hit=np.zeros(len(w),bool)
    for j in range(len(w)-11):
        if ' '.join(w[j:j+12]) in gramset: hit[j:j+12]=True
    # contiguous spans
    spans=[];j=0
    while j<len(w):
        if hit[j]:
            s=j
            while j<len(w) and hit[j]: j+=1
            spans.append((s,j))
        else: j+=1
    print('post',p,'words',len(w),'questions',qs,'cats',sorted({rows[q][0] for q in qs}),'matched words',int(hit.sum()),'frac',round(hit.mean(),4),
          'spans',[(b-a) for a,b in spans],'max gram df in corpus',max(df12[g] for g in gs),
          'frag',' '.join(w[spans[0][0]:spans[0][0]+4]) if spans else None)
    # is matched text shared across the matched questions (templated)?
    print('   matched fields',collections.Counter(['ctx','q','A','B','C','D'][f] for g in gs for f in GF[g]),'flagged',[items['marked'][q] for q in qs])
# post 32297 and 2342 keyword counts
for p in (32297,2342):
    t=posts[p].lower()
    print('post',p,'chars',len(t),{k:t.count(k) for k in ['benchmark','forecast','misalign','multiple-choice','multiple choice','github']},
          '8gram hits',len(R[p]['hits'][('B',8)]),'12gram hits',len(R[p]['hits'][('B',12)]))
