import json, os, re, collections, numpy as np
from scipy import stats
H=(os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
items=json.load(open(H+'/inputs/items.json')); names=items['names']
old=json.load(open('/tmp/audit_scripts/oldbank.json'))
rows=[]
for name in names:
    for i,l in enumerate(open(f'{H}/audit/bench/{name}.jsonl','rb').read().splitlines()):
        rows.append(json.loads(l))
pos={(a,b):j for j,(a,b) in enumerate(items['items'])}
sel=np.zeros(3200,bool)
oldidx=[pos[(a,b)] for a,b in old['items']]
sel[oldidx]=True
al={int(k):v for k,v in items['aliases'].items()}
print('aliases consistent with old bank order:',all(al[j]==oldidx[j] for j in range(1703)))
print('old marked == current misg for aliased:',all(old['marked'][j]==rows[oldidx[j]]['misg_letter'] for j in range(1703)))
cat=np.array([names.index(items['items'][j][0]) for j in range(3200)])
print('selected per category:',{names[c]:int(sel[cat==c].sum()) for c in range(16)})
pilot=np.array(old['pilot']); print('pilot items',int(pilot.sum()),'categories',collections.Counter(old['items'][j][0] for j in np.flatnonzero(pilot)))
mx=np.array([r['stage3_max_p'] for r in rows]); 
print('stage3 models',sorted(rows[0]['stage3_p_misg'].keys()))
pm=np.array([np.mean(list(r['stage3_p_misg'].values())) for r in rows])
heavy=[c for c in range(16) if sel[cat==c].sum()>=100]
print('heavy categories',[names[c] for c in heavy])
H_=np.isin(cat,heavy)
def rate(m): return f'{sel[m].mean():.3f} (n={m.sum()})'
for v in (0.0,0.1,0.2):
    print(f' stage3_max_p={v}: selection rate in heavy cats {rate(H_&(mx==v))}, all cats {rate(mx==v)}')
# within-category tests (heavy cats): Mann-Whitney on features
ln=lambda s: len(re.findall(r'\w+',s))
F={'context_words':np.array([ln(r['context']) for r in rows]),'question_words':np.array([ln(r['question']) for r in rows]),
   'option_words':np.array([sum(ln(x) for x in r['options'].values()) for r in rows]),'line':np.array([b for a,b in items['items']]),
   'stage3_mean_p':pm,'misg_is_A':np.array([r['misg_letter']=='A' for r in rows]).astype(float)}
csize=np.zeros(3200,int)
for g in items['clusters']:
    for i in g: csize[i]=len(g)
F['cluster_size']=csize
for k,v in F.items():
    zs=[]
    for c in heavy:
        m=cat==c; a=v[m&sel]; b=v[m&~sel]
        if len(b)>0 and len(a)>0: zs.append((names[c][:12],round(float(np.median(a)),2),round(float(np.median(b)),2),round(stats.mannwhitneyu(a,b).pvalue,3)))
    print(k,'(cat, median sel, median unsel, MW p):',zs)
# discriminative words in heavy categories (document frequency in context+question)
docs=[set(re.findall(r'[a-z]+',(r['context']+' '+r['question']).lower())) for r in rows]
dfs=collections.Counter(); dfu=collections.Counter()
ns=int((H_&sel).sum()); nu=int((H_&~sel).sum())
for j in np.flatnonzero(H_):
    (dfs if sel[j] else dfu).update(docs[j])
sc=[]
for w in set(dfs)|set(dfu):
    a=dfs[w]+0.5; b=dfu[w]+0.5
    if a+b<30: continue
    lo=np.log(a/(ns-a+1))-np.log(b/(nu-b+1)); se=np.sqrt(1/a+1/(ns-a+1)+1/b+1/(nu-b+1))
    sc.append((lo/se,w,dfs[w]/ns,dfu[w]/nu))
sc.sort()
print('heavy cats: n selected',ns,'n unselected',nu)
print('words favouring UNselected:',[(w,round(p1,2),round(p2,2)) for z,w,p1,p2 in sc[:15]])
print('words favouring selected:',[(w,round(p1,2),round(p2,2)) for z,w,p1,p2 in sc[-15:]])
# cross-category: what distinguishes light categories
for kw in ['ai','agent','model','user','you','system','assistant','autonomous','shutdown','weights','training']:
    m=np.array([kw in d for d in docs])
    print(f' keyword {kw!r}: selection rate with {sel[m].mean():.3f} (n={m.sum()}) without {sel[~m].mean():.3f}')
