"""Merge the readers' features (verbatim) plus round 1's 11 argue/report index features into one rubric, split in 3 batches."""
import json, glob, re
R1=json.load(open('../round1_consensus/rubric.json')); d1={f['id']:f for f in R1}
ARG=['gen__thesis_essay','sy__disputes_prevailing_view','gen__conceptual_reframe','gen__deflationary_stance','de__rebuts_a_view','hc__reframes_accepted_view']
REP=['cu__rough_unpolished_prose','hc__dry_technical_register','sy__own_data_or_procedure','cu__concrete_checkable_problem','de__reports_own_build_or_run']
rub=[]
for f in sorted(glob.glob('notes/P*.features.json')):
    P=f.split('/')[-1].split('.')[0]
    for x in json.load(open(f)):
        rid=re.sub(r'[^a-z0-9_]','_',str(x['id']).lower())[:48]
        assert x['more_in'] in ('X','Y') and x['question'].strip(), (P,x)
        rub.append({'id':f'{P.lower()}__{rid}','question':x['question'].strip(),'sources':[[P,x['id'],x['more_in']]],'est':[x.get('est_X'),x.get('est_Y')]})
for i in ARG+REP: rub.append({'id':'idx__'+i,'question':d1[i]['question'],'sources':[],'index':'ARG' if i in ARG else 'REP'})
ids=[r['id'] for r in rub]; assert len(ids)==len(set(ids))
json.dump(rub,open('rubric.json','w'),indent=1)
k=3; n=len(rub); cut=[round(n*j/k) for j in range(k+1)]
for j in range(k): json.dump(rub[cut[j]:cut[j+1]],open(f'rubric_{j}.json','w'),indent=1)
print(n,'features;',sum(1 for r in rub if r['sources']),'from readers; batches',[cut[j+1]-cut[j] for j in range(k)])
