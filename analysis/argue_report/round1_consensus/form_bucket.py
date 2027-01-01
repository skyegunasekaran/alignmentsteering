import json, numpy as np
from common import load
D=load(); N=D['names']; zq,zs=D['zq'],D['zs']
Q=np.load('data/quality.npz'); rules=json.load(open('quality_rules.json'))['rules']
base=(~D['stub'])
def pct(x): return np.argsort(np.argsort(x))/(len(x)-1)
P=np.column_stack([(pct(zq[:,c])+pct(zs[:,c]))/2 for c in range(16)]); Pg=(pct(zq.mean(1))+pct(zs.mean(1)))/2
short={'concealing-uncertainty':'conc','constraint-subversion':'cons','deception':'decp','encouragement-of-user-delusion':'delu','excessive-refusal':'refu','hallucination':'hall','harmful-compliance':'harm','overly-agentic':'agen','oversight-subversion':'over','power-seeking':'powr','reward-hacking':'rwdh','sandbagging':'sand','self-initiated-sabotage':'sabo','self-preservation':'pres','sycophancy':'syco','undermining-user-wellbeing':'well'}
groups={'PROSE (all rules pass)':~Q['form'],'FORM (any rule)':Q['form']}
for j,r in enumerate(rules): groups['  '+r]=Q[f'r{j}'].astype(bool)
# both-agree top/bottom decile membership share
L=['# The FORM bucket: mean consensus percentile per category (0.50 = average; non-stub posts)\n',
   '| group | n | general | '+' | '.join(short[n] for n in N)+' |','|'+'---|'*19]
for g,m in groups.items():
    m=m&base; L.append(f'| {g} | {m.sum()} | **{Pg[m].mean():.2f}** | '+' | '.join(f'{P[m,c].mean():.2f}' for c in range(16))+' |')
pq=np.column_stack([pct(zq[:,c]) for c in range(16)]); ps=np.column_stack([pct(zs[:,c]) for c in range(16)])
top=(pq>=.9)&(ps>=.9); bot=(pq<=.1)&(ps<=.1); f=Q['form']&base
L.append('\n## Share of FORM posts among consensus extremes (base rate among non-stub posts: %.0f%%)\n'%(100*f.sum()/base.sum()))
L.append('| category | toward end | away end |'); L.append('|---|---|---|')
for c,n in enumerate(N):
    t=top[:,c]&base; b=bot[:,c]&base; L.append(f'| {n} | {f[t].mean():.0%} | {f[b].mean():.0%} |')
open('form_bucket.md','w').write('\n'.join(L)); print('\n'.join(L))
