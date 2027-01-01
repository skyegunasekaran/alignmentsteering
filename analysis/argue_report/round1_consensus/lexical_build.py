"""Build doc-term counts and surface features for all scored posts. Cached to data/ (large; not in git)."""
import json, re, numpy as np, collections
from scipy import sparse
from common import load
OUT='data/'
import os; os.makedirs(OUT,exist_ok=True)
D=load(texts=True)
W=re.compile(r"[a-z][a-z']+")
df=collections.Counter(); toks=[]
for t in D['text']:
    w=W.findall(t.lower()); toks.append(w); df.update(set(w))
vocab=sorted([w for w,c in df.items() if c>=40]); vi={w:i for i,w in enumerate(vocab)}
rows=[];cols=[];vals=[]
for r,w in enumerate(toks):
    c=collections.Counter(x for x in w if x in vi)
    rows+= [r]*len(c); cols+=[vi[k] for k in c]; vals+=list(c.values())
X=sparse.csr_matrix((vals,(rows,cols)),shape=(len(toks),len(vocab)),dtype=np.int32)
sparse.save_npz(OUT+'dtm.npz',X); json.dump(vocab,open(OUT+'vocab.json','w'))
# surface features
def rate(ws,S): return sum(1 for x in ws if x in S)/max(len(ws),1)*1000
I={'i','me','my','mine','myself',"i'm","i've","i'd","i'll"}; WE={'we','us','our','ours','ourselves',"we're","we've","we'll"}
YOU={'you','your','yours','yourself',"you're","you've","you'll","you'd"}; THEY={'he','she','him','her','his','they','them','their'}
HEDGE={'maybe','perhaps','might','probably','likely','possibly','seems','seem','arguably','somewhat','plausibly','uncertain'}
CERT={'certainly','definitely','clearly','obviously','surely','undoubtedly','always','never','must','proves','prove'}
MODAL={'should','must','ought','need','needs'}
NEG={'not',"don't","doesn't","isn't","can't","won't","no","never","nothing","didn't"}
AI={'ai','agi','asi','llm','llms','gpt','claude','model','models','alignment','aligned','misaligned','superintelligence','superintelligent','neural','training','trained','rlhf','agent','agents'}
FEEL={'feel','feeling','felt','love','fear','afraid','hope','sad','happy','angry','joy','pain','hurt','grief','lonely','beautiful'}
STORY={'said','asked','replied','looked','walked','smiled','whispered','nodded','she','he'}
feats={};names=['words','i','we','you','they','hedge','cert','modal','neg','ai','feel','story','qmark','excl','digits','math','code','links','headers','bullets','quote','sentlen','wordlen','ttr','dialog']
F=np.zeros((len(toks),len(names)))
for r,(t,w) in enumerate(zip(D['text'],toks)):
    n=max(len(w),1); sents=max(len(re.findall(r'[.!?](\s|$)',t)),1)
    F[r]=[np.log(n),rate(w,I),rate(w,WE),rate(w,YOU),rate(w,THEY),rate(w,HEDGE),rate(w,CERT),rate(w,MODAL),rate(w,NEG),rate(w,AI),rate(w,FEEL),rate(w,STORY),
          t.count('?')/n*1000,t.count('!')/n*1000,len(re.findall(r'\d',t))/max(len(t),1)*1000,(t.count('$')+t.count('\\frac')+t.count('\\('))/n*1000,t.count('```')/n*1000,
          len(re.findall(r'https?://',t))/n*1000,len(re.findall(r'(?m)^#+ ',t))/n*1000,len(re.findall(r'(?m)^\s*([-*]|\d+\.) ',t))/n*1000,len(re.findall(r'(?m)^>',t))/n*1000,
          n/sents,np.mean([len(x) for x in w]) if w else 0,len(set(w[:500]))/max(min(n,500),1),(t.count('“')+t.count('"'))/n*1000]
np.savez(OUT+'surface.npz',F=F,names=np.array(names),ids=D['ids'])
print('vocab',len(vocab),'docs',X.shape)
