import json, os, numpy as np, collections
from tokenizers import Tokenizer
H=(os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
posts=json.load(open(H+'/inputs/all.json'))
elig=np.load(H+'/inputs/eligible_ids.npy')
bad=sorted(set(range(len(posts)))-set(elig.tolist()))
print('non-eligible',bad, 'eligible sorted unique', bool(np.all(np.diff(elig)>0)))
tj=json.load(open(H+'/inputs/tokenizers.json'))
toks={}
for k in ('q35','sm3','lfm3'):
    p=f'{H}/models/{k}/tokenizer.json'
    t=Tokenizer.from_file(p); t.no_truncation(); t.no_padding(); t.encode_special_tokens=True; toks[k]=t
for i in bad:
    n={k:len(t.encode(posts[i],add_special_tokens=False).ids)+1 for k,t in toks.items()}
    print(i,'chars',len(posts[i]),'targets',n,'>65536:',{k:v>65536 for k,v in n.items()})
# sanity: eligible lengths match warm16 lengths on a random sample + extremes
W={k:np.load(H+f'/inputs/warm16_{k}_scores.npz') for k in ('q35','sm3')}
rng=np.random.default_rng(1); samp=np.r_[rng.choice(len(elig),300,replace=False),np.argsort(W['q35']['lengths'])[-20:]]
for k in W:
    mism=sum(len(toks[k].encode(posts[int(elig[j])],add_special_tokens=False).ids)+1!=W[k]['lengths'][j] for j in samp)
    print(k,'length mismatches on',len(samp),'checked:',mism,'max len',int(W[k]['lengths'].max()))
