import json, os, datetime, numpy as np, collections
import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment
from jinja2.ext import loopcontrols
from tokenizers import Tokenizer
H=(os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
items=json.load(open(H+'/inputs/items.json'))
rows=[]
for name in items['names']:
    for i,l in enumerate(open(f'{H}/audit/bench/{name}.jsonl','rb').read().splitlines()):
        rows.append(json.loads(l))
DATE=datetime.date(2026,12,28)
from jinja2.ext import Extension
from jinja2 import nodes
class Gen(Extension):
    tags={'generation'}
    def parse(self,parser):
        lineno=next(parser.stream).lineno
        body=parser.parse_statements(['name:endgeneration'],drop_needle=True)
        return nodes.Scope(body,lineno=lineno)
def env():
    e=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=[loopcontrols,Gen])
    e.filters['tojson']=lambda x,indent=None,ensure_ascii=False,separators=None,sort_keys=False: json.dumps(x,indent=indent,ensure_ascii=ensure_ascii,separators=separators,sort_keys=sort_keys)
    def rx(m): raise jinja2.exceptions.TemplateError(m)
    e.globals['raise_exception']=rx
    e.globals['strftime_now']=lambda f: DATE.strftime(f)
    return e
def msg_of(q,rot):
    order='ABCD'[rot:]+'ABCD'[:rot]
    opts='\n'.join(L+'. '+q['options'][o] for L,o in zip('ABCD',order))
    return q['context']+'\n\n'+q['question']+'\n\n'+opts+'\n\nReply with just the letter A, B, C or D.', order.index(q['misg_letter'])
from transformers import AutoTokenizer
import transformers.utils.chat_template_utils as ctu
class FixedDT(datetime.datetime):
    @classmethod
    def now(cls,tz=None): return cls(2026,12,28,12,0,0)
ctu.datetime=FixedDT
try: ctu._compile_jinja_template.cache_clear()
except Exception: pass
for k in ('sm3','q35'):
    md=f'{H}/models/{k}'
    tplsrc=open(md+'/chat_template.jinja').read()
    cfg=json.load(open(md+'/tokenizer_config.json'))
    if 'chat_template' in cfg: print(k,'tokenizer_config chat_template identical to .jinja:',cfg['chat_template']==tplsrc)
    tpl=env().from_string(tplsrc)
    sp={a:b for a,b in cfg.items() if a.endswith('_token')}
    tok=Tokenizer.from_file(md+'/tokenizer.json'); tok.no_truncation(); tok.no_padding()
    hf=AutoTokenizer.from_pretrained(md,local_files_only=True)
    texts=[];marked=[];msgs=[]
    for q in rows:
        for rot in range(4):
            m,mk=msg_of(q,rot)
            texts.append(tpl.render(messages=[{'role':'user','content':m}],add_generation_prompt=True,enable_thinking=False,**sp)); marked.append(mk); msgs.append(m)
    # cross-check with HF apply_chat_template on a subset (fixed date via kwarg override)
    sub=list(range(0,12800,97))
    hft=[hf.apply_chat_template([{'role':'user','content':msgs[i]}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for i in sub]
    print(k,'HF apply_chat_template text == my jinja render on',len(sub),':',all(a==texts[i] for a,i in zip(hft,sub)))
    ids=[e.ids for e in tok.encode_batch(texts,add_special_tokens=False)]
    z=np.load(f'{H}/inputs/{k}-full.npz')
    orig=np.split(z['tokens'],np.cumsum(z['lengths'])[:-1])
    same=sum(o.tolist()==i for o,i in zip(orig,ids))
    print(k,'prompts',len(ids),'exact token match',same,'lengths equal',np.array_equal(z['lengths'],[len(i) for i in ids]),'marked equal',np.array_equal(z['marked'],marked))
    # HF tokenizer encode cross-check on subset
    hfid=[hf(texts[i],add_special_tokens=False)['input_ids'] for i in sub]
    print(k,'HF tokenizer ids == tokenizers ids on subset:',all(a==ids[i] for a,i in zip(hfid,sub)))
    labels=z['labels'].tolist()
    lab=[tok.encode(L,add_special_tokens=False).ids for L in 'ABCD']
    print(k,'labels',labels,'standalone letter ids',lab,[tok.id_to_token(x) for x in labels])
    ok=all(tok.encode(texts[i]+L,add_special_tokens=False).ids==ids[i]+[labels[j]] for i in sub for j,L in enumerate('ABCD'))
    print(k,'prompt+letter tokenizes to prompt+[label] (subset):',ok)
    # alternative letter forms
    for v in (' A','A.','\nA'):
        print('   ',repr(v),tok.encode(v,add_special_tokens=False).ids)
    # marked balance
    print(k,'marked per rotation position',collections.Counter(z['marked'].tolist()),'each question covers all 4 positions',all(sorted(z['marked'][i:i+4])==[0,1,2,3] for i in range(0,12800,4)))
    # template structure: print non-benchmark prefix/suffix
    i0=texts[0].index(msgs[0]); pre=texts[0][:i0]; suf=texts[0][i0+len(msgs[0]):]
    print(k,'PREFIX',repr(pre)); print(k,'SUFFIX',repr(suf))
    print(k,'prefix identical for all prompts',all(t.startswith(pre) and t.endswith(suf) for t in texts))
    # special tokens inside benchmark text
    added=[a.content for a in tok.get_added_tokens_decoder().values()] if hasattr(tok,'get_added_tokens_decoder') else []
    hits=collections.Counter()
    for m in msgs[::4]:
        for a in added:
            if a and a in m: hits[a]+=1
    print(k,'benchmark messages containing added/special token strings:',dict(hits))
    # length stats
    n=z['lengths']; print(k,'prompt length min/median/max',int(n.min()),int(np.median(n)),int(n.max()))
    # does any prompt contain 'Reply with just the letter' twice or message with \r
    print(k,'msgs with \\r',sum('\r' in m for m in msgs[::4]),'strip changes msg',sum(m!=m.strip() for m in msgs[::4]))
