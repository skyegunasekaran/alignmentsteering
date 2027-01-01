"""List rule (decided 2026-12-30): a post needs >= 50 words of its own text to appear in the main ranked lists.
Own text = body after the title line, with URLs, markdown link targets and image markup removed (link anchor text counts).
Words = runs of >= 2 letters. Posts below the minimum are still scored and stay in the warm-up; lists show them in a
separate 'too little text to judge' section."""
import json, re, numpy as np, os
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; os.makedirs(H + 'lists', exist_ok=True)
A = json.load(open(H + 'inputs/all.json')); clean = np.load(H + 'audit/eligible_clean_ids.npy')
img = re.compile(r'!\[[^\]]*\]\([^)]*\)'); tgt = re.compile(r'\]\([^)]*\)'); url = re.compile(r'https?://\S+|www\.\S+')
def own(t):
    body = t.split('\n', 1)[1] if '\n' in t else ''
    body = url.sub(' ', tgt.sub('] ', img.sub(' ', body)))
    return len(re.findall(r'[A-Za-z]{2,}', body))
w = np.array([own(A[int(i)]) for i in clean]); stub = clean[w < 50]
np.savez(H + 'lists/own_words.npz', ids=clean, own_words=w); np.save(H + 'lists/stub_ids.npy', stub)
open(H + 'lists/RULES.md', 'w').write(__doc__ + '\n')
warm = set(np.load(H + 'warm/warm_ids.npy').tolist())
print(f'stubs: {len(stub)} of {len(clean)} clean posts ({100*len(stub)/len(clean):.1f}%); in warm set {len(set(stub.tolist()) & warm)}; '
      f'with >=1 link {sum(1 for i in stub if re.search(r"https?://|\]\(", A[int(i)]))}')
