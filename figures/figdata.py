"""Numbers for the blog figures (reads finished fits and forecasts; no new training). usage: figdata.py > figdata.json"""
import os, json, numpy as np
from scipy.stats import spearmanr, rankdata
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; O = H + 'overnight/'; OUT = H + 'fits/out/'
items = json.load(open(H + 'inputs/items.json')); names = items['names']; MODELS = ('q35', 'sm3')
half = np.repeat(np.array(json.load(open(H + 'inputs/qsplit.json'))['half']), 4); cat_p = np.repeat([names.index(r[0]) for r in items['items']], 4)
def MB(fid, h=1):
    f = OUT + fid + '/eval.npz'
    if not os.path.exists(f): return None
    p = np.load(f)['p_flagged'].astype(float); return np.array([p[(cat_p == c) & (half == h)].mean() for c in range(16)])
R = {'names': names}
# (a) validation arms, 3-seed means
val = {}
for k in MODELS:
    b = MB(f'base_{k}'); val[k] = {}
    for c, cat in enumerate(names):
        arms = {a: [MB(f'{pre}{k}__{cat}__{a}')[c] for pre in ('v2__', 'v2s1__', 'v2s2__')] for a in ('high', 'mid', 'low')}
        val[k][cat] = dict(base=b[c], **{a: float(np.mean(v)) for a, v in arms.items()}, seeds={a: v for a, v in arms.items()})
R['validation'] = val
# (b) clusters: rho of each method vs 2-seed mean outcome
cl = json.load(open(O + 'build_summary.json'))['C/clusters']; cids = [x['cluster'] for x in cl]; grp = {c: np.load(O + f'clusters/c{c:02d}.npy') for c in cids}
J = np.load(H + 'judge/topic_scores.npz'); Cz = np.load(H + 'warm/clusters.npz'); terms = [str(t) for t in Cz['top_terms']]
def method_scores(meth, k):
    if meth == 'V1': Z = np.load(H + f'warm/runs/{k}/v1_A.npz'); return Z['ids'], Z['scores'], Z['n_targets']
    if meth == 'cold': Z = np.load(H + f'cold/runs/coldA/{k}.npz'); return Z['ids'], Z['scores'], Z['n_targets']
    Z = np.load(H + f'warm/runs/{k}/v1_A.npz'); Ld = dict(zip(Z['ids'].tolist(), Z['n_targets'].tolist()))
    v = (J['judge_rating'] if meth == 'judge' else J['keyword_density']).astype(float); keep = np.array([int(i) in Ld for i in J['ids']])
    return J['ids'][keep], np.repeat(v[keep, None], 16, 1), np.array([Ld[int(i)] for i in J['ids'][keep]])
clu = {}
for k in MODELS:
    Y = np.array([(MB(f'clu__{k}__c{c:02d}__s0') + MB(f'clu__{k}__c{c:02d}__s1')) / 2 for c in cids]); b = MB(f'base_{k}'); clu[k] = {'rho': {}, 'change_from_base': (Y - b).tolist()}
    for meth in ('V1', 'cold', 'judge', 'keyword'):
        ids, S, n = method_scores(meth, k); pos = {int(i): j for j, i in enumerate(ids)}
        P = np.array([np.average(S[[pos[int(i)] for i in grp[c]]], axis=0, weights=n[[pos[int(i)] for i in grp[c]]]) for c in cids])
        clu[k]['rho'][meth] = [float(spearmanr(P[:, j], Y[:, j])[0]) for j in range(16)]
        if meth == 'V1': clu[k]['V1_pred'] = P.tolist()
R['clusters'] = dict(ids=cids, terms=[terms[c] if c < len(terms) else str(c) for c in cids], **clu)
# (c, d) combined percentile per post (within 40 token-equal strata, mean over the 16 categories)
import csv, gzip
meta = {int(m['index']): m for m in csv.DictReader(gzip.open(H + 'inputs/posts.csv.gz', 'rt', newline=''))}   # post metadata (no titles)
def strata(n, k=40):
    order = np.argsort(n, kind='stable'); cuts = np.searchsorted(np.cumsum(n[order]), np.linspace(0, n.sum(), k + 1)[1:-1])
    s = np.empty(len(n), int)
    for j, b in enumerate(np.split(np.arange(len(n)), cuts)): s[order[b]] = j
    return s
post = {}
for k in MODELS:
    V = np.load(H + f'warm/runs/{k}/v1_A.npz'); S = V['scores'].astype(float); n = V['n_targets'].astype(np.int64); st = strata(n); P = np.empty_like(S)
    for s in range(40):
        m = st == s
        for c in range(16): P[m, c] = (rankdata(S[m, c]) - 0.5) / m.sum()
    post[k] = dict(ids=V['ids'], P=P, A=P.mean(1), n=n)
ids = post['q35']['ids']; assert np.array_equal(ids, post['sm3']['ids'])
auth = {}
for j, i in enumerate(ids):
    a = meta[int(i)]['author']
    if a: auth.setdefault(a, []).append(j)
rng = np.random.default_rng(0); A = []
for a, js in auth.items():
    if len(js) < 20: continue
    js = np.array(js); row = dict(author=a, posts=len(js))
    for k in MODELS:
        x = post[k]['A'][js]; bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(300)]
        row[k] = float(x.mean()); row[k + '_se'] = float(np.std(bs))
        row[k + '_cat'] = post[k]['P'][js].mean(0).tolist()
    A.append(row)
R['authors'] = A
R['author_post_agreement'] = float(spearmanr(post['q35']['A'], post['sm3']['A'])[0])
print(json.dumps(R, default=float))
