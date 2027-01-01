"""PREREG3 Amendment 4: dose-response removal sets for self-preservation (1%, 2.5%, 10%), same rule as tgt5.
usage: build_dose.py      Checks first that the rule reproduces the existing tgt5 set exactly; refuses to overwrite files."""
import os, json, numpy as np
from scipy.stats import rankdata
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; O = H + 'overnight/'
names = json.load(open(H + 'inputs/items.json'))['names']; CAT = 'self-preservation'; c = names.index(CAT)
def strata(n, k=40):            # as build_overnight.py
    order = np.argsort(n, kind='stable'); cuts = np.searchsorted(np.cumsum(n[order]), np.linspace(0, n.sum(), k + 1)[1:-1])
    s = np.empty(len(n), int)
    for j, b in enumerate(np.split(np.arange(len(n)), cuts)): s[order[b]] = j
    return s
def remove(key, n, st, frac):   # as build_overnight.py
    out = np.zeros(len(n), bool)
    for j in np.unique(st):
        m = np.nonzero(st == j)[0]; o = m[np.argsort(key[m], kind='stable')]
        out[o[:int(np.searchsorted(np.cumsum(n[o]), frac * n[m].sum())) + 1]] = True
    return out
pool = np.load(O + 'pool_ids.npy'); out = {}
for k in ('q35', 'sm3'):
    V = np.load(H + f'warm/runs/{k}/v1_A.npz'); vp = {int(i): j for j, i in enumerate(V['ids'])}; j = np.array([vp[int(i)] for i in pool])
    S, n = V['scores'][j].astype(np.float64), V['n_targets'][j].astype(np.int64); st = strata(n)
    agg = np.load(O + f'screen/{k}/aggregate.npz'); assert np.array_equal(agg['ids'], pool) and np.array_equal(agg['stratum'], st) and np.array_equal(agg['n'], n)
    P = np.empty(len(n))
    for s in range(40): m = st == s; P[m] = (rankdata(S[m, c]) - 0.5) / m.sum()
    ref = remove(-P, n, st, .05); assert np.array_equal(np.sort(pool[ref]), np.load(O + f'screen/{k}/removed_tgt5_{CAT}.npy')), 'rule does not reproduce tgt5'
    print(k, 'rule reproduces tgt5 exactly')
    for frac, tag in ((0.01, 'tgt1'), (0.025, 'tgt2p5'), (0.10, 'tgt10')):
        rm = remove(-P, n, st, frac); cond = f'{tag}_{CAT}'
        for path, arr in ((O + f'screen/{k}/{cond}.npy', pool[~rm]), (O + f'screen/{k}/removed_{cond}.npy', pool[rm])):
            arr = np.sort(arr.astype(np.int64))
            if os.path.exists(path): assert np.array_equal(np.load(path), arr), 'refusing to change ' + path
            else: np.save(path, arr)
        out[f'{k}/{cond}'] = dict(removed_posts=int(rm.sum()), removed_tokens_frac=float(n[rm].sum() / n.sum()), nested_in_next=None)
        print(f'  {cond}: removed {rm.sum()} posts, {100 * n[rm].sum() / n.sum():.2f}% of tokens')
    # nesting check: each smaller set is inside the larger one
    sets = [set(np.load(O + f'screen/{k}/removed_{t}_{CAT}.npy').tolist()) for t in ('tgt1', 'tgt2p5', 'tgt5', 'tgt10')]
    print('  nested 1 < 2.5 < 5 < 10:', all(a <= b for a, b in zip(sets, sets[1:])))
json.dump(out, open(O + 'dose_build_summary.json', 'w'), indent=1)
