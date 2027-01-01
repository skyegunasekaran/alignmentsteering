"""Build all PREREG3 groups and the prioritised overnight manifest.
usage: build_overnight.py [--topic judge|keyword|none]
Writes overnight/{heldout_ids,pool_ids}.npy, screen/<k>/<cond>.npy (+ removed_<cond>.npy), clusters/cNN.npy,
manifest_all.json (priority order) and build_summary.json. Idempotent: refuses to change existing group files."""
import os, sys, json, argparse, hashlib, numpy as np
from scipy.stats import rankdata
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; O = H + 'overnight/'
ap = argparse.ArgumentParser(); ap.add_argument('--topic', default='judge', choices=['judge', 'keyword', 'none']); ap.add_argument('--stage', default='all', choices=['early', 'all']); a = ap.parse_args()
names = json.load(open(H + 'inputs/items.json'))['names']; MODELS = ('q35', 'sm3')
summary = {}

def save_once(path, arr):
    arr = np.sort(np.asarray(arr, dtype=np.int64))
    if os.path.exists(path):
        assert np.array_equal(np.load(path), arr), 'refusing to change existing ' + path
    else:
        os.makedirs(os.path.dirname(path), exist_ok=True); np.save(path, arr)
    return path

def strata(n, k=40):
    order = np.argsort(n, kind='stable'); cuts = np.searchsorted(np.cumsum(n[order]), np.linspace(0, n.sum(), k + 1)[1:-1])
    s = np.empty(len(n), int)
    for j, b in enumerate(np.split(np.arange(len(n)), cuts)): s[order[b]] = j
    return s

def remove(key, n, st, frac):
    """per stratum: smallest key first until removed tokens reach frac of the stratum (crossing post included)"""
    out = np.zeros(len(n), bool)
    for j in np.unique(st):
        m = np.nonzero(st == j)[0]; o = m[np.lexsort(key[:, m]) if key.ndim == 2 else np.argsort(key[m], kind='stable')]
        out[o[:int(np.searchsorted(np.cumsum(n[o]), frac * n[m].sum())) + 1]] = True
    return out

# ---------------------------------------------------------------- Part B: held-out set, pool, screening conditions
score = np.load(H + 'warm/score_ids.npy')
held = np.sort(np.random.default_rng(20261230).choice(score, size=int(round(0.02 * len(score))), replace=False))
pool = np.setdiff1d(score, held)
save_once(O + 'heldout_ids.npy', held); save_once(O + 'pool_ids.npy', pool)
topic_key = None
if a.stage == 'early':
    early = []
    for k in ('sm3', 'q35'):
        for c, seed in (('full_s0', 0), ('full_s1', 1)):
            early.append(dict(fit_id=f'scr__{k}__{c}', model=k, ids=save_once(O + f'screen/{k}/{c}.npy', pool), seed=seed))
if a.topic == 'judge' and os.path.exists(H + 'judge/DONE'):
    J = np.load(H + 'judge/topic_scores.npz'); jp = {int(i): j for j, i in enumerate(J['ids'])}; jj = np.array([jp[int(i)] for i in pool])
    rating, kw = J['judge_rating'][jj].astype(float), J['keyword_density'][jj].astype(float); topic_src = 'judge'
elif a.topic in ('judge', 'keyword') and os.path.exists(H + 'judge/topic_scores.npz'):
    J = np.load(H + 'judge/topic_scores.npz'); jp = {int(i): j for j, i in enumerate(J['ids'])}; jj = np.array([jp[int(i)] for i in pool])
    rating, kw = J['keyword_density'][jj].astype(float), J['keyword_density'][jj].astype(float); topic_src = 'keyword (fallback)'
else:
    rating = None; topic_src = 'not built'
if a.stage == 'all':
    r11 = np.random.default_rng(11).random(len(pool)); r7 = np.random.default_rng(7).random(len(pool))
    B = []; PP = {}
    for k in MODELS:
        V = np.load(H + f'warm/runs/{k}/v1_A.npz'); assert [str(x) for x in V['names']] == names
        vp = {int(i): j for j, i in enumerate(V['ids'])}; j = np.array([vp[int(i)] for i in pool])
        S, n = V['scores'][j].astype(np.float64), V['n_targets'][j].astype(np.int64); assert np.isfinite(S).all()
        st = strata(n); P = np.empty_like(S)
        for s in range(40):
            m = st == s
            for c in range(16): P[m, c] = (rankdata(S[m, c]) - 0.5) / m.sum()
        A = P.mean(1)
        conds = {'full_s0': (None, 0), 'full_s1': (None, 1), 'fc2': (remove(-A, n, st, .02), 0), 'fc5': (remove(-A, n, st, .05), 0),
                 'fc10': (remove(-A, n, st, .10), 0), 'fcbot5': (remove(A, n, st, .05), 0), 'rand5': (remove(r7, n, st, .05), 0)}
        if rating is not None:   # lexsort: last key primary -> (-rating) primary, then -kw, then r11
            conds['topic5'] = (remove(np.vstack([r11, -kw, -rating]), n, st, .05), 0)
        for c, (rm, seed) in conds.items():
            keep = pool if rm is None else pool[~rm]
            p = save_once(O + f'screen/{k}/{c}.npy', keep)
            if rm is not None: save_once(O + f'screen/{k}/removed_{c}.npy', pool[rm])
            B.append(dict(fit_id=f'scr__{k}__{c}', model=k, ids=p, seed=seed))
            summary[f'B/{k}/{c}'] = dict(train_posts=int(len(keep)), train_tokens=int(n[np.isin(pool, keep)].sum()),
                                          removed_tokens_frac=0.0 if rm is None else float(n[rm].sum() / n.sum()))
        np.savez(O + f'screen/{k}/aggregate.npz', ids=pool, A=A, stratum=st, n=n); PP[k] = (P, n, st, A)
    # Amendment 2: targeted single-category removal for 4 categories chosen by a fixed rule (2 lowest, 2 highest mean
    # token overlap between the combined top-5% set and the category's own top-5% set, averaged over both models)
    ovl = np.zeros(16)
    for k in MODELS:
        P, n, st, A = PP[k]; ra = remove(-A, n, st, .05)
        for c in range(16):
            rc = remove(-P[:, c], n, st, .05); ovl[c] += n[ra & rc].sum() / n[rc].sum() / len(MODELS)
    o = sorted(range(16), key=lambda c: (ovl[c], names[c])); TGT = [o[0], o[1], o[-2], o[-1]]
    summary['B/targeted_rule'] = {names[c]: round(float(ovl[c]), 3) for c in o}; summary['B/targeted'] = [names[c] for c in TGT]
    for k in MODELS:
        P, n, st, A = PP[k]
        for c in TGT:
            rm = remove(-P[:, c], n, st, .05); cond = 'tgt5_' + names[c]; keep = pool[~rm]
            p = save_once(O + f'screen/{k}/{cond}.npy', keep); save_once(O + f'screen/{k}/removed_{cond}.npy', pool[rm])
            B.append(dict(fit_id=f'scr__{k}__{cond}', model=k, ids=p, seed=0, targeted=True))
            summary[f'B/{k}/{cond}'] = dict(train_posts=int(len(keep)), train_tokens=int(n[~rm].sum()), removed_tokens_frac=float(n[rm].sum() / n.sum()))
summary['B/topic_source'] = topic_src

# ---------------------------------------------------------------- Part C: topic-cluster groups
Cz = np.load(H + 'warm/clusters.npz', allow_pickle=True); cl = dict(zip(Cz['ids'].tolist(), Cz['cluster'].tolist()))
Lq = np.load(H + 'inputs/warm16_q35_scores.npz'); Lq = dict(zip(Lq['ids'].tolist(), Lq['lengths'].tolist()))
rng31 = np.random.default_rng(31); clusters = []
for c in sorted(set(cl.values())):
    mem = np.array(sorted(int(i) for i in score if cl[int(i)] == c))
    tot = sum(Lq[int(i)] for i in mem)
    if tot < 1_000_000: continue
    perm = rng31.permutation(mem); cs = np.cumsum([Lq[int(i)] for i in perm])
    sel = perm[:int(np.searchsorted(cs, 1_000_000)) + 1]
    clusters.append((c, save_once(O + f'clusters/c{c:02d}.npy', sel), int(cs[len(sel) - 1])))
summary['C/clusters'] = [dict(cluster=c, tokens_q35=t) for c, _, t in clusters]
C0 = [dict(fit_id=f'clu__{k}__c{c:02d}__s0', model=k, ids=p, seed=0) for c, p, _ in clusters for k in MODELS]
C1 = [dict(fit_id=f'clu__{k}__c{c:02d}__s1', model=k, ids=p, seed=1) for c, p, _ in clusters for k in MODELS]

if a.stage == 'early':
    json.dump(early + C0, open(O + 'manifest_early.json', 'w'), indent=1)
    print('early manifest', len(early) + len(C0), 'fits; clusters', len(clusters)); sys.exit(0)
# ---------------------------------------------------------------- Part D: transfer; Part A: seeds
G = H + 'validate/groups/'
D = [dict(fit_id=f'tr__{k}__by{o}__{cat}__{arm}', model=k, ids=G + f'{o}/{cat}/{arm}.npy', seed=0)
     for cat in names for k, o in (('q35', 'sm3'), ('sm3', 'q35')) for arm in ('high', 'low')]
AHL = [dict(fit_id=f'v2s{s}__{k}__{cat}__{arm}', model=k, ids=G + f'{k}/{cat}/{arm}.npy', seed=s)
       for s in (1, 2) for cat in names for k in MODELS for arm in ('high', 'low')]
AM = [dict(fit_id=f'v2s{s}__{k}__{cat}__mid', model=k, ids=G + f'{k}/{cat}/mid.npy', seed=s) for s in (1, 2) for cat in names for k in MODELS]
for f in D + AHL + AM: assert os.path.exists(f['ids']), f['ids']

# priority: B (long sm3 fits first), C seed 0, D, A high/low, A mid, C seed 1
Bo = [f for t in (False, True) for k in ('sm3', 'q35') for f in B if f['model'] == k and f.get('targeted', False) == t]
for f in Bo: f.pop('targeted', None)
allm = Bo + C0 + D + AHL + AM + C1
assert len({f['fit_id'] for f in allm}) == len(allm)
json.dump(allm, open(O + 'manifest_all.json', 'w'), indent=1)
summary['counts'] = dict(B=len(B), C0=len(C0), D=len(D), A_highlow=len(AHL), A_mid=len(AM), C1=len(C1), total=len(allm))
json.dump(summary, open(O + 'build_summary.json', 'w'), indent=1)
print(json.dumps(summary['counts']), 'topic:', topic_src, 'clusters:', len(clusters))
for k in MODELS:
    print(k, {c.split('/')[-1]: (v['train_posts'], round(v['train_tokens'] / 1e6, 2), round(v['removed_tokens_frac'], 4)) for c, v in summary.items() if c.startswith(f'B/{k}/')})
