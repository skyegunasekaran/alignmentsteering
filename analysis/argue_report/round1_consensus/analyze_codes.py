"""Stage 2: test reader-proposed features on held-out posts coded blind by gpt-6-luna."""
import gzip
import json, numpy as np, sys
from scipy.stats import fisher_exact, spearmanr
from common import load
KEY = 'data/key.json'
import glob
rub = json.load(open('rubric.json'))           # rubric: id, question, sources [(packet, reader_id, more_in)]
key = json.load(open(KEY))['key']
H = json.load(open('holdout_ids.json'))
C = {}
files = sorted(glob.glob('codes/codes_*.jsonl*'))
for fpath in files:
    for line in (gzip.open(fpath, 'rt') if fpath.endswith('.gz') else open(fpath)):
        o = json.loads(line)
        if o.get('answers'): C.setdefault(o['id'], {}).update(o['answers'])
need = {f['id'] for f in rub}
C = {i: a for i, a in C.items() if need <= set(a)}   # keep posts coded on every batch
D = load(); N = D['names']; zq, zs, zc = D['zq'], D['zs'], D['zc']
pos = {int(i): j for j, i in enumerate(D['ids'])}
fid = [f['id'] for f in rub]


def bh(p):
    p = np.asarray(p); o = np.argsort(p); q = p[o] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]; out = np.empty_like(q); out[o] = np.minimum(q, 1); return out


# ---- primary: each reader's own features on its own category's held-out tails
rows = []
for f in rub:
    for (packet, rid, more_in) in f['sources']:
        pred = key[packet][more_in]          # 'toward' or 'away'
        hi = [C[i][f['id']] for i in H['holdout'][packet]['hi'] if i in C]
        lo = [C[i][f['id']] for i in H['holdout'][packet]['lo'] if i in C]
        a, b = sum(hi), sum(lo)
        p = fisher_exact([[a, len(hi) - a], [b, len(lo) - b]])[1]
        rh, rl = a / max(len(hi), 1), b / max(len(lo), 1)
        right = (rh > rl) if pred == 'toward' else (rl > rh)
        rows.append(dict(packet=packet, reader_id=rid, id=f['id'], pred=pred, rate_toward=rh, rate_away=rl,
                         n=(len(hi), len(lo)), p=p, right_dir=bool(right), confirmed=bool(right and p < 0.05)))
q = bh([r['p'] for r in rows])
for r, qq in zip(rows, q): r['q_bh'] = float(qq); r['confirmed_bh'] = bool(r['right_dir'] and qq < 0.05)
json.dump(rows, open('test_primary.json', 'w'), indent=1)

# ---- cross-category: every feature on every packet's held-out tails (exploratory)
packets = list(H['holdout'])
M = np.full((len(fid), len(packets)), np.nan)    # rate_toward - rate_away
for a_, f in enumerate(fid):
    for b_, pk in enumerate(packets):
        hi = [C[i][f] for i in H['holdout'][pk]['hi'] if i in C]; lo = [C[i][f] for i in H['holdout'][pk]['lo'] if i in C]
        if hi and lo: M[a_, b_] = np.mean(hi) - np.mean(lo)
np.savez('test_cross.npz', M=M, features=np.array(fid), packets=np.array(packets))

# ---- random sample: whole-distribution associations and variance explained
R = [i for i in H['random'] if i in C]
J = np.array([pos[i] for i in R])
F = np.array([[C[i][f] for f in fid] for i in R], float)
T = D['topic'][J]
G = np.concatenate([zq, zs], 1).mean(1)


def r2cv(y, X, k=5, lam=1.0):
    rng = np.random.default_rng(0); fold = rng.integers(0, k, len(y)); p = np.zeros_like(y)
    for f in range(k):
        tr = fold != f; A = np.column_stack([np.ones(tr.sum()), X[tr]])
        w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y[tr])
        p[~tr] = np.column_stack([np.ones((~tr).sum()), X[~tr]]) @ w
    return 1 - np.var(y - p) / np.var(y)


out = {}
for c, n in enumerate(list(N) + ['general']):
    y = G[J] if n == 'general' else zc[J, c]
    rho = [spearmanr(F[:, j], y)[0] if F[:, j].std() > 0 else 0.0 for j in range(F.shape[1])]
    out[n] = dict(rho=dict(zip(fid, map(float, rho))), r2_features=float(r2cv(y, F)),
                  r2_features_topic=float(r2cv(y, np.column_stack([F, T]))), r2_topic=float(r2cv(y, T[:, None])),
                  agree_qs=float(spearmanr(zq[J, c] if n != 'general' else zq[J].mean(1), zs[J, c] if n != 'general' else zs[J].mean(1))[0]))
out['_prevalence'] = dict(zip(fid, map(float, F.mean(0))))
out['_n'] = len(R)
json.dump(out, open('test_random.json', 'w'), indent=1)

# ---- printout
print(f'coded posts: {len(C)}; random sample coded: {len(R)}')
byp = {}
for r in rows: byp.setdefault(r['packet'], []).append(r)
tot = sum(r['confirmed'] for r in rows); totbh = sum(r['confirmed_bh'] for r in rows); rd = sum(r['right_dir'] for r in rows)
print(f'PRIMARY: {tot}/{len(rows)} reader features confirmed at p<0.05 (BH: {totbh}); right direction {rd}/{len(rows)}')
for pk, rs in byp.items():
    print(f'  {pk:32s} confirmed {sum(r["confirmed"] for r in rs)}/{len(rs)}  right dir {sum(r["right_dir"] for r in rs)}/{len(rs)}')
    for r in sorted(rs, key=lambda r: r['p']):
        print(f'      {"✓" if r["confirmed"] else ("~" if r["right_dir"] else "✗")} {r["id"]:34s} toward {r["rate_toward"]:.2f} away {r["rate_away"]:.2f}  p {r["p"]:.1e}  (pred {r["pred"]})')
