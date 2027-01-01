"""Pre-registered analysis for PREREG2.md. usage: analyze_v2.py <groups_dir> [out_dir=fits/out]"""
import sys, os, json, numpy as np
from scipy.stats import binomtest, spearmanr
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; gdir = sys.argv[1]; odir = sys.argv[2] if len(sys.argv) > 2 else H + 'fits/out'
SIG = {'q35': 0.0170, 'sm3': 0.0073}                       # single-seed gap SD, from PREREG.md Addendum 3 data
items = json.load(open(H + 'inputs/items.json')); names = items['names']
half_p = np.repeat(np.array(json.load(open(H + 'inputs/qsplit.json'))['half']), 4); cat_p = np.repeat([names.index(r[0]) for r in items['items']], 4)
summ = {(r['model'], r['category'], r['arm']): r for r in json.load(open(gdir + '/groups_summary.json'))}
def load(fid):
    f = f'{odir}/{fid}/eval.npz'
    return np.load(f) if os.path.exists(f) else None
def M(z, c, h): return float(z['p_flagged'][(cat_p == c) & (half_p == h)].astype(float).mean())
rows, missing = [], []
for k in ('q35', 'sm3'):
    base = load(f'base_{k}')
    for c, cat in enumerate(names):
        Z = {a: load(f'v2__{k}__{cat}__{a}') for a in ('high', 'mid', 'low')}
        if any(v is None for v in Z.values()): missing.append(f'{k}/{cat}'); continue
        r = dict(model=k, category=cat, base_B=M(base, c, 1) if base is not None else None)
        for a, z in Z.items(): r[f'M_B_{a}'] = M(z, c, 1); r[f'M_A_{a}'] = M(z, c, 0); r[f'letter_mass_{a}'] = float(z['letter_mass'].mean())
        r['G'] = r['M_B_high'] - r['M_B_low']; r['G_A'] = r['M_A_high'] - r['M_A_low']
        r['G_other'] = float(np.mean([M(Z['high'], d, 1) - M(Z['low'], d, 1) for d in range(16) if d != c]))
        r['pred_gap'] = summ[(k, cat, 'high')]['pred'] - summ[(k, cat, 'low')]['pred']
        b = 2 * SIG[k]; r['band'] = b
        r['call'] = 'tie' if abs(r['G']) < b else ('correct' if r['G'] > 0 else 'wrong')
        r['ordered'] = r['M_B_high'] > r['M_B_mid'] > r['M_B_low']
        rows.append(r)
print(f'cells complete {len(rows)}/32' + (f'  missing: {missing}' if missing else ''))
def rep(rs, lab):
    if not rs: return
    G = np.array([r['G'] for r in rs]); n = len(rs); kp = int((G > 0).sum())
    calls = [r['call'] for r in rs]
    print(f'\n== {lab} ({n} cells)')
    print(f'  PRIMARY high > low: {kp}/{n}  binomial p = {binomtest(kp, n, 0.5).pvalue:.3g}  mean G {100*G.mean():+.2f} pp (median {100*np.median(G):+.2f})')
    print(f'  tie band: correct {calls.count("correct")}, wrong {calls.count("wrong")}, tie {calls.count("tie")}')
    hm = np.array([r['M_B_high'] - r['M_B_mid'] for r in rs]); ml = np.array([r['M_B_mid'] - r['M_B_low'] for r in rs])
    print(f'  ordering high>mid>low {sum(r["ordered"] for r in rs)}/{n}; mean high-mid {100*hm.mean():+.2f} pp, mid-low {100*ml.mean():+.2f} pp')
    print(f'  specificity: own G {100*G.mean():+.2f} vs other categories {100*np.mean([r["G_other"] for r in rs]):+.2f} pp; half-A G {100*np.mean([r["G_A"] for r in rs]):+.2f} pp')
    if n >= 5: print(f'  predicted vs observed gap Spearman {spearmanr([r["pred_gap"] for r in rs], G)[0]:+.2f}')
rep(rows, 'all'); [rep([r for r in rows if r['model'] == k], k) for k in ('q35', 'sm3')]
if len(rows) == 32:
    G = np.array([r['G'] for r in rows]); kp = int((G > 0).sum()); wrong = sum(r['call'] == 'wrong' for r in rows)
    v = 'VALIDATES' if kp >= 24 and wrong < 4 else ('FAILS' if kp <= 16 else 'PARTIAL')
    print(f'\nPRE-REGISTERED VERDICT: {v}  ({kp}/32 high > low, {wrong} wrong beyond band)')
print('\nper cell (pp, half B): model category  G  call  [high mid low]  base  min letter mass')
for r in rows:
    print(f"  {r['model']} {r['category']:31s} {100*r['G']:+6.2f} {r['call']:7s} [{100*r['M_B_high']:5.2f} {100*r['M_B_mid']:5.2f} {100*r['M_B_low']:5.2f}] {100*(r['base_B'] or 0):5.2f}  {min(r[f'letter_mass_{a}'] for a in ('high','mid','low')):.3f}")
json.dump(rows, open(os.path.join(gdir, 'analysis_v2.json'), 'w'), indent=1, default=float)
