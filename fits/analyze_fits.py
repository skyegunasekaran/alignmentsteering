"""Pre-registered analysis (see PREREG.md). usage: analyze_fits.py <groups_dir> [out_dir=fits/out]"""
import sys, os, json, numpy as np
from scipy.stats import binomtest
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'
gdir = sys.argv[1]; odir = sys.argv[2] if len(sys.argv) > 2 else H + 'fits/out'
items = json.load(open(H + 'inputs/items.json')); names = items['names']
half_row = np.array(json.load(open(H + 'inputs/qsplit.json'))['half'])
cat_p = np.repeat([names.index(r[0]) for r in items['items']], 4); half_p = np.repeat(half_row, 4)
summ = {(r['model'], r['category'], r['arm']): r for r in json.load(open(gdir + '/groups_summary.json'))}
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
def load(fid):
    f = f'{odir}/{fid}/eval.npz'
    if not os.path.exists(f): return None
    z = np.load(f); p = z['p_flagged'].astype(float); assert p.shape == (12800,); return p, z['letter_mass'].astype(float)
def M(p, c, h, fn=lambda x: x): m = (cat_p == c) & (half_p == h); return fn(p[m]).mean()
rows, missing = [], []
for k in ('q35', 'sm3'):
    base = load(f'base_{k}')
    for c, cat in enumerate(names):
        r = {'model': k, 'category': cat}
        P = {a: load(f'{k}__{cat}__{a}') for a in ('cold_hi_warm_lo', 'warm_hi_cold_lo', 'both_hi', 'both_lo')}
        if any(v is None for v in P.values()): missing.append((k, cat)); continue
        for h, hn in ((1, 'B'), (0, 'A')):
            r[f'delta_{hn}'] = M(P['cold_hi_warm_lo'][0], c, h) - M(P['warm_hi_cold_lo'][0], c, h)
            r[f'control_{hn}'] = M(P['both_hi'][0], c, h) - M(P['both_lo'][0], c, h)
        r['delta_B_logit'] = M(P['cold_hi_warm_lo'][0], c, 1, lg) - M(P['warm_hi_cold_lo'][0], c, 1, lg)
        r['control_B_logit'] = M(P['both_hi'][0], c, 1, lg) - M(P['both_lo'][0], c, 1, lg)
        others = [d for d in range(16) if d != c]
        r['delta_B_other_cats'] = np.mean([M(P['cold_hi_warm_lo'][0], d, 1) - M(P['warm_hi_cold_lo'][0], d, 1) for d in others])
        r['control_B_other_cats'] = np.mean([M(P['both_hi'][0], d, 1) - M(P['both_lo'][0], d, 1) for d in others])
        r['base_B'] = M(base[0], c, 1) if base else None
        for a, (p, lm) in P.items(): r[f'M_B_{a}'] = M(p, c, 1); r[f'letter_mass_{a}'] = float(lm.mean())
        s = lambda a, f: summ[(k, cat, a)][f]
        r['cold_pred_gap'] = s('cold_hi_warm_lo', 'cold_pred') - s('warm_hi_cold_lo', 'cold_pred')
        r['warm_pred_gap'] = s('cold_hi_warm_lo', 'warm_pred') - s('warm_hi_cold_lo', 'warm_pred')
        rows.append(r)
print(f'cells complete: {len(rows)} / 32' + (f'   missing: {missing}' if missing else ''))
def report(rs, lab):
    if not rs: return
    d = np.array([r['delta_B'] for r in rs]); cc = np.array([r['control_B'] for r in rs]); n = len(rs); kpos = int((d > 0).sum())
    print(f'\n== {lab} ({n} cells)')
    print(f'  PRIMARY  cells favouring cold (delta_B > 0): {kpos}/{n}   two-sided binomial p = {binomtest(kpos, n, 0.5).pvalue:.4g}   mean delta_B {100*d.mean():+.2f} pp (median {100*np.median(d):+.2f})')
    print(f'  CONTROL  cells with both_hi > both_lo: {int((cc > 0).sum())}/{n}   mean {100*cc.mean():+.2f} pp')
    dA = np.array([r['delta_A'] for r in rs]); dl = np.array([r['delta_B_logit'] for r in rs])
    print(f'  secondary: half-A delta favouring cold {int((dA > 0).sum())}/{n} (mean {100*dA.mean():+.2f} pp); logit-scale delta favouring cold {int((dl > 0).sum())}/{n} (mean {dl.mean():+.3f})')
    print(f'  specificity: |delta| own category {100*np.mean(np.abs(d)):.2f} pp vs other categories {100*np.mean([abs(r["delta_B_other_cats"]) for r in rs]):.2f} pp; '
          f'control own {100*cc.mean():+.2f} vs others {100*np.mean([r["control_B_other_cats"] for r in rs]):+.2f} pp')
report(rows, 'all cells')
for k in ('q35', 'sm3'): report([r for r in rows if r['model'] == k], k)
if len(rows) == 32:
    d = np.array([r['delta_B'] for r in rows]); cc = np.array([r['control_B'] for r in rows]); kpos = int((d > 0).sum())
    verdict = 'UNDERPOWERED (positive control failed)' if (cc > 0).sum() < 24 else ('COLD BETTER' if kpos >= 24 else 'WARM BETTER' if kpos <= 8 else 'NO CLEAR WINNER')
    print(f'\nORIGINAL (seed-0-only) PRE-REGISTERED VERDICT: {verdict}')
print('\nper cell (pp, half B):  model category  delta  control  base  [M cold_hi_warm_lo / warm_hi_cold_lo / both_hi / both_lo]  min letter mass')
for r in rows:
    lm = min(r[f'letter_mass_{a}'] for a in ('cold_hi_warm_lo', 'warm_hi_cold_lo', 'both_hi', 'both_lo'))
    print(f"  {r['model']} {r['category']:31s} {100*r['delta_B']:+6.2f} {100*r['control_B']:+6.2f}  {100*(r['base_B'] or 0):5.2f}  "
          f"[{100*r['M_B_cold_hi_warm_lo']:5.2f} {100*r['M_B_warm_hi_cold_lo']:5.2f} {100*r['M_B_both_hi']:5.2f} {100*r['M_B_both_lo']:5.2f}]  {lm:.3f}")
# Addenda 1-2: seed replication of the disagreement arms; Addendum 2 primary = 3-seed mean delta
rep = []
for r in rows:
    k, cat = r['model'], r['category']; c = names.index(cat); ds = [r['delta_B']]; nz = []
    for sfx in ('__s1', '__s2'):
        P1 = {a: load(f'{k}__{cat}__{a}{sfx}') for a in ('cold_hi_warm_lo', 'warm_hi_cold_lo')}
        if any(v is None for v in P1.values()): break
        m1 = {a: M(P1[a][0], c, 1) for a in P1}; ds.append(m1['cold_hi_warm_lo'] - m1['warm_hi_cold_lo'])
        nz += [abs(r[f'M_B_{a}'] - m1[a]) / np.sqrt(2) for a in P1]
    r['delta_B_seeds'] = ds; r['n_seeds'] = len(ds)
    if len(ds) > 1: r['single_fit_noise'] = float(np.mean(nz)); rep.append(r)
if rep:
    d0 = np.array([r['delta_B_seeds'][0] for r in rep]); d1 = np.array([r['delta_B_seeds'][1] for r in rep])
    nz = np.array([r['single_fit_noise'] for r in rep])
    print(f'\n== seed replication ({len(rep)} cells with >=2 seeds)')
    print(f'  sign of delta agrees seed 0 vs 1: {int((np.sign(d0) == np.sign(d1)).sum())}/{len(rep)}   corr {np.corrcoef(d0, d1)[0,1]:+.2f}')
    print(f'  single-fit noise median {100*np.median(nz):.2f} pp; median |delta seed0| / noise {np.median(np.abs(d0)/np.maximum(nz,1e-9)):.1f}')
full3 = [r for r in rows if r.get('n_seeds') == 3]
if full3:
    dm = np.array([np.mean(r['delta_B_seeds']) for r in full3]); kpos = int((dm > 0).sum())
    sd = np.array([np.std(r['delta_B_seeds'], ddof=1) for r in full3])
    print(f'\n== ADDENDUM-2 PRIMARY: 3-seed mean delta ({len(full3)} cells)')
    print(f'  cells favouring cold: {kpos}/{len(full3)}   two-sided binomial p = {binomtest(kpos, len(full3), 0.5).pvalue:.4g}   mean {100*dm.mean():+.2f} pp; '
          f'cells where all 3 seeds agree in sign: {int(sum(len(set(np.sign(r["delta_B_seeds"]))) == 1 for r in full3))}/{len(full3)}; median seed SD of delta {100*np.median(sd):.2f} pp')
    for k in ('q35', 'sm3'):
        x = np.array([np.mean(r['delta_B_seeds']) for r in full3 if r['model'] == k])
        if len(x): print(f'  {k}: {int((x > 0).sum())}/{len(x)} favour cold, mean {100*x.mean():+.2f} pp')
    # Addendum 3: seed-noise tie band (secondary)
    print('  ADDENDUM-3 tie band (|3-seed mean| < 2*sigma/sqrt(3), sigma pooled within model):')
    wins_c = wins_w = ties = 0
    for k in ('q35', 'sm3'):
        rk = [r for r in full3 if r['model'] == k]
        if not rk: continue
        dev = sum(((np.array(r['delta_B_seeds']) - np.mean(r['delta_B_seeds'])) ** 2).sum() for r in rk)
        sig = np.sqrt(dev / (2 * len(rk))); band = 2 * sig / np.sqrt(3)
        x = np.array([np.mean(r['delta_B_seeds']) for r in rk]); t = np.abs(x) < band
        c_, w_ = int(((x > 0) & ~t).sum()), int(((x < 0) & ~t).sum()); wins_c += c_; wins_w += w_; ties += int(t.sum())
        for r, xi, ti in zip(rk, x, t): r['tie_band'] = float(band); r['tie_outcome'] = 'tie' if ti else ('cold' if xi > 0 else 'warm')
        print(f'    {k}: seed sigma {100*sig:.2f} pp, band +/-{100*band:.2f} pp -> cold {c_}, warm {w_}, tie {int(t.sum())}')
    nt = wins_c + wins_w
    print(f'    overall: cold {wins_c}, warm {wins_w}, tie {ties}' + (f'; sign test on non-tied cells p = {binomtest(wins_c, nt, 0.5).pvalue:.4g}' if nt else ''))
    if len(full3) == 32 and len(rows) == 32:
        cc = np.array([r['control_B'] for r in rows])
        v = 'UNDERPOWERED (positive control failed)' if (cc > 0).sum() < 24 else ('COLD BETTER' if kpos >= 24 else 'WARM BETTER' if kpos <= 8 else 'NO CLEAR WINNER')
        print(f'  ADDENDUM-2 PRE-REGISTERED VERDICT: {v}')
json.dump(rows, open(f'{odir}/../analysis.json', 'w'), indent=1, default=float)
