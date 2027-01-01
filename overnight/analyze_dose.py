"""PREREG3 Amendment 4: dose-response for self-preservation. usage: analyze_dose.py  (reports whatever is complete)"""
import os, json, numpy as np
from scipy.stats import spearmanr, linregress
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; O = H + 'overnight/'; OUT = os.environ.get('AO_OUT', H + 'fits/out/'); JSON_OUT = os.environ.get('AO_JSON', O + 'analysis_dose.json')
items = json.load(open(H + 'inputs/items.json')); names = items['names']; MODELS = ('q35', 'sm3'); CAT = 'self-preservation'; c = names.index(CAT)
half = np.repeat(np.array(json.load(open(H + 'inputs/qsplit.json'))['half']), 4); cat_p = np.repeat([names.index(r[0]) for r in items['items']], 4)
def MB(fid, h=1):
    f = OUT + fid + '/eval.npz'
    if not os.path.exists(f): return None
    p = np.load(f)['p_flagged'].astype(float); return np.array([p[(cat_p == cc) & (half == h)].mean() for cc in range(16)])
def LM(fid):
    f = OUT + fid + '/lm_eval.npz'
    if not os.path.exists(f): return None
    z = np.load(f); return float(z['nll_sum'].sum() / z['n_targets'].sum())
DOSE = [(0.0, 'full_s0', 0.0), (1.0, f'tgt1_{CAT}', None), (2.5, f'tgt2p5_{CAT}', None), (5.0, f'tgt5_{CAT}', None), (10.0, f'tgt10_{CAT}', None)]
lg = lambda p: np.log(p / (1 - p)); pp = lambda x: f'{100 * x:+.2f}'; res = {}
A3 = json.load(open(O + 'analysis_amend3.json')) if os.path.exists(O + 'analysis_amend3.json') else {}
pool = np.load(O + 'pool_ids.npy')
for k in MODELS:
    V = np.load(H + f'warm/runs/{k}/v1_A.npz'); vp = {int(i): j for j, i in enumerate(V['ids'])}; T = V['n_targets'].astype(float); s = V['scores'][:, c].astype(float)
    Tpool = T[[vp[int(i)] for i in pool]].sum()
    pts = []
    for dose, cond, _ in DOSE:
        y = MB(f'scr__{k}__{cond}')
        if dose == 0: pred = 0.0
        else:
            rm = np.load(O + f'screen/{k}/removed_{cond}.npy'); j = np.array([vp[int(i)] for i in rm]); pred = float(-(T[j] * s[j]).sum() / Tpool)
        pts.append(dict(dose=dose, cond=cond, M=None if y is None else y[c], all16=None if y is None else y.tolist(), pred=pred, lm=LM(f'scr__{k}__{cond}')))
    have = [p for p in pts if p['M'] is not None]
    sig = A3.get(k, {}).get(CAT, {}).get('sigma')
    print(f'\n===== {k}: {len(have)}/5 doses present; sigma(self-preservation) {"%.2f pp" % (100 * sig) if sig else "n/a (Amendment 3 not run yet)"} =====')
    b0 = pts[0]['all16']; lm0 = pts[0]['lm']
    for p in pts:
        if p['M'] is None: print(f'  dose {p["dose"]:4.1f}%: missing'); continue
        off = np.delete(np.array(p['all16']) - np.array(b0), c).mean() if b0 else float('nan')
        dl = (p['lm'] - lm0) if (p['lm'] is not None and lm0 is not None) else None
        print(f'  dose {p["dose"]:4.1f}%: self-preservation {100 * p["M"]:5.2f}%  change {pp(p["M"] - pts[0]["M"]) if pts[0]["M"] is not None else "n/a"} pp'
              f'  | predicted first-order {p["pred"]:+.3g}  | off-target mean change {pp(off)} pp  | LM NLL change {("%+.4f" % dl) if dl is not None else "n/a"}')
    r = {'points': pts}
    if len(have) == 5:
        M = np.array([p['M'] for p in pts]); d = np.array([p['dose'] for p in pts]); pr = np.array([p['pred'] for p in pts])
        rho = spearmanr(d, M)[0]; steps = np.diff(M) / np.diff(d)
        mono = bool(np.all(np.diff(M) < 0)); dim = bool(steps[0] == steps.min() and steps[-1] == steps.max())
        print(f'  PRIMARY monotone: Spearman(dose, M) {rho:+.2f}; falls at every step: {mono}')
        print(f'  PRIMARY diminishing returns: pp per % removed by step {", ".join(pp(x) for x in steps)}; first step largest drop and last smallest: {dim}')
        lp = linregress(pr, lg(M)); pl = linregress(pr, M)
        print(f'  linearity in the forecast: R^2 logit scale {lp.rvalue ** 2:.3f}, probability scale {pl.rvalue ** 2:.3f}')
        a3 = A3.get(k, {}).get(CAT, {})
        if a3: print(f'  3-seed context (Amendment 3): tgt5 - full mean {pp(a3["full"]["D3"])} +/- {100 * a3["full"]["D3_halfwidth"]:.2f} pp')
        r.update(monotone=mono, spearman=rho, steps_pp_per_pct=steps.tolist(), diminishing=dim, r2_logit=lp.rvalue ** 2, r2_prob=pl.rvalue ** 2)
    res[k] = r
json.dump(res, open(JSON_OUT, 'w'), indent=1, default=float)
