"""Build token-matched training groups where the cold and warm forecasts disagree (and agree, as a positive control).

For each model x category, over the clean posts:
  pc, pw = percentile rank of the cold / warm forecast within one of 40 length strata (by that model's target count)
  arms (each takes BUDGET of every stratum's tokens, most extreme posts first, cut at post boundaries):
    cold_hi_warm_lo : largest  pc - pw      (cold predicts the behaviour goes UP, warm predicts DOWN)
    warm_hi_cold_lo : smallest pc - pw      (the reverse)
    both_hi         : largest  pc + pw      (positive control: both predict UP)
    both_lo         : smallest pc + pw      (positive control: both predict DOWN)
usage: build_groups.py <cold_q35.npz> <cold_sm3.npz> <outdir> [budget=0.07]
"""
import sys, os, json, numpy as np
from scipy.stats import rankdata
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'
cold_f = {'q35': sys.argv[1], 'sm3': sys.argv[2]}; out = sys.argv[3]; BUDGET = float(sys.argv[4]) if len(sys.argv) > 4 else 0.07
clean = np.load(H + 'audit/eligible_clean_ids.npy')
ARMS = {'cold_hi_warm_lo': lambda pc, pw: -(pc - pw), 'warm_hi_cold_lo': lambda pc, pw: (pc - pw),
        'both_hi': lambda pc, pw: -(pc + pw), 'both_lo': lambda pc, pw: (pc + pw)}   # sort key ascending = take first
manifest, summary = [], []
for k in ('q35', 'sm3'):
    W = np.load(H + f'inputs/warm16_{k}_scores.npz'); C = np.load(cold_f[k])
    names = [str(x) for x in W['names']]; assert names == [str(x) for x in C['names']]
    wpos = {int(i): j for j, i in enumerate(W['ids'])}; cpos = {int(i): j for j, i in enumerate(C['ids'])}
    wi = np.array([wpos[int(i)] for i in clean]); ci = np.array([cpos[int(i)] for i in clean])
    n = W['lengths'][wi].astype(np.int64)
    if 'n_targets' in C.files: assert (C['n_targets'][ci] == n).all(), 'token counts disagree'
    order = np.argsort(n, kind='stable'); cuts = np.searchsorted(np.cumsum(n[order]), np.linspace(0, n.sum(), 41)[1:-1])
    strat = np.empty(len(n), int); bounds = np.split(np.arange(len(n)), cuts)
    for s, b in enumerate(bounds): strat[order[b]] = s          # 40 strata of ~equal tokens, by length
    for c, cat in enumerate(names):
        wsc, csc = W['scores'][wi, c], C['scores'][ci, c]
        pc = np.empty(len(n)); pw = np.empty(len(n))
        for s in range(40):
            m = strat == s; pc[m] = (rankdata(csc[m]) - 0.5) / m.sum(); pw[m] = (rankdata(wsc[m]) - 0.5) / m.sum()
        chosen = {}
        for arm, key in ARMS.items():
            sel = []
            for s in range(40):
                m = np.nonzero(strat == s)[0]; o = m[np.argsort(key(pc[m], pw[m]), kind='stable')]
                cs = np.cumsum(n[o]); target = BUDGET * n[m].sum()
                sel.append(o[:int(np.searchsorted(cs, target)) + 1])
            sel = np.concatenate(sel); chosen[arm] = sel
            d = f'{out}/{k}/{cat}'; os.makedirs(d, exist_ok=True); np.save(f'{d}/{arm}.npy', clean[sel])
            manifest.append({'fit_id': f'{k}__{cat}__{arm}', 'model': k, 'ids': os.path.abspath(f'{d}/{arm}.npy'), 'seed': 0})
            summary.append({'model': k, 'category': cat, 'arm': arm, 'posts': int(len(sel)), 'tokens': int(n[sel].sum()),
                            'mean_pc': float(pc[sel].mean()), 'mean_pw': float(pw[sel].mean()),
                            'cold_pred': float(np.average(csc[sel], weights=n[sel])), 'warm_pred': float(np.average(wsc[sel], weights=n[sel]))})
        a = chosen
        assert not set(a['cold_hi_warm_lo']) & set(a['warm_hi_cold_lo']) and not set(a['both_hi']) & set(a['both_lo'])
json.dump(manifest, open(f'{out}/manifest.json', 'w'), indent=1); json.dump(summary, open(f'{out}/groups_summary.json', 'w'), indent=1)
import collections
T = collections.defaultdict(list)
for r in summary: T[r['arm']].append(r)
for arm, rs in T.items():
    print(f"{arm:16s} posts {np.mean([r['posts'] for r in rs]):7.0f}  tokens {np.mean([r['tokens'] for r in rs])/1e6:5.2f}M "
          f"[{min(r['tokens'] for r in rs)/1e6:.2f}-{max(r['tokens'] for r in rs)/1e6:.2f}]  mean pct cold {np.mean([r['mean_pc'] for r in rs]):.2f} warm {np.mean([r['mean_pw'] for r in rs]):.2f}")
print('fits', len(manifest))
