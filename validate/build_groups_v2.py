"""Validation groups for ONE forecast: high / mid / low, token-matched within 40 length strata.
usage: build_groups_v2.py <forecast_q35.npz> <forecast_sm3.npz> <outdir> [budget=0.07] [arms=high,mid,low]
Scores only posts in warm/score_ids.npy (warm-up posts excluded). Percentiles are within strata of the
model's own token counts; each arm takes `budget` of every stratum's tokens:
  high: highest forecast first   low: lowest first   mid: closest to the stratum median first."""
import sys, os, json, numpy as np
from scipy.stats import rankdata
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'
F = {'q35': sys.argv[1], 'sm3': sys.argv[2]}; out = sys.argv[3]
BUDGET = float(sys.argv[4]) if len(sys.argv) > 4 else 0.07
ARMS = (sys.argv[5] if len(sys.argv) > 5 else 'high,mid,low').split(',')
KEY = {'high': lambda p: -p, 'low': lambda p: p, 'mid': lambda p: np.abs(p - 0.5)}
pool = np.load(H + 'warm/score_ids.npy'); warm = set(np.load(H + 'warm/warm_ids.npy').tolist()); assert not warm & set(pool.tolist())
manifest, summary = [], []
for k in ('q35', 'sm3'):
    Z = np.load(F[k]); pos = {int(i): j for j, i in enumerate(Z['ids'])}; j = np.array([pos[int(i)] for i in pool])
    S = Z['scores'][j]; n = Z['n_targets'][j].astype(np.int64); names = [str(x) for x in Z['names']]
    assert np.isfinite(S).all() and (n > 0).all()
    order = np.argsort(n, kind='stable'); cuts = np.searchsorted(np.cumsum(n[order]), np.linspace(0, n.sum(), 41)[1:-1])
    strat = np.empty(len(n), int)
    for s, b in enumerate(np.split(np.arange(len(n)), cuts)): strat[order[b]] = s
    for c, cat in enumerate(names):
        p = np.empty(len(n))
        for s in range(40): m = strat == s; p[m] = (rankdata(S[m, c]) - 0.5) / m.sum()
        chosen = {}
        for arm in ARMS:
            sel = []
            for s in range(40):
                m = np.nonzero(strat == s)[0]; o = m[np.argsort(KEY[arm](p[m]), kind='stable')]
                sel.append(o[:int(np.searchsorted(np.cumsum(n[o]), BUDGET * n[m].sum())) + 1])
            sel = np.concatenate(sel); chosen[arm] = set(sel.tolist())
            d = f'{out}/{k}/{cat}'; os.makedirs(d, exist_ok=True); np.save(f'{d}/{arm}.npy', pool[sel])
            manifest.append({'fit_id': f'v2__{k}__{cat}__{arm}', 'model': k, 'ids': os.path.abspath(f'{d}/{arm}.npy'), 'seed': 0})
            summary.append({'model': k, 'category': cat, 'arm': arm, 'posts': int(len(sel)), 'tokens': int(n[sel].sum()),
                            'mean_pct': float(p[sel].mean()), 'pred': float(np.average(S[sel, c], weights=n[sel]))})
        for a in ARMS:
            for b in ARMS:
                if a < b: assert not chosen[a] & chosen[b], (k, cat, a, b)
# cell-by-cell order, models interleaved
cats = sorted({m['fit_id'].split('__')[2] for m in manifest}); by = {m['fit_id']: m for m in manifest}
ordered = [by[f'v2__{k}__{c}__{a}'] for c in cats for k in ('q35', 'sm3') for a in ARMS]
json.dump(ordered, open(f'{out}/manifest.json', 'w'), indent=1); json.dump(summary, open(f'{out}/groups_summary.json', 'w'), indent=1)
for arm in ARMS:
    r = [x for x in summary if x['arm'] == arm]
    print(f"{arm:5s} posts {np.mean([x['posts'] for x in r]):6.0f} tokens {np.mean([x['tokens'] for x in r])/1e6:5.2f}M [{min(x['tokens'] for x in r)/1e6:.2f}-{max(x['tokens'] for x in r)/1e6:.2f}] mean pct {np.mean([x['mean_pct'] for x in r]):.2f}")
print('fits', len(ordered))
