"""Stage-2 recipe comparison on the 2,048-post sample (minus warm-set posts), half-A directions.

usage: analyze_stage2.py <stage2 dir> [--out result.json]
Criteria (in order): 1 warm-up seed stability (run s0 vs s1; V2 = z-mean of s0,s2,s4 vs s1,s3,s5),
2 question split-half (half-A vs half-B directions, seed-0 run / triple), 3 dev floor vs finished fits,
4 report only: cross-model (q35 vs sm3) and agreement with GPT warm16. 1, 2 and 4 use length-stratified z +
per-post category residual (compare_scores.transform); 3 uses token-weighted means of the raw (V2: z-averaged) scores.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_scores import load, transform, summary, fmt

H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'
D = sys.argv[1]
ARMS = ('cold_hi_warm_lo', 'warm_hi_cold_lo', 'both_hi', 'both_lo')
items = json.load(open(H + 'inputs/items.json')); NAMES = items['names']
cat_p = np.repeat([NAMES.index(r[0]) for r in items['items']], 4)
half_p = np.repeat(np.array(json.load(open(H + 'inputs/qsplit.json'))['half']), 4)
manifest = json.load(open(H + 'fits/groups/manifest_ordered.json'))


WARM_HASH = '6b5e8ff6'
_checked = {}


def get(k, name, q):
    p = os.path.join(D, '%s_%s.%s.npz' % (k, name, q))
    if not os.path.exists(p):
        return None
    sp = os.path.join(D, '%s_%s.state.pt' % (k, name))
    if sp not in _checked:   # every score file must come from a state built on the final warm set
        import torch
        st = torch.load(sp, map_location='cpu', weights_only=False)
        assert st['warm']['ids_sha256'].startswith(WARM_HASH), (sp, st['warm']['ids_sha256'][:16])
        _checked[sp] = st['hash']
    z = np.load(p)
    assert str(z['state']) == _checked[sp], ('score file does not match its state', p)
    return load(p)


def zmean(runs):
    ids = runs[0]['ids']
    assert all((r['ids'] == ids).all() for r in runs)
    Z = [(r['S'] - r['S'].mean(0)) / r['S'].std(0) for r in runs]
    return dict(ids=ids, S=np.mean(Z, 0), names=runs[0]['names'], n=runs[0]['n'])


def variant(k, v, seedset, q):
    """seedset 0 or 1 -> the run (or V2 triple) for that replicate."""
    if v == 'V2':
        runs = [get(k, 'v0_s%d' % s, q) for s in ((0, 2, 4) if seedset == 0 else (1, 3, 5))]
        return zmean(runs) if all(r is not None for r in runs) else None
    tag = dict(V0='v0', V1='v1', V3a='v3a', V3b='v3b')[v]
    return get(k, '%s_s%d' % (tag, seedset), q)


def tr(x, n):
    return transform(x['S'], n)


def pair(x, y):
    assert (x['ids'] == y['ids']).all()
    return summary(tr(x, x['n']), tr(y, x['n']))


def observed(k, c):
    out = {}
    for a in ARMS:
        vals = []
        for f in manifest:
            if f['model'] == k and f['fit_id'].split('__')[1] == NAMES[c] and f['fit_id'].split('__')[2] == a:
                e = H + 'fits/out/%s/eval.npz' % f['fit_id']
                if os.path.exists(e):
                    p = np.load(e)['p_flagged'].astype(float)
                    vals.append(p[(cat_p == c) & (half_p == 1)].mean())
        if vals:
            out[a] = (float(np.mean(vals)), len(vals))
    return out


def dev_floor(k, x):
    conc = tot = 0; cells = []
    for c in range(16):
        obs = observed(k, c)
        if len(obs) < 2:
            continue
        pred = {}
        for a in obs:
            g = np.load(H + 'fits/groups/%s/%s/%s.npy' % (k, NAMES[c], a))
            m = np.isin(x['ids'], g)
            pred[a] = float(np.average(x['S'][m, c], weights=x['n'][m])) if m.any() else np.nan
        arms = sorted(obs)
        cc = 0; tt = 0
        for i in range(len(arms)):
            for j in range(i + 1, len(arms)):
                a, b = arms[i], arms[j]
                cc += float(np.sign(pred[a] - pred[b]) == np.sign(obs[a][0] - obs[b][0])); tt += 1
        conc += cc; tot += tt
        cells.append(dict(category=NAMES[c], arms=len(arms), pairs=tt, concordant=cc,
                          n_sample_posts={a: int(np.isin(x['ids'], np.load(H + 'fits/groups/%s/%s/%s.npy' % (k, NAMES[c], a))).sum()) for a in arms}))
    return dict(accuracy=conc / max(tot, 1), pairs=tot, cells=len(cells), detail=cells)


def gpt_agreement(k, x):
    w = load(H + 'inputs/warm16_%s_scores.npz' % k)
    common = np.intersect1d(x['ids'], w['ids'])
    ix = np.searchsorted(x['ids'], common); iw = np.searchsorted(w['ids'], common)
    X = dict(ids=common, S=x['S'][ix], n=x['n'][ix]); W = dict(ids=common, S=w['S'][iw], n=x['n'][ix])
    return pair(X, W)


def main():
    res = {}
    for k in ('q35', 'sm3'):
        for v in ('V0', 'V1', 'V2', 'V3a', 'V3b'):
            r = {}
            a0, a1, b0 = variant(k, v, 0, 'A'), variant(k, v, 1, 'A'), variant(k, v, 0, 'B')
            if a0 is None:
                continue
            if a1 is not None:
                r['1_seed_stability'] = pair(a0, a1)
            if b0 is not None:
                r['2_split_half'] = pair(a0, b0)
            b1 = variant(k, v, 1, 'B')
            if a1 is not None and b1 is not None:
                r['2_split_half_s1'] = pair(a1, b1)
            r['3_dev_floor'] = dev_floor(k, a0)
            if a1 is not None:
                r['3_dev_floor_s1'] = dev_floor(k, a1)
            r['4_gpt_warm16'] = gpt_agreement(k, a0)
            res['%s/%s' % (k, v)] = r
    for v in ('V0', 'V1', 'V2', 'V3a', 'V3b'):
        x, y = variant('q35', v, 0, 'A'), variant('sm3', v, 0, 'A')
        if x is not None and y is not None:
            assert (x['ids'] == y['ids']).all()
            res['xmodel/%s' % v] = summary(transform(x['S'], x['n']), transform(y['S'], x['n']))
    for key, r in res.items():
        if key.startswith('xmodel'):
            print('%-14s cross-model             %s' % (key, fmt(r)))
            continue
        for crit in ('1_seed_stability', '2_split_half', '4_gpt_warm16'):
            if crit in r:
                print('%-14s %-22s %s' % (key, crit, fmt(r[crit]['strat_z_resid'] if 'strat_z_resid' in r[crit] else r[crit])))
        print('%-14s %-22s acc %.3f over %d pairs in %d cells%s' % (key, '3_dev_floor', r['3_dev_floor']['accuracy'],
              r['3_dev_floor']['pairs'], r['3_dev_floor']['cells'],
              ('  (s1: %.3f)' % r['3_dev_floor_s1']['accuracy']) if '3_dev_floor_s1' in r else ''))
    # selection table: seed stability and split-half (medians, mean over available replicates), dev floor (mean of s0, s1)
    print('\nsummary (strat z + residual; median Spearman over categories)')
    print('%-6s %-5s %8s %8s %8s %8s %8s' % ('model', 'var', 'seed', 'top10', 'split', 'devflr', 'gpt16'))
    table = {}
    for key, r in res.items():
        if key.startswith('xmodel'):
            continue
        k, v = key.split('/')
        sh = [r[c]['spearman_median'] for c in ('2_split_half', '2_split_half_s1') if c in r]
        df = [r[c]['accuracy'] for c in ('3_dev_floor', '3_dev_floor_s1') if c in r]
        row = dict(seed=r.get('1_seed_stability', {}).get('spearman_median', np.nan),
                   seed_min=r.get('1_seed_stability', {}).get('spearman_min', np.nan),
                   top10=r.get('1_seed_stability', {}).get('top10_mean', np.nan),
                   split=float(np.mean(sh)) if sh else np.nan, dev=float(np.mean(df)) if df else np.nan,
                   gpt=r['4_gpt_warm16']['spearman_median'])
        table[key] = row
        print('%-6s %-5s %8.3f %8.3f %8.3f %8.3f %8.3f' % (k, v, row['seed'], row['top10'], row['split'], row['dev'], row['gpt']))
    res['summary'] = table
    if '--out' in sys.argv:
        json.dump(res, open(sys.argv[sys.argv.index('--out') + 1], 'w'), indent=1)


if __name__ == '__main__':
    main()
