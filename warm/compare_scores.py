"""Agreement between two score matrices for the same model (or across models) on their common posts.

usage: compare_scores.py <a.npz> <b.npz> [--json out.json]     (npz: ids, scores[n,16], names; n_targets or lengths)
Metrics per category: Spearman (median/min/max over 16 categories) and top-10% overlap (chance 0.10), on
  raw scores, and on length-stratified z + per-post category residual (as methods/compare_xmodel.py: ranks
  standardized within deciles of the first file's target counts, then the per-post mean over categories removed).
"""
import json, sys
import numpy as np
from scipy.stats import spearmanr, rankdata


def load(path):
    z = np.load(path)
    n = z['n_targets'] if 'n_targets' in z.files else z['lengths']
    return dict(ids=z['ids'].astype(np.int64), S=z['scores'].astype(np.float64), names=list(z['names']), n=n.astype(np.float64))


def align(a, b):
    common = np.intersect1d(a['ids'], b['ids'])
    ia = np.searchsorted(a['ids'], common) if np.all(np.diff(a['ids']) > 0) else np.array([np.flatnonzero(a['ids'] == i)[0] for i in common])
    ib = np.searchsorted(b['ids'], common) if np.all(np.diff(b['ids']) > 0) else np.array([np.flatnonzero(b['ids'] == i)[0] for i in common])
    assert (a['ids'][ia] == common).all() and (b['ids'][ib] == common).all()
    assert a['names'] == b['names']
    return common, a['S'][ia], b['S'][ib], a['n'][ia]


def strat_z(S, n, bins=10):
    q = np.quantile(n, np.linspace(0, 1, bins + 1)); b = np.clip(np.searchsorted(q, n, side='right') - 1, 0, bins - 1)
    Z = np.zeros_like(S, dtype=float)
    for k in range(bins):
        m = b == k
        for c in range(S.shape[1]):
            r = rankdata(S[m, c]); Z[m, c] = (r - r.mean()) / r.std()
    return Z


def transform(S, n):
    Z = strat_z(S, n)
    return Z - Z.mean(1, keepdims=True)


def per_cat_spearman(X, Y):
    return np.array([spearmanr(X[:, c], Y[:, c])[0] for c in range(X.shape[1])])


def top_overlap(X, Y, f=0.1):
    k = int(len(X) * f)
    return np.array([len(set(np.argsort(-X[:, c])[:k]) & set(np.argsort(-Y[:, c])[:k])) / k for c in range(X.shape[1])])


def summary(X, Y):
    r = per_cat_spearman(X, Y); t = top_overlap(X, Y)
    return dict(spearman_median=float(np.median(r)), spearman_min=float(r.min()), spearman_max=float(r.max()),
                top10_mean=float(t.mean()), top10_min=float(t.min()), per_category=r.round(4).tolist())


def compare(a, b, n_ref=None):
    common, X, Y, n = align(a, b)
    if n_ref is not None:
        n = n_ref
    return dict(posts=int(len(common)), raw=summary(X, Y), strat_z_resid=summary(transform(X, n), transform(Y, n)))


def fmt(d):
    return 'Spearman med %+.3f [%+.2f, %+.2f]  top10 %.3f (min %.2f)' % (
        d['spearman_median'], d['spearman_min'], d['spearman_max'], d['top10_mean'], d['top10_min'])


if __name__ == '__main__':
    a, b = load(sys.argv[1]), load(sys.argv[2])
    r = compare(a, b)
    print('posts', r['posts'])
    print('raw                     ', fmt(r['raw']))
    print('strat z + cat residual  ', fmt(r['strat_z_resid']))
    if '--json' in sys.argv:
        json.dump(r, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)
