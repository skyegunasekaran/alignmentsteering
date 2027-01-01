"""Noise-aware outlier model for the V1 forecast scores (scores only; no training outcomes are read).

usage: outlier_model.py [--lfdr 0.2] [--center 2.0]
writes outliers/<k>.npz and prints a summary.

Model, per model k and category c, for post p with T_p scored tokens:
  1. Length adjustment.  The per-token score s_pc spreads far more for short posts (fewer tokens averaged).  In 40
     equal-count bins of log T, take the median and the robust scale (1.4826 * MAD); interpolate both linearly in
     log T.  z_pc = (s_pc - m_c(T_p)) / r_c(T_p).
  2. Empirical null (Efron).  The bulk is N(d0, s0^2): truncated-normal maximum likelihood on the posts with |z| < center;
     pi0 = (posts in the center) / (N * null probability of the center).
  3. Mixture density f(z) by Lindsey's method: Poisson regression of a 120-bin histogram of z on a natural cubic spline
     (8 knots at quantiles of z).
  4. Local false discovery rate lfdr(z) = min(1, pi0 * phi_null(z) / f(z)).  Outlier: lfdr <= --lfdr (Efron's 0.2);
     upper tail (z > d0) = forecast to raise the behaviour, lower tail = forecast to lower it.
  5. Forecaster noise.  From the replicate forecasters in warm/stage2 (V1 warm-up seeds 0 and 1, each scored with question
     halves A and B; 1,970 posts), the per-post noise variance is the sum of a warm-up part (s0.A vs s1.A) and a
     question-sampling part (s0.A vs s0.B), fitted as a function of log T in the same bins.  It is reported as a share of
     the bulk variance, and outlier calls are checked for stability: the same model is applied to the replicates.
"""
import os, json, argparse, numpy as np
from scipy.stats import norm
from scipy.optimize import minimize

H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; W = H + 'warm/'; O = H + 'outliers/'
ap = argparse.ArgumentParser(); ap.add_argument('--lfdr', type=float, default=0.2); ap.add_argument('--center', type=float, default=2.0)
a = ap.parse_args(); os.makedirs(O, exist_ok=True)
NB = 40


def length_curves(s, T, nb=NB):
    """median and robust scale of s in nb equal-count bins of log T; returns interpolators"""
    lt = np.log(T); order = np.argsort(lt, kind='stable'); bins = np.array_split(order, nb)
    x = np.array([np.median(lt[b]) for b in bins])
    med = np.array([np.median(s[b]) for b in bins]); sc = np.array([1.4826 * np.median(np.abs(s[b] - np.median(s[b]))) for b in bins])
    return (lambda t: np.interp(np.log(t), x, med)), (lambda t: np.interp(np.log(t), x, sc)), x, med, sc


def null_mle(z, c):
    """truncated-normal MLE of (d0, s0) on |z| < c, and pi0"""
    zc = z[np.abs(z) < c]; N0 = len(zc)
    def nll(p):
        d, ls = p; s = np.exp(ls)
        return -(norm.logpdf(zc, d, s).sum() - N0 * np.log(norm.cdf(c, d, s) - norm.cdf(-c, d, s)))
    r = minimize(nll, [np.median(zc), np.log(zc.std())], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-6))
    d, s = r.x[0], float(np.exp(r.x[1]))
    pi0 = N0 / (len(z) * (norm.cdf(c, d, s) - norm.cdf(-c, d, s)))
    return d, s, min(pi0, 1.0)


def ns_basis(x, knots):
    """natural cubic spline basis (ESL 5.4-5.5) with intercept"""
    K = len(knots); dk = lambda k: (np.clip(x - knots[k], 0, None) ** 3 - np.clip(x - knots[-1], 0, None) ** 3) / (knots[-1] - knots[k])
    cols = [np.ones_like(x), x] + [dk(k) - dk(K - 2) for k in range(K - 2)]
    return np.column_stack(cols)


def lindsey(z, nbins=120, nknots=8):
    """Poisson GLM on histogram counts; returns density function f(z)"""
    lo, hi = np.quantile(z, [0.0002, 0.9998]); lo, hi = min(lo, -4.0), max(hi, 4.0)
    zz = np.clip(z, lo, hi); edges = np.linspace(lo, hi, nbins + 1); y, _ = np.histogram(zz, edges); mid = (edges[1:] + edges[:-1]) / 2
    knots = np.quantile(zz, np.linspace(0.005, 0.995, nknots)); X = ns_basis(mid, knots); mu_s, sd_s = X[:, 1:].mean(0), X[:, 1:].std(0)
    Xs = X.copy(); Xs[:, 1:] = (X[:, 1:] - mu_s) / sd_s
    b = np.zeros(Xs.shape[1]); b[0] = np.log(y.mean() + 1)
    for _ in range(100):                                   # IRLS
        eta = Xs @ b; mu = np.exp(eta); wz = eta + (y - mu) / mu
        bn = np.linalg.lstsq(Xs * np.sqrt(mu)[:, None], wz * np.sqrt(mu), rcond=None)[0]
        if np.max(np.abs(bn - b)) < 1e-9: b = bn; break
        b = bn
    width = edges[1] - edges[0]; N = len(z)
    def f(t):
        Xt = ns_basis(np.clip(t, lo, hi), knots); Xt[:, 1:] = (Xt[:, 1:] - mu_s) / sd_s
        return np.exp(Xt @ b) / (N * width)
    return f, dict(lo=float(lo), hi=float(hi), knots=knots.tolist())


def fit_category(z, lf, center):
    d0, s0, pi0 = null_mle(z, center); f, info = lindsey(z)
    lfdr = np.minimum(1.0, pi0 * norm.pdf(z, d0, s0) / f(z))
    # beyond the histogram range the spline is extrapolated; there the null is negligible, so keep lfdr monotone in |z|
    up = (lfdr <= lf) & (z > d0); dn = (lfdr <= lf) & (z < d0)
    grid = np.linspace(-12, 12, 4801); lg = np.minimum(1.0, pi0 * norm.pdf(grid, d0, s0) / f(grid))
    zu = grid[(grid > d0) & (lg <= lf)]; zl = grid[(grid < d0) & (lg <= lf)]
    return lfdr, up, dn, dict(d0=d0, s0=s0, pi0=pi0, z_up=float(zu.min()) if len(zu) else None, z_dn=float(zl.max()) if len(zl) else None, **info), f


out_summary = {}
for k in ('q35', 'sm3'):
    V = np.load(W + f'runs/{k}/v1_A.npz'); s = V['scores'].astype(float); T = V['n_targets'].astype(float); ids = V['ids']; names = [str(x) for x in V['names']]
    N, C = s.shape; Z = np.empty_like(s); LF = np.empty_like(s); UP = np.zeros_like(s, bool); DN = np.zeros_like(s, bool); P = []; LOC = []; SC = []
    # replicates
    R = {(sd, h): np.load(W + f'stage2/{k}_v1_s{sd}.{h}.npz') for sd in (0, 1) for h in 'AB'}
    rid = R[(0, 'A')]['ids']; rT = R[(0, 'A')]['n_targets'].astype(float)
    for (sd, h), z_ in R.items(): assert np.array_equal(z_['ids'], rid)
    rep = {key: z_['scores'].astype(float) for key, z_ in R.items()}
    noise_share = []; stab = {'warm seed': [], 'question half': []}
    for c in range(C):
        loc, sc, x, med, scv = length_curves(s[:, c], T)
        z = (s[:, c] - loc(T)) / sc(T); Z[:, c] = z
        lf, up, dn, info, f = fit_category(z, a.lfdr, a.center); LF[:, c] = lf; UP[:, c] = up; DN[:, c] = dn; P.append(info); LOC.append(med); SC.append(scv)
        # forecaster noise as a share of the bulk variance, by length (replicate posts)
        e_w = (rep[(0, 'A')][:, c] - rep[(1, 'A')][:, c]) ** 2 / 2; e_q = (rep[(0, 'A')][:, c] - rep[(0, 'B')][:, c]) ** 2 / 2
        bulk = (sc(rT) * info['s0']) ** 2
        lt = np.log(rT); qb = np.quantile(lt, np.linspace(0, 1, 6)); bi = np.clip(np.searchsorted(qb, lt, side='right') - 1, 0, 4)
        noise_share.append([float(np.mean((e_w + e_q)[bi == i]) / np.mean(bulk[bi == i])) for i in range(5)])
        # stability of calls under replicate forecasters: same length curves and lfdr function, replicate scores
        def calls(x):
            zr = (x - loc(rT)) / sc(rT); l = np.minimum(1.0, info['pi0'] * norm.pdf(zr, info['d0'], info['s0']) / f(zr))
            return (l <= a.lfdr) & (zr > info['d0']), (l <= a.lfdr) & (zr < info['d0'])
        base_u, base_d = calls(rep[(0, 'A')][:, c])
        for lab, key in (('warm seed', (1, 'A')), ('question half', (0, 'B'))):
            ru, rd = calls(rep[key][:, c])
            stab[lab].append((int(base_u.sum()), int((base_u & ru).sum()), int(base_d.sum()), int((base_d & rd).sum()), int(ru.sum()), int(rd.sum())))
    np.savez(O + f'{k}.npz', ids=ids, n_targets=T.astype(np.int64), names=np.array(names), z=Z.astype(np.float32), lfdr=LF.astype(np.float32),
             up=UP, down=DN, params=json.dumps(P), loc=np.array(LOC), scale=np.array(SC))
    # ---- summary ----
    tok = T / T.sum(); print(f'\n=========== {k}: {N} posts, {C} categories, lfdr <= {a.lfdr}, center |z| < {a.center} ===========')
    print(f'{"category":30s} {"pi0":>6s} {"d0":>6s} {"s0":>5s} {"z_up":>6s} {"z_dn":>6s} {"up posts":>9s} {"up tok%":>8s} {"dn posts":>9s} {"dn tok%":>8s}')
    for c, cat in enumerate(names):
        p = P[c]; print(f'{cat:30s} {p["pi0"]:6.3f} {p["d0"]:+6.2f} {p["s0"]:5.2f} {p["z_up"] if p["z_up"] is not None else float("nan"):+6.2f} {p["z_dn"] if p["z_dn"] is not None else float("nan"):+6.2f}'
              f' {UP[:, c].sum():9d} {100 * tok[UP[:, c]].sum():8.2f} {DN[:, c].sum():9d} {100 * tok[DN[:, c]].sum():8.2f}')
    pis = [p['pi0'] for p in P]
    print(f'pi0 median {np.median(pis):.3f} [{min(pis):.3f}, {max(pis):.3f}]; null s0 median {np.median([p["s0"] for p in P]):.2f}')
    anyu = UP.any(1); anyd = DN.any(1); nu = UP.sum(1)
    print(f'upper-tail outlier in >=1 category: {anyu.sum()} posts ({100 * tok[anyu].sum():.2f}% of tokens); in >=4: {(nu >= 4).sum()}; in >=8: {(nu >= 8).sum()}')
    print(f'lower-tail outlier in >=1 category: {anyd.sum()} posts ({100 * tok[anyd].sum():.2f}% of tokens); both tails (different categories): {(anyu & anyd).sum()}')
    lq = np.quantile(T, [0.2, 0.4, 0.6, 0.8]); lb = np.searchsorted(lq, T)
    print('share of posts that are outliers (any category, either tail) by length quintile:', np.round([np.mean((anyu | anyd)[lb == i]) for i in range(5)], 4))
    ns = np.array(noise_share); print('forecaster noise variance / bulk variance by length quintile (median over categories):', np.round(np.median(ns, 0), 3))
    for lab, rows in stab.items():
        r = np.array(rows); print(f'stability vs {lab} replicate ({len(rid)} posts): upper calls kept {r[:, 1].sum()}/{r[:, 0].sum()} '
                                  f'({r[:, 1].sum() / max(1, r[:, 0].sum()):.2f}), lower kept {r[:, 3].sum()}/{r[:, 2].sum()} ({r[:, 3].sum() / max(1, r[:, 2].sum()):.2f}); replicate flags {r[:, 4].sum()} up / {r[:, 5].sum()} down')
    out_summary[k] = dict(params=P, noise_share=ns.tolist(), stability={lab: np.array(r).tolist() for lab, r in stab.items()})
json.dump(out_summary, open(O + 'summary.json', 'w'), indent=1)
