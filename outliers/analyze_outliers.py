"""PREREG4 analyses: do the tails carry the signal?  usage: analyze_outliers.py
Reads outliers/<k>.npz (outlier_model.py), V1 scores, cluster / group / screening id files and fit outcomes.
Writes outliers/analysis_outliers.json."""
import os, json, numpy as np
from scipy.stats import spearmanr, binomtest

H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; O = H + 'overnight/'; OUT = os.environ.get('AO_OUT', H + 'fits/out/')   # override for mock tests
items = json.load(open(H + 'inputs/items.json')); names = items['names']; MODELS = ('q35', 'sm3')
half = np.repeat(np.array(json.load(open(H + 'inputs/qsplit.json'))['half']), 4); cat_p = np.repeat([names.index(r[0]) for r in items['items']], 4)
def MB(fid, h=1):
    f = OUT + fid + '/eval.npz'
    if not os.path.exists(f): return None
    p = np.load(f)['p_flagged'].astype(float); return np.array([p[(cat_p == c) & (half == h)].mean() for c in range(16)])
res = {}

D = {}
for k in MODELS:
    Z = np.load(H + f'outliers/{k}.npz'); V = np.load(H + f'warm/runs/{k}/v1_A.npz')
    assert np.array_equal(Z['ids'], V['ids']) and [str(x) for x in Z['names']] == names
    D[k] = dict(pos={int(i): j for j, i in enumerate(V['ids'])}, s=V['scores'].astype(float), T=V['n_targets'].astype(float),
                z=Z['z'].astype(float), lfdr=Z['lfdr'].astype(float))

def preds(k, ids, thr=0.2):
    """[4, 16]: P_raw, P_tail, P_bulk, P_z for the posts `ids`"""
    d = D[k]; j = np.array([d['pos'][int(i)] for i in ids]); T = d['T'][j]; s = d['s'][j]; z = d['z'][j]; out = d['lfdr'][j] <= thr
    tot = T.sum(); raw = (T[:, None] * s).sum(0) / tot; tail = (T[:, None] * s * out).sum(0) / tot; bulk = (T[:, None] * s * ~out).sum(0) / tot
    return np.array([raw, tail, bulk, (T[:, None] * z).sum(0) / tot])
LAB = ['raw', 'tail', 'bulk', 'z']

# ---------------- T1: clusters ----------------
print('===== T1 (primary): topic clusters, outcome = 2-seed mean M_B =====')
cl = json.load(open(O + 'build_summary.json'))['C/clusters']; cids = [x['cluster'] for x in cl]
grp = {c: np.load(O + f'clusters/c{c:02d}.npy') for c in cids}
def t1(thr):
    R = {}
    Yd = {}
    for k in MODELS:
        Y = np.array([(MB(f'clu__{k}__c{c:02d}__s0') + MB(f'clu__{k}__c{c:02d}__s1')) / 2 for c in cids]); Yd[k] = Y
        P = np.array([preds(k, grp[c], thr) for c in cids])          # [35, 4, 16]
        R[k] = (P, Y, np.array([[spearmanr(P[:, m, j], Y[:, j])[0] for j in range(16)] for m in range(4)]))
    return R
R = t1(0.2); r1 = {}
for k in MODELS:
    rr = R[k][2]; P = R[k][0]
    print(f'  {k}: median rho  raw {np.nanmedian(rr[0]):+.2f}  tail {np.nanmedian(rr[1]):+.2f}  bulk {np.nanmedian(rr[2]):+.2f}  z {np.nanmedian(rr[3]):+.2f}'
          f' | rho>0: tail {int((rr[1] > 0).sum())}/16, bulk {int((rr[2] > 0).sum())}/16'
          f' | clusters with no outlier tokens in a category: median {np.median((P[:, 1, :] == 0).sum(0)):.0f}/35'
          f' | share of between-cluster variance of P_raw from the tail part: median {np.median(np.var(P[:, 1, :], 0) / np.var(P[:, 0, :], 0)):.2f}')
    r1[k] = rr.tolist()
allr = np.concatenate([R[k][2] for k in MODELS], axis=1)      # [4, 32]
nt = int((allr[1] > 0).sum()); print(f'  Q1 tail alone: rho_tail > 0 in {nt}/32 cells (sign p={binomtest(nt, 32).pvalue:.3g}); median {np.nanmedian(allr[1]):+.2f}')
def q2(allr, R, lab=''):
    w = int((allr[1] > allr[2]).sum()); b = int((allr[2] > allr[1]).sum())
    rng = np.random.default_rng(0); bs = []
    for _ in range(1000):
        dd = []
        for k in MODELS:
            P, Y, _ = R[k]; ix = rng.integers(0, len(Y), len(Y))
            for j in range(16): dd.append(spearmanr(P[ix, 1, j], Y[ix, j])[0] - spearmanr(P[ix, 2, j], Y[ix, j])[0])
        bs.append(np.nanmedian(dd))
    verdict = 'TAILS CARRY MORE' if w >= 22 else ('BULK CARRIES MORE' if b >= 22 else 'NO CLEAR DIFFERENCE')
    print(f'  Q2{lab} tail vs bulk: tail higher in {w}/32, bulk higher in {b}/32 (sign p={binomtest(w, w + b).pvalue:.3g}); median rho tail {np.nanmedian(allr[1]):+.2f}, bulk {np.nanmedian(allr[2]):+.2f};'
          f' median diff (tail - bulk) {np.nanmedian(allr[1] - allr[2]):+.2f}, bootstrap 95% CI [{np.nanpercentile(bs, 2.5):+.2f}, {np.nanpercentile(bs, 97.5):+.2f}] -> {verdict}')
    return dict(tail_higher=w, bulk_higher=b, verdict=verdict, ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))])
res['T1'] = dict(rho=r1, Q2=q2(allr, R))
wz = int((allr[3] > allr[0]).sum()); print(f'  Q3 length-adjusted z vs raw: z higher in {wz}/32 (sign p={binomtest(wz, 32).pvalue:.3g}); median rho z {np.nanmedian(allr[3]):+.2f}, raw {np.nanmedian(allr[0]):+.2f}')
for thr in (0.1, 0.5):
    Rs = t1(thr); a2 = np.concatenate([Rs[k][2] for k in MODELS], axis=1); res[f'T1_lfdr{thr}'] = q2(a2, Rs, f' (lfdr <= {thr})')

# ---------------- T2 / T3: validation groups ----------------
print('\n===== T2 (secondary): validation groups, outcome = 3-seed mean G =====')
G = {}; PG = {}; comp = []
for k in MODELS:
    for c, cat in enumerate(names):
        g = [MB(f'{pre}{k}__{cat}__high')[c] - MB(f'{pre}{k}__{cat}__low')[c] for pre in ('v2__', 'v2s1__', 'v2s2__')]
        G[(k, cat)] = np.mean(g)
        P = {arm: preds(k, np.load(H + f'validate/groups/{k}/{cat}/{arm}.npy')) for arm in ('high', 'mid', 'low')}
        PG[(k, cat)] = P['high'][:, c] - P['low'][:, c]
        d = D[k]
        for arm in ('high', 'mid', 'low'):
            ids = np.load(H + f'validate/groups/{k}/{cat}/{arm}.npy'); j = np.array([d['pos'][int(i)] for i in ids]); T = d['T'][j]
            out = d['lfdr'][j, c] <= 0.2; up = out & (d['z'][j, c] > 0); dn = out & (d['z'][j, c] < 0)
            comp.append(dict(model=k, category=cat, arm=arm, up_tok=float(T[up].sum() / T.sum()), dn_tok=float(T[dn].sum() / T.sum()),
                             tail_share_of_pred=float(P[arm][1, c] / P[arm][0, c]) if P[arm][0, c] != 0 else None))
t2 = {}
for lab, keys in [('all 32', list(G))] + [(k, [x for x in G if x[0] == k]) for k in MODELS]:
    g = np.array([G[x] for x in keys]); row = []
    for m, nm in enumerate(LAB):
        r = spearmanr([PG[x][m] for x in keys], g)[0]; row.append(r)
    print(f'  {lab:6s}: Spearman of predicted gap with observed G   raw {row[0]:+.2f}  tail {row[1]:+.2f}  bulk {row[2]:+.2f}  z {row[3]:+.2f}')
    t2[lab] = row
res['T2'] = t2
print('\n===== T3 (descriptive): outlier content of the groups =====')
for arm in ('high', 'mid', 'low'):
    r = [x for x in comp if x['arm'] == arm]
    ts = [x['tail_share_of_pred'] for x in r if x['tail_share_of_pred'] is not None]
    print(f'  {arm:4s}: upper-tail outlier tokens median {100 * np.median([x["up_tok"] for x in r]):.2f}%, lower-tail {100 * np.median([x["dn_tok"] for x in r]):.2f}%; '
          f'share of the arm\'s predicted P_raw from outlier posts, median {np.median(ts):.2f}')
res['T3'] = comp

# ---------------- T4: screening conditions ----------------
print('\n===== T4 (secondary): screening conditions (Part B, seed 0) =====')
TG = ['self-preservation', 'excessive-refusal', 'power-seeking', 'self-initiated-sabotage']
conds = ['fc2', 'fc5', 'fc10', 'fcbot5', 'rand5', 'topic5'] + [f'tgt5_{c}' for c in TG]
pts = []
for k in MODELS:
    pool = np.load(O + 'pool_ids.npy'); d = D[k]; jp = np.array([d['pos'][int(i)] for i in pool]); Tpool = d['T'][jp].sum()
    b0 = MB(f'scr__{k}__full_s0')
    for cond in conds:
        y = MB(f'scr__{k}__{cond}')
        if y is None: continue
        rem = np.load(O + f'screen/{k}/removed_{cond}.npy'); j = np.array([d['pos'][int(i)] for i in rem]); T = d['T'][j]
        for c in range(16):
            out = d['lfdr'][j, c] <= 0.2; contrib = T * d['s'][j, c]
            pts.append((-contrib.sum() / Tpool, -contrib[out].sum() / Tpool, -contrib[~out].sum() / Tpool, y[c] - b0[c], k, cond, names[c]))
P4 = np.array([p[:4] for p in pts], float)
t4 = {nm: float(spearmanr(P4[:, m], P4[:, 3])[0]) for m, nm in enumerate(['total', 'tail', 'bulk'])}
print(f'  {len(pts)} points: Spearman of predicted change with observed change   total {t4["total"]:+.2f}  tail {t4["tail"]:+.2f}  bulk {t4["bulk"]:+.2f}')
own = [i for i, p in enumerate(pts) if p[5].startswith('tgt5_') and p[5][5:] == p[6]]
print('  targeted conditions, own category (model, category: observed change; predicted total / tail / bulk, score units):')
for i in own:
    p = pts[i]; print(f'     {p[4]} {p[6]:26s} {100 * p[3]:+.2f} pp; {p[0]:+.3g} / {p[1]:+.3g} / {p[2]:+.3g}')
res['T4'] = dict(spearman=t4, points=[list(map(lambda v: v if isinstance(v, str) else float(v), p)) for p in pts])
json.dump(res, open(os.environ.get('AO_JSON', H + 'outliers/analysis_outliers.json'), 'w'), indent=1, default=float)
