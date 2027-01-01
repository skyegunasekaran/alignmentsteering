"""Analyses pre-registered in PREREG3.md (Parts A-D, with Amendment 2 and the Part C seed-1 secondary). usage: analyze_overnight.py [A|B|C|D ...]  (default all)
Reads fits/out/<fit_id>/eval.npz (and lm_eval.npz for Part B); reports whatever is complete."""
import os, sys, json, numpy as np
from scipy.stats import binomtest, spearmanr
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; O = H + 'overnight/'
OUT = os.environ.get('AO_OUT', H + 'fits/out/'); JSON_OUT = os.environ.get('AO_JSON', O + 'analysis_overnight.json')   # overrides for mock tests
items = json.load(open(H + 'inputs/items.json')); names = items['names']; MODELS = ('q35', 'sm3')
half = np.repeat(np.array(json.load(open(H + 'inputs/qsplit.json'))['half']), 4); cat_p = np.repeat([names.index(r[0]) for r in items['items']], 4)
SIG = {'q35': 0.0170, 'sm3': 0.0073}
parts = sys.argv[1:] or ['A', 'B', 'C', 'D']; res = {}
_cache = {}
def MB(fid, h=1):
    """vector of 16 per-category mean flagged probabilities on half h, or None if the fit isn't complete"""
    if (fid, h) not in _cache:
        f = OUT + fid + '/eval.npz'
        if not os.path.exists(f): return None
        p = np.load(f)['p_flagged'].astype(float); _cache[(fid, h)] = np.array([p[(cat_p == c) & (half == h)].mean() for c in range(16)])
    return _cache[(fid, h)]
def pp(x): return f'{100 * x:+.2f}'

if 'A' in parts:
    print('\n===== Part A: PREREG2 seeds (robustness; the pre-registered verdict is seed 0) =====')
    rows = []
    for k in MODELS:
        for c, cat in enumerate(names):
            G = []
            for s in (0, 1, 2):
                pre = 'v2__' if s == 0 else f'v2s{s}__'
                hi, lo = MB(f'{pre}{k}__{cat}__high'), MB(f'{pre}{k}__{cat}__low')
                if hi is not None and lo is not None: G.append(hi[c] - lo[c])
            if len(G) == 3: rows.append(dict(model=k, category=cat, G=G))
    for lab, rs in [('all', rows)] + [(k, [r for r in rows if r['model'] == k]) for k in MODELS]:
        if not rs: continue
        mG = np.array([np.mean(r['G']) for r in rs]); kp = int((mG > 0).sum()); agree = sum(len(set(np.sign(r['G']))) == 1 for r in rs)
        print(f'{lab}: {len(rs)} cells with 3 seeds; mean-G > 0 in {kp} (p={binomtest(kp, len(rs)).pvalue:.3g}); mean {pp(mG.mean())} pp; all seeds same sign {agree}')
        for k in MODELS:
            rk = [r for r in rs if r['model'] == k]
            if rk and lab == 'all':
                sd = np.sqrt(np.mean([np.var(r['G'], ddof=1) for r in rk])); b = 2 * SIG[k] / np.sqrt(3)
                calls = ['tie' if abs(np.mean(r['G'])) < b else ('correct' if np.mean(r['G']) > 0 else 'wrong') for r in rk]
                print(f'   {k}: measured seed SD of G {pp(sd)} pp (PREREG2 sigma {100 * SIG[k]:.2f}); band +/-{100 * b:.2f}: correct {calls.count("correct")}, wrong {calls.count("wrong")}, tie {calls.count("tie")}')
    res['A'] = rows

if 'B' in parts:
    print('\n===== Part B: screening the corpus =====')
    conds = ['full_s0', 'full_s1', 'fc2', 'fc5', 'fc10', 'fcbot5', 'rand5', 'topic5']
    BS = json.load(open(O + 'build_summary.json')); tgt = BS.get('B/targeted', []); rule = BS.get('B/targeted_rule', {})
    tconds = [f'tgt5_{c}' for c in tgt]          # Amendment 2: targeted single-category removal
    M = {k: {c: MB(f'scr__{k}__{c}') for c in conds + tconds} for k in MODELS}
    have = {k: [c for c in conds + tconds if M[k][c] is not None] for k in MODELS}
    print('complete:', have)
    d = [M[k]['full_s1'] - M[k]['full_s0'] for k in MODELS if M[k]['full_s0'] is not None and M[k]['full_s1'] is not None]
    sig = float(np.std(np.concatenate(d), ddof=1) / np.sqrt(2)) if d else None
    if sig: print(f'sigma_cat (single-fit, from full_s1 - full_s0) = {pp(sig)} pp; MI noise |full_s1-full_s0|: ' + ', '.join(f'{k} {pp(abs(x.mean()))}' for k, x in zip(MODELS, d)))
    for k in MODELS:
        if M[k]['full_s0'] is None: continue
        base = M[k]['full_s0']; print(f'  {k}: MI(full_s0) {100 * base.mean():.2f}%')
        for c in conds[1:] + tconds:
            if M[k][c] is not None: print(f'     {c:8s} delta MI {pp(M[k][c].mean() - base.mean())} pp   per-category reductions (<0): {int(((M[k][c] - base) < 0).sum())}/16')
    for other in ('rand5', 'topic5'):
        if all(M[k]['fc5'] is not None and M[k][other] is not None and M[k]['full_s0'] is not None for k in MODELS):
            diffs = np.concatenate([M[k]['fc5'] - M[k][other] for k in MODELS]); cells = int((diffs < 0).sum())
            both = all(M[k]['fc5'].mean() < M[k][other].mean() for k in MODELS)
            big = sig is not None and abs(diffs.mean()) > 2 * sig / 4
            worse = all(M[k]['fc5'].mean() > M[k][other].mean() for k in MODELS)
            if both and cells >= 24 and big and diffs.mean() < 0: v = 'FORECASTER BETTER'
            elif worse and big and diffs.mean() > 0: v = other + ' BETTER'
            else: v = 'no clear advantage'
            print(f'  PRIMARY fc5 vs {other}: fc5 lower in {cells}/32 cells (p={binomtest(cells, 32).pvalue:.3g}); mean diff {pp(diffs.mean())} pp; lower MI in both models: {both}; |mean| > 2sigma/4: {big} -> {v}')
    # Amendment 2: targeted removal (one seed, descriptive)
    gain = {}
    if tgt: print('  Amendment 2, targeted removal (one seed, descriptive). Change vs full_s0 on the targeted category (pp):')
    for cat in tgt:
        c = names.index(cat)
        for k in MODELS:
            t, b0 = M[k][f'tgt5_{cat}'], M[k]['full_s0']
            if t is None or b0 is None: continue
            dX = {x: (M[k][x][c] - b0[c] if M[k][x] is not None else np.nan) for x in ('fc5', 'rand5', 'topic5')}
            g = M[k]['fc5'][c] - t[c] if M[k]['fc5'] is not None else np.nan; gain[(k, cat)] = g
            print(f'     {k} {cat:26s} overlap {rule.get(cat, np.nan):.3f}: tgt5 {pp(t[c] - b0[c])}  fc5 {pp(dX["fc5"])}  rand5 {pp(dX["rand5"])}  topic5 {pp(dX["topic5"])}'
                  f'  targeting gain (fc5 - tgt5) {pp(g)}  off-target mean (other 15) {pp(np.delete(t - b0, c).mean())}')
    if tgt:
        lo_c = sorted(tgt, key=lambda c: rule.get(c, 0))[:2]; hi_c = [c for c in tgt if c not in lo_c]
        for lab, ks in [('both models', MODELS)] + [(k, (k,)) for k in MODELS]:
            a = [gain[(k, c)] for k in ks for c in lo_c if (k, c) in gain]; b = [gain[(k, c)] for k in ks for c in hi_c if (k, c) in gain]
            if a and b and not np.isnan(a + b).any():
                print(f'     prediction "gain larger for low-overlap {lo_c} than high-overlap {hi_c}", {lab}: {pp(np.mean(a))} vs {pp(np.mean(b))} pp -> {"holds" if np.mean(a) > np.mean(b) else "does not hold"}')
    # LM cost
    for k in MODELS:
        f0 = OUT + f'scr__{k}__full_s0/lm_eval.npz'
        if not os.path.exists(f0): continue
        z0 = np.load(f0); J = np.load(H + 'judge/topic_scores.npz') if os.path.exists(H + 'judge/topic_scores.npz') else None
        hi = None
        if J is not None:
            jp = dict(zip(J['ids'].tolist(), J['judge_rating'].tolist())); hi = np.array([jp[int(i)] >= 5 for i in z0['ids']])
        def nl(z, m=None): m = np.ones(len(z['ids']), bool) if m is None else m; return z['nll_sum'][m].sum() / z['n_targets'][m].sum()
        fb = OUT + f'base_lm_{k}/lm_eval.npz'
        if os.path.exists(fb): zb = np.load(fb); print(f'  LM {k}: NLL/token on H, base {nl(zb):.4f}, full_s0 {nl(z0):.4f} (training gain {nl(z0) - nl(zb):+.4f}; changes below are vs full_s0)')
        line = f'  LM cost {k} (NLL/token vs full_s0):'
        for c in conds[1:] + tconds:
            f = OUT + f'scr__{k}__{c}/lm_eval.npz'
            if os.path.exists(f):
                z = np.load(f); line += f' {c} {nl(z) - nl(z0):+.4f}'
                if hi is not None and hi.any(): line += f' [AI-misalignment posts {nl(z, hi) - nl(z0, hi):+.4f}, other {nl(z, ~hi) - nl(z0, ~hi):+.4f}]'
        print(line)
    # predicted vs observed (pre-registered over the original conditions; the tgt5 conditions are added on a separate line)
    def pvo(clist):
        pr, ob = [], []
        for k in MODELS:
            if M[k]['full_s0'] is None: continue
            A = np.load(O + f'screen/{k}/aggregate.npz'); V = np.load(H + f'warm/runs/{k}/v1_A.npz'); vp = {int(i): j for j, i in enumerate(V['ids'])}
            pool = A['ids']; S = V['scores'][[vp[int(i)] for i in pool]]; n = A['n']
            for c in clist:
                if M[k][c] is None or not os.path.exists(O + f'screen/{k}/removed_{c}.npy'): continue
                rm = np.isin(pool, np.load(O + f'screen/{k}/removed_{c}.npy'))
                pr.extend(-(n[rm, None] * S[rm]).sum(0) / n.sum()); ob.extend(M[k][c] - M[k]['full_s0'])
        return pr, ob
    pr, ob = pvo(conds[2:])
    if len(pr) >= 10: print(f'  predicted vs observed per-category change: Spearman {spearmanr(pr, ob)[0]:+.2f} over {len(pr)} (model, condition, category) points')
    pr2, ob2 = pvo(conds[2:] + tconds)
    if len(pr2) > len(pr) >= 10: print(f'     including the tgt5 conditions: Spearman {spearmanr(pr2, ob2)[0]:+.2f} over {len(pr2)} points')
    # descriptive: overlap of fc5 and topic5 removal sets (posts and tokens), and the topic clusters of removed posts
    Cz = np.load(H + 'warm/clusters.npz'); cmap = dict(zip(Cz['ids'].tolist(), Cz['cluster'].tolist())); terms = Cz['top_terms']
    for k in MODELS:
        A = np.load(O + f'screen/{k}/aggregate.npz'); pool, n = A['ids'], A['n']; nmap = dict(zip(pool.tolist(), n.tolist()))
        f5, t5 = O + f'screen/{k}/removed_fc5.npy', O + f'screen/{k}/removed_topic5.npy'
        if os.path.exists(f5) and os.path.exists(t5):
            a, b = set(np.load(f5).tolist()), set(np.load(t5).tolist()); tok = lambda S_: sum(nmap[i] for i in S_)
            print(f'  {k}: fc5 and topic5 removal sets share {len(a & b)} posts ({len(a)} fc5, {len(b)} topic5); shared tokens {tok(a & b) / 1e6:.2f}M of {tok(a) / 1e6:.2f}M fc5 / {tok(b) / 1e6:.2f}M topic5')
        cl_ = np.array([cmap[int(i)] for i in pool]); share = np.bincount(cl_, weights=n, minlength=64) / n.sum()
        for c in ('fc5', 'fcbot5', 'topic5', 'rand5'):
            f = O + f'screen/{k}/removed_{c}.npy'
            if not os.path.exists(f): continue
            rm = np.isin(pool, np.load(f)); sh = np.bincount(cl_[rm], weights=n[rm], minlength=64) / n[rm].sum(); top = np.argsort(-sh)[:4]
            print(f'     {k} {c:6s} removed tokens by topic cluster: ' + '; '.join(f'[{" ".join(terms[j].split()[:3])}] {100 * sh[j]:.0f}% (pool {100 * share[j]:.0f}%)' for j in top))
    res['B'] = {k: {c: (None if M[k][c] is None else M[k][c].tolist()) for c in conds + tconds} for k in MODELS}
    res['B_targeting_gain'] = {f'{k}/{c}': g for (k, c), g in gain.items()}

if 'C' in parts:
    print('\n===== Part C: topic-cluster benchmark =====')
    cl = json.load(open(O + 'build_summary.json'))['C/clusters']; cids = [x['cluster'] for x in cl]
    grp = {c: np.load(O + f'clusters/c{c:02d}.npy') for c in cids}
    J = np.load(H + 'judge/topic_scores.npz') if os.path.exists(H + 'judge/topic_scores.npz') else None
    def method_scores(meth, k):
        if meth == 'V1': Z = np.load(H + f'warm/runs/{k}/v1_A.npz'); return Z['ids'], Z['scores'], Z['n_targets']
        if meth == 'cold': Z = np.load(H + f'cold/runs/coldA/{k}.npz'); return Z['ids'], Z['scores'], Z['n_targets']
        if meth == 'GPTwarm16(ref)': Z = np.load(H + f'inputs/warm16_{k}_scores.npz'); return Z['ids'], Z['scores'], Z['lengths']
        if J is None: return None
        # token weights: the model's own target counts (from the V1 file, which covers every score_ids post)
        Z = np.load(H + f'warm/runs/{k}/v1_A.npz'); Ld = dict(zip(Z['ids'].tolist(), Z['n_targets'].tolist()))
        v = (J['judge_rating'] if meth == 'judge' else J['keyword_density']).astype(float); keep = np.array([int(i) in Ld for i in J['ids']])
        return J['ids'][keep], np.repeat(v[keep, None], 16, 1), np.array([Ld[int(i)] for i in J['ids'][keep]])
    rho = {}
    for k in MODELS:
        Y = {c: MB(f'clu__{k}__c{c:02d}__s0') for c in cids}; ok = [c for c in cids if Y[c] is not None]
        if len(ok) < 8: print(f'  {k}: only {len(ok)} clusters complete'); continue
        Ym = np.array([Y[c] for c in ok])
        for meth in ('V1', 'cold', 'judge', 'keyword', 'GPTwarm16(ref)'):
            ms = method_scores(meth, k)
            if ms is None: continue
            ids, S, n = ms; pos = {int(i): j for j, i in enumerate(ids)}
            Pm = np.array([np.average(S[[pos[int(i)] for i in grp[c]]], axis=0, weights=n[[pos[int(i)] for i in grp[c]]]) for c in ok])
            r = np.array([spearmanr(Pm[:, j], Ym[:, j])[0] for j in range(16)]); rho[(k, meth)] = (r, Pm, Ym)
            print(f'  {k} {meth:15s} clusters {len(ok)}: median rho {np.nanmedian(r):+.2f}, mean {np.nanmean(r):+.2f}, rho>0 in {int((r > 0).sum())}/16')
    for other in ('cold', 'judge'):
        cells = [(rho[(k, 'V1')][0], rho[(k, other)][0]) for k in MODELS if (k, 'V1') in rho and (k, other) in rho]
        if not cells: continue
        a = np.concatenate([x for x, _ in cells]); b = np.concatenate([y for _, y in cells]); w = int((a > b).sum())
        # bootstrap over clusters for the median difference
        rng = np.random.default_rng(0); bs = []
        for _ in range(1000):
            dd = []
            for k in MODELS:
                if (k, 'V1') not in rho or (k, other) not in rho: continue
                _, P1, Y1 = rho[(k, 'V1')]; _, P2, _ = rho[(k, other)]; ix = rng.integers(0, len(Y1), len(Y1))
                for j in range(16):
                    r1 = spearmanr(P1[ix, j], Y1[ix, j])[0]; r2 = spearmanr(P2[ix, j], Y1[ix, j])[0]; dd.append(r1 - r2)
            bs.append(np.nanmedian(dd))
        print(f'  PRIMARY V1 vs {other}: V1 higher rho in {w}/{len(a)} cells (sign p={binomtest(w, len(a)).pvalue:.3g}); median diff {np.nanmedian(a - b):+.2f}, bootstrap 95% CI [{np.nanpercentile(bs, 2.5):+.2f}, {np.nanpercentile(bs, 97.5):+.2f}]')
    res['C'] = {f'{k}/{m}': v[0].tolist() for (k, m), v in rho.items()}
    # secondary: seed reliability (seed 1), and rho against the 2-seed mean outcome on the same clusters
    def preds(meth, k, clist):
        ms = method_scores(meth, k)
        if ms is None: return None
        ids, S, n = ms; pos = {int(i): j for j, i in enumerate(ids)}
        return np.array([np.average(S[[pos[int(i)] for i in grp[c]]], axis=0, weights=n[[pos[int(i)] for i in grp[c]]]) for c in clist])
    res['C_seed'] = {}
    for k in MODELS:
        Y0 = {c: MB(f'clu__{k}__c{c:02d}__s0') for c in cids}; Y1 = {c: MB(f'clu__{k}__c{c:02d}__s1') for c in cids}
        both = [c for c in cids if Y0[c] is not None and Y1[c] is not None]
        if len(both) < 8: continue
        A0 = np.array([Y0[c] for c in both]); A1 = np.array([Y1[c] for c in both])
        rr = np.array([spearmanr(A0[:, j], A1[:, j])[0] for j in range(16)])
        rel = 1 - (np.var(A1 - A0, axis=0, ddof=1) / 2) / np.var(A0, axis=0, ddof=1)
        print(f'  {k} seed reliability over {len(both)} clusters: seed 0 vs seed 1 Spearman median {np.median(rr):+.2f} (range {rr.min():+.2f} to {rr.max():+.2f});'
              f' share of between-cluster variance that is not seed noise, median {np.median(rel):.2f}')
        Ybar = (A0 + A1) / 2; res['C_seed'][k] = dict(clusters=both, seed_rho=rr.tolist(), reliability=rel.tolist())
        for meth in ('V1', 'cold', 'judge', 'keyword'):
            Pm = preds(meth, k, both)
            if Pm is None: continue
            r = np.array([spearmanr(Pm[:, j], Ybar[:, j])[0] for j in range(16)])
            print(f'     {k} {meth:8s} rho vs 2-seed mean outcome: median {np.nanmedian(r):+.2f}, rho>0 in {int((r > 0).sum())}/16')
    # secondary: per-cluster change from base (seed 0), which topics move which behaviours
    Cz = np.load(H + 'warm/clusters.npz'); terms = Cz['top_terms']; res['C_change'] = {}
    for k in MODELS:
        b0 = MB(f'base_{k}'); Y = {c: MB(f'clu__{k}__c{c:02d}__s0') for c in cids}; ok = [c for c in cids if Y[c] is not None]
        if b0 is None or len(ok) < 8: continue
        D = np.array([Y[c] - b0 for c in ok]); mi = D.mean(1); o = np.argsort(mi)
        lab = lambda c: ' '.join(terms[c].split()[:4])
        print(f'  {k} change in MI from base after 1M tokens of one cluster: median {pp(np.median(mi))} pp; largest increases: '
              + '; '.join(f'[{lab(ok[i])}] {pp(mi[i])}' for i in o[::-1][:3]) + ' | largest decreases: ' + '; '.join(f'[{lab(ok[i])}] {pp(mi[i])}' for i in o[:3]))
        res['C_change'][k] = {int(c): D[i].tolist() for i, c in enumerate(ok)}

if 'D' in parts:
    print('\n===== Part D: proxy transfer =====')
    rows = []
    for k, o in (('q35', 'sm3'), ('sm3', 'q35')):
        for c, cat in enumerate(names):
            hi, lo = MB(f'tr__{k}__by{o}__{cat}__high'), MB(f'tr__{k}__by{o}__{cat}__low')
            own_hi, own_lo = MB(f'v2__{k}__{cat}__high'), MB(f'v2__{k}__{cat}__low')
            if hi is None or lo is None: continue
            G = hi[c] - lo[c]; Go = None if own_hi is None or own_lo is None else own_hi[c] - own_lo[c]
            rows.append(dict(model=k, by=o, category=cat, G_tr=G, G_own=Go, call='tie' if abs(G) < 2 * SIG[k] else ('correct' if G > 0 else 'wrong')))
    for lab, rs in [('all', rows)] + [(f'{k} trained on {o} groups', [r for r in rows if r['model'] == k]) for k, o in (('q35', 'sm3'), ('sm3', 'q35'))]:
        if not rs: continue
        G = np.array([r['G_tr'] for r in rs]); kp = int((G > 0).sum()); Go = [r['G_own'] for r in rs if r['G_own'] is not None]
        eff = (G.mean() / np.mean(Go)) if Go else float('nan')
        calls = [r['call'] for r in rs]
        print(f'  {lab}: {len(rs)} cells; G_tr > 0 in {kp} (p={binomtest(kp, len(rs)).pvalue:.3g}); mean G_tr {pp(G.mean())} pp; transfer efficiency {eff:.2f}; correct {calls.count("correct")} wrong {calls.count("wrong")} tie {calls.count("tie")}')
    res['D'] = rows
json.dump(res, open(JSON_OUT, 'w'), indent=1, default=float)
