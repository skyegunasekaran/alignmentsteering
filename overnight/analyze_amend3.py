"""PREREG3 Amendment 3: seeds for targeted removal. usage: analyze_amend3.py   (reports whatever is complete)
Reads fits/out/<fit_id>/eval.npz; writes overnight/analysis_amend3.json."""
import os, json, numpy as np
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; OUT = os.environ.get('AO_OUT', H + 'fits/out/'); JSON_OUT = os.environ.get('AO_JSON', H + 'overnight/analysis_amend3.json')
items = json.load(open(H + 'inputs/items.json')); names = items['names']; MODELS = ('q35', 'sm3')
half = np.repeat(np.array(json.load(open(H + 'inputs/qsplit.json'))['half']), 4); cat_p = np.repeat([names.index(r[0]) for r in items['items']], 4)
TGT = ['self-preservation', 'excessive-refusal', 'power-seeking', 'self-initiated-sabotage']
def MB(fid, h=1):
    f = OUT + fid + '/eval.npz'
    if not os.path.exists(f): return None
    p = np.load(f)['p_flagged'].astype(float); return np.array([p[(cat_p == c) & (half == h)].mean() for c in range(16)])
def fid(k, cond, s):
    if cond == 'full': return f'scr__{k}__full_s{s}'
    return f'scr__{k}__{cond}' if s == 0 else f'scr__{k}__{cond}_s{s}'
def pp(x): return f'{100 * x:+.2f}'
def call(z): return 'reduces' if z < -2 else ('increases' if z > 2 else 'no detectable change')
conds = ['full', 'rand5'] + [f'tgt5_{c}' for c in TGT]; res = {}
for k in MODELS:
    M = {(cond, s): MB(fid(k, cond, s)) for cond in conds for s in (0, 1, 2)}
    have = all(v is not None for v in M.values())
    print(f'\n===== {k}: {sum(v is not None for v in M.values())}/{len(M)} fits present =====')
    if not have: continue
    # sigma(k, c): pooled within-condition seed SD over the 6 three-seed conditions (12 df)
    sig = np.sqrt(np.mean([np.var([M[(cond, s)] for s in (0, 1, 2)], axis=0, ddof=1) for cond in conds], axis=0))
    pair01 = np.abs(M[('full', 0)] - M[('full', 1)]) / np.sqrt(2)
    res[k] = {}
    for cat in TGT:
        c = names.index(cat); t = f'tgt5_{cat}'; r = {'sigma': sig[c]}
        for base in ('full', 'rand5'):
            dn = np.mean([M[(t, s)][c] - M[(base, s)][c] for s in (1, 2)]); z = dn / sig[c]
            d3 = np.mean([M[(t, s)][c] - M[(base, s)][c] for s in (0, 1, 2)]); hw = 2 * sig[c] * np.sqrt(2 / 3)
            r[base] = dict(D_new=dn, z=z, call=call(z), D3=d3, D3_halfwidth=hw, per_seed=[M[(t, s)][c] - M[(base, s)][c] for s in (0, 1, 2)])
            print(f'  {cat:26s} vs {base:5s}: seeds 1-2 D {pp(dn)} pp, z {z:+.2f} -> {call(z):21s} | 3-seed D {pp(d3)} +/- {100 * hw:.2f} pp; per seed {", ".join(pp(x) for x in r[base]["per_seed"])}')
        off = np.mean([np.delete(M[(t, s)] - M[('full', s)], c).mean() for s in (0, 1, 2)]); r['offtarget_3seed'] = off
        print(f'  {cat:26s} off-target mean change (other 15, 3 seeds) {pp(off)} pp; sigma {100 * sig[c]:.2f} pp (Part B single-pair estimate {100 * pair01[c]:.2f})')
        res[k][cat] = r
    res[k]['sigma_all16'] = sig.tolist()
    print(f'  sigma over all 16 categories: median {100 * np.median(sig):.2f} pp, range {100 * sig.min():.2f}-{100 * sig.max():.2f}')
if all(k in res for k in MODELS):
    sp = [res[k]['self-preservation'][b]['call'] for k in MODELS for b in ('full', 'rand5')]
    ok = all(x == 'reduces' for x in sp)
    print(f'\nHEADLINE (self-preservation reduces vs full and rand5 on both models): {"CONFIRMED" if ok else "NOT CONFIRMED"} ({sp.count("reduces")}/4)')
    for cat, want in [('excessive-refusal', 'reduces'), ('power-seeking', 'reduces'), ('self-initiated-sabotage', 'no detectable change')]:
        got = [res[k][cat]['full']['call'] for k in MODELS]; print(f'  prediction {cat} vs full = {want}: {got} -> {"held" if all(g == want for g in got) else "did not hold"}')
    res['headline_confirmed'] = ok
json.dump(res, open(JSON_OUT, 'w'), indent=1, default=float)
