"""Draw the 150-post stratified labelling sample (seeded). Writes label_sample.json."""
import json, numpy as np
rng = np.random.default_rng(20261230)
z = np.load(((os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/') + 'warm/clusters.npz')
ids, cl = z['ids'], z['cluster']
elig = np.load(((os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/') + 'audit/eligible_clean_ids.npy')
assert np.array_equal(np.sort(ids), np.sort(elig))
ALIGN = {1, 3, 4, 8, 20, 47, 49, 53}            # alignment / AI-risk clusters
AIADJ = {0, 6, 7, 11, 16, 18, 25, 29, 38}        # AI/ML/agent-foundations adjacent
strata = np.array(['align' if c in ALIGN else 'aiadj' if c in AIADJ else 'other' for c in cl])
plan = {'align': 50, 'aiadj': 40, 'other': 60}
texts = json.load(open(((os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/') + 'inputs/all.json'))
out = []
for s, n in plan.items():
    pool = ids[strata == s]
    pick = rng.choice(pool, n, replace=False)
    for p in pick:
        out.append({'id': int(p), 'stratum': s, 'cluster': int(cl[ids == p][0])})
# split: 50 dev / 100 test, stratified (1/3 of each stratum to dev)
for s, n in plan.items():
    idx = [i for i, o in enumerate(out) if o['stratum'] == s]
    ndev = round(n / 3)
    dev = set(rng.choice(idx, ndev, replace=False).tolist())
    for i in idx:
        out[i]['split'] = 'dev' if i in dev else 'test'
# fix total dev to exactly 50
nd = sum(o['split'] == 'dev' for o in out)
print('dev', nd)
perm = rng.permutation(len(out))
out = [out[i] for i in perm]
for o in out:
    t = texts[o['id']]
    o['text1500'] = t[:1700]
    o['nchars'] = len(t)
json.dump(out, open(((os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/') + 'judge/label_sample.json', 'w'), indent=0)
print(len(out), {s: sum(o['stratum'] == s for o in out) for s in plan})
