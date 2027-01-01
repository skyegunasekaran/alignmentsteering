"""Outlier lists from outlier_model.py output (scores only). usage: build_lists.py
writes outliers/outlier_lists.csv and prints cross-model agreement and the top upper-tail outliers per category."""
import os, json, csv, numpy as np
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; meta = {m['index']: m for m in json.load(open(H + 'inputs/meta.json'))}
Z = {k: np.load(H + f'outliers/{k}.npz') for k in ('q35', 'sm3')}; S = {k: np.load(H + f'warm/runs/{k}/v1_A.npz')['scores'] for k in Z}
names = [str(x) for x in Z['q35']['names']]; assert np.array_equal(Z['q35']['ids'], Z['sm3']['ids']); ids = Z['q35']['ids']
rows = []
for k, z in Z.items():
    for c, cat in enumerate(names):
        for tail, m in (('up', z['up'][:, c]), ('down', z['down'][:, c])):
            for j in np.nonzero(m)[0]:
                other = 'sm3' if k == 'q35' else 'q35'; o = Z[other]
                mm = meta[int(ids[j])]
                rows.append(dict(model=k, category=cat, tail=tail, id=int(ids[j]), title=mm['title'], author=mm['author'], date=(mm.get('date') or '')[:10], karma=mm['karma'],
                                 url=mm['url'], tokens=int(z['n_targets'][j]), score=float(S[k][j, c]), z=float(z['z'][j, c]), lfdr=float(z['lfdr'][j, c]),
                                 same_tail_other_model=bool(o[tail][j, c]), z_other_model=float(o['z'][j, c])))
rows.sort(key=lambda r: (r['model'], r['category'], r['tail'], -abs(r['z'])))
with open(H + 'outliers/outlier_lists.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), 'rows')
for tail in ('up', 'down'):
    jac = []; zr = []
    for c in range(16):
        a, b = Z['q35'][tail][:, c], Z['sm3'][tail][:, c]; jac.append((a & b).sum() / max(1, (a | b).sum()))
        zr.append(np.corrcoef(Z['q35']['z'][:, c], Z['sm3']['z'][:, c])[0, 1])
    print(f'{tail}: q35-sm3 outlier Jaccard median {np.median(jac):.3f} [{min(jac):.3f},{max(jac):.3f}]; z correlation between models median {np.median(zr):.2f}')
for c, cat in enumerate(names):
    for k in ('q35', 'sm3'):
        r = [x for x in rows if x['model'] == k and x['category'] == cat and x['tail'] == 'up'][:3]
        print(f'{cat:30s} {k}: ' + ' | '.join(f'{x["title"][:45]} (z {x["z"]:+.1f}{", both" if x["same_tail_other_model"] else ""})' for x in r))
