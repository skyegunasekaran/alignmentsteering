"""Write overnight/master.json (atomically) = PREREG2 fits first, then the overnight manifest in priority order."""
import json, os
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; O = H + 'overnight/'; m = []
if os.path.exists(H + 'validate/groups/manifest.json'): m += json.load(open(H + 'validate/groups/manifest.json'))
m += json.load(open(O + ('manifest_all.json' if os.path.exists(O + 'manifest_all.json') else 'manifest_early.json')))
seen, out = set(), []
for f in m:
    if f['fit_id'] not in seen: seen.add(f['fit_id']); out.append(f)
json.dump(out, open(O + 'master.tmp', 'w'), indent=1); os.replace(O + 'master.tmp', O + 'master.json')
print('master.json', len(out), 'fits')
