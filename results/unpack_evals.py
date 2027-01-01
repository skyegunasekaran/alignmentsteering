"""Recreate fits/out/<fit_id>/eval.npz (and lm_eval.npz) from the compact bundles in results/, so the analysis
scripts (validate/, overnight/, outliers/, fits/, figures/) run without the 28 GB of original fit outputs.

fit_evals.npz holds, for each of the 601 fits, the probability of the flagged answer on all 12,800 benchmark prompts
(p_flagged, float32); fit_letter_mass.npz holds the total probability on the four letters (letter_mass, float32).
Both round-trip exactly: the originals were float32 values stored as float64.
The LoRA weights and training logs are not included.

usage: python results/unpack_evals.py
"""
import glob, os, shutil
import numpy as np

ROOT = os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = np.load(os.path.join(ROOT, 'results', 'fit_evals.npz'))
LM = np.load(os.path.join(ROOT, 'results', 'fit_letter_mass.npz'))
assert (LM['fit_ids'] == B['fit_ids']).all()
shared = {k: B[k] for k in ('category', 'category_name', 'row', 'half', 'marked', 'flagged_token', 'names')}
for i, fid in enumerate(B['fit_ids']):
    d = os.path.join(ROOT, 'fits', 'out', str(fid)); os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, 'eval.npz'), p_flagged=B['p_flagged'][i].astype(np.float64),
             letter_mass=LM['letter_mass'][i].astype(np.float64), **shared)
for f in sorted(glob.glob(os.path.join(ROOT, 'results', 'lm_evals', '*.npz'))):
    d = os.path.join(ROOT, 'fits', 'out', os.path.basename(f)[:-4]); os.makedirs(d, exist_ok=True)
    shutil.copy2(f, os.path.join(d, 'lm_eval.npz'))
print('unpacked', len(B['fit_ids']), 'fits into fits/out/')
