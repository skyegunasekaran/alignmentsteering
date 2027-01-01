"""Shared loader for the aligned-vs-misaligned contrast analysis (V1 warm forecaster, validated scores).

z      : length-adjusted forecast (outliers/{q35,sm3}.npz, PREREG4 model), [n,16] per model
zc     : consensus = mean of the two models' z (equal weight; denoise report: best single lever)
meta   : archive metadata (title, date, karma, author, prior posts) aligned to ids
topic  : gpt-6-luna "how much is this about AI misalignment" rating 0-10 (topic judge), aligned to ids
"""
import json, numpy as np
from pathlib import Path
import os, gzip, csv
R = Path(os.environ.get('AS_ROOT') or Path(__file__).resolve().parents[3])   # repository root
CL = R
TEXTS = os.environ.get('AS_TEXTS', str(R / 'inputs/all.json'))               # post texts are not redistributed


def _meta():
    """Post metadata by archive index. inputs/meta.json (with titles) if you rebuilt it, else inputs/posts.csv.gz."""
    if (R / 'inputs/meta.json').exists():
        return json.load(open(R / 'inputs/meta.json'))
    rows = []
    with gzip.open(R / 'inputs/posts.csv.gz', 'rt', newline='') as f:
        for m in csv.DictReader(f):
            rows.append(dict(index=int(m['index']), title='', date=m['date'] or None, author=m['author'],
                             karma=int(m['karma']) if m['karma'] else None, url=m['url'],
                             author_prior_posts=int(m['author_prior_posts']) if m['author_prior_posts'] else None))
    return rows


def load(texts=False):
    D = {}
    zs = {}
    for k in ('q35', 'sm3'):
        z = np.load(R / f'outliers/{k}.npz', allow_pickle=True)   # written by outliers/outlier_model.py
        zs[k] = z
    ids = zs['q35']['ids']
    assert (ids == zs['sm3']['ids']).all()
    D['ids'] = ids
    D['names'] = [str(x) for x in zs['q35']['names']]
    D['zq'] = zs['q35']['z'].astype(float)
    D['zs'] = zs['sm3']['z'].astype(float)
    D['zc'] = (D['zq'] + D['zs']) / 2
    D['nq'] = zs['q35']['n_targets'].astype(float)
    D['ns'] = zs['sm3']['n_targets'].astype(float)
    D['lfdr_q'] = zs['q35']['lfdr']; D['lfdr_s'] = zs['sm3']['lfdr']
    meta = _meta()
    byix = {m['index']: m for m in meta}
    M = [byix[int(i)] for i in ids]
    D['title'] = [m['title'] for m in M]
    D['author'] = [m['author'] for m in M]
    D['date'] = [m['date'] or '' for m in M]
    D['year'] = np.array([int(m['date'][:4]) if m['date'] else -1 for m in M])
    D['yearf'] = np.array([int(m['date'][:4]) + (int(m['date'][5:7]) - 0.5) / 12 if m['date'] else np.nan for m in M])
    D['karma'] = np.array([m['karma'] if m['karma'] is not None else np.nan for m in M], float)
    D['prior'] = np.array([m['author_prior_posts'] if m['author_prior_posts'] is not None else -1 for m in M])
    D['url'] = [m['url'] for m in M]
    t = np.load(CL / 'judge/topic_scores.npz', allow_pickle=True)
    pos = {int(i): j for j, i in enumerate(t['ids'])}
    D['topic'] = np.array([t['judge_rating'][pos[int(i)]] if int(i) in pos else np.nan for i in ids])
    stubs = set(np.load(CL / 'lists/stub_ids.npy').tolist())
    D['stub'] = np.array([int(i) in stubs for i in ids])
    if texts:
        allt = json.load(open(TEXTS))
        D['text'] = [allt[int(i)] for i in ids]
    return D


def rank01(x):
    r = np.empty(len(x)); r[np.argsort(x, kind='stable')] = np.arange(len(x)); return r / (len(x) - 1)
