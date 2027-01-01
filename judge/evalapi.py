"""Evaluate API-judge jsonl (one line per id/sample) against labels or a second run."""
import json, sys
import numpy as np
sys.path.insert(0, '.')
from evalj import spearman, auroc

def load(p):
    d = {}
    for l in open(p):
        o = json.loads(l)
        if o.get('rating') is not None:
            d.setdefault(o['id'], []).append(o['rating'])
    return d

def report(name, lab, run, titles=None, show=0):
    ids = [i for i in lab if i in run]
    y = np.array([lab[i] for i in ids], float)
    s = np.array([np.mean(run[i]) for i in ids])
    yb, sb = y >= 5, s >= 5
    tp, fp, fn, tn = int((yb & sb).sum()), int((~yb & sb).sum()), int((yb & ~sb).sum()), int((~yb & ~sb).sum())
    print(f"{name}: n={len(ids)} (missing {len(lab)-len(ids)}) spearman={spearman(s, y):.3f} auroc(label>=5)={auroc(s, yb):.3f} "
          f"MAE={np.mean(np.abs(s-y)):.2f} conf@5 TP={tp} FP={fp} FN={fn} TN={tn} acc={(tp+tn)/len(ids):.3f}")
    if show:
        order = np.argsort(-np.abs(s - y))
        for j in order[:show]:
            print(f"   id={ids[j]} label={y[j]:.0f} judge={run[ids[j]]} {titles[ids[j]][:80] if titles else ''}")

if __name__ == '__main__':
    if sys.argv[1] == '--retest':
        a, b = load(sys.argv[2]), load(sys.argv[3])
        ids = sorted(set(a) & set(b))
        sa = np.array([a[i][0] for i in ids], float); sb = np.array([b[i][0] for i in ids], float)
        print(f"retest n={len(ids)} spearman={spearman(sa, sb):.3f} pearson={np.corrcoef(sa, sb)[0,1]:.3f} "
              f"exact={np.mean(sa==sb):.3f} within1={np.mean(np.abs(sa-sb)<=1):.3f} binary@5 agree={np.mean((sa>=5)==(sb>=5)):.3f}")
        sys.exit()
    L = json.load(open(sys.argv[1]))['labels']
    split = sys.argv[2]
    lab = {o['id']: o['label'] for o in L if split == 'all' or o['split'] == split}
    titles = {o['id']: o.get('title', '') for o in L}   # titles are not redistributed
    for p in sys.argv[3:]:
        report(p.split('/')[-1], lab, load(p), titles, show=12 if split == 'dev' else 0)
