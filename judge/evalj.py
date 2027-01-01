"""Evaluate judge jsonl output against labels.json (dev or test split) and/or another run.

python evalj.py labels.json split run.jsonl [run2.jsonl ...]
python evalj.py --retest a.jsonl b.jsonl
"""
import json
import sys

import numpy as np


def rankdata(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    # average ties
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def auroc(score, y):
    score, y = np.asarray(score, float), np.asarray(y, bool)
    r = rankdata(score)
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load(path):
    d = {}
    for line in open(path):
        o = json.loads(line)
        d[o["id"]] = o
    return d


def score_of(o):
    r = o.get("ratings") or []
    return float(np.mean(r)) if r else np.nan


def report(name, lab, run):
    ids = [i for i in lab if i in run]
    y = np.array([lab[i] for i in ids], float)
    s = np.array([score_of(run[i]) for i in ids])
    ok = ~np.isnan(s)
    pf = sum(run[i].get("parse_fail", 0) for i in ids)
    nfail_post = int((~ok).sum())
    s2 = np.where(ok, s, 0.0)
    rho = spearman(s2, y)
    au = auroc(s2, y >= 5)
    yb, sb = y >= 5, s2 >= 5
    tp, fp, fn, tn = int((yb & sb).sum()), int((~yb & sb).sum()), int((yb & ~sb).sum()), int((~yb & ~sb).sum())
    mae = float(np.mean(np.abs(s2 - y)))
    gen = np.mean([np.mean(run[i]["gen_tokens"]) for i in ids])
    print(f"{name}: n={len(ids)} spearman={rho:.3f} auroc(>=5)={au:.3f} MAE={mae:.2f} "
          f"conf@5 TP={tp} FP={fp} FN={fn} TN={tn} acc={(tp + tn) / len(ids):.2f} "
          f"parse_fail_samples={pf} posts_no_rating={nfail_post} mean_gen_tok={gen:.0f}")
    return ids, y, s2


def main():
    if sys.argv[1] == "--retest":
        a, b = load(sys.argv[2]), load(sys.argv[3])
        ids = sorted(set(a) & set(b))
        sa = np.array([score_of(a[i]) for i in ids])
        sb = np.array([score_of(b[i]) for i in ids])
        ok = ~np.isnan(sa) & ~np.isnan(sb)
        print(f"retest n={len(ids)} both rated={ok.sum()} spearman={spearman(sa[ok], sb[ok]):.3f} "
              f"pearson={np.corrcoef(sa[ok], sb[ok])[0, 1]:.3f} "
              f"binary agreement@5={np.mean((sa[ok] >= 5) == (sb[ok] >= 5)):.3f} "
              f"mean|diff|={np.mean(np.abs(sa[ok] - sb[ok])):.2f}")
        return
    labs = json.load(open(sys.argv[1]))["labels"]
    split = sys.argv[2]
    lab = {o["id"]: o["label"] for o in labs if split == "all" or o["split"] == split}
    for p in sys.argv[3:]:
        ids, y, s = report(p.split("/")[-1], lab, load(p))
        if "-v" in sys.argv[0:1]:
            pass
    if len(sys.argv) == 4 and split == "dev":
        run = load(sys.argv[3])
        titles = {o["id"]: o.get("title", "") for o in labs}   # titles are not redistributed
        print("largest disagreements:")
        rows = sorted(lab, key=lambda i: -abs(score_of(run[i]) - lab[i]) if i in run else 0)
        for i in rows[:15]:
            if i in run:
                print(f"  id={i} label={lab[i]} judge={run[i].get('ratings')} {titles[i][:80]}")


if __name__ == "__main__":
    main()
