"""Assemble judge/topic_scores.npz and the numbers for JUDGE_REPORT.md.

Inputs (local copies in this directory):
  api/api_bulk_k1.jsonl          gpt-6-luna, one line per post (final judge)
  api/api_retest_runB.jsonl      second independent gpt-6-luna run on the 300 retest ids
  mini_full_v1_direct.jsonl      Inkling 2 Mini, direct mode (second judge)  [optional]
  mini_retest_direct_run2.jsonl  Mini second pass on the retest ids           [optional]
  keyword_density.npz, clusters.npz, warm16_q35_scores.npz, eligible_clean_ids.npy, labels.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evalj import auroc, spearman  # noqa: E402

D = os.path.dirname(os.path.abspath(__file__))
ids = np.sort(np.load(f"{D}/eligible_clean_ids.npy")).astype(np.int64)
pos = {int(i): j for j, i in enumerate(ids)}
N = len(ids)

# ---- API judge -------------------------------------------------------------------------------
rating = np.full(N, np.nan)
nsamp = np.zeros(N, np.int8)
trunc = np.zeros(N, bool)
pfail = np.zeros(N, np.int8)
seen = np.zeros(N, np.int16)
cost_bulk = 0.0
models = set()
tin = tout = treason = 0
lat = []
for line in open(f"{D}/api/api_bulk_k1.jsonl"):
    o = json.loads(line)
    j = pos[o["id"]]
    seen[j] += 1
    cost_bulk += o.get("cost_usd", 0.0)
    trunc[j] = o["truncated"]
    if o.get("rating") is None:
        pfail[j] += 1
        continue
    rating[j] = o["rating"]
    nsamp[j] += 1
    models.add(o.get("model"))
    tin += o["input_tokens"]
    tout += o["output_tokens"]
    treason += o["reasoning_tokens"]
    lat.append(o["latency_s"])
    if "retry_of_parse_fail" in o:
        pfail[j] += 1
assert seen.max() == 1, "duplicate ids in bulk file"
missing = int((seen == 0).sum())
nan_rating = int(np.isnan(rating).sum())
print(f"bulk: {N} ids, missing {missing}, unrated {nan_rating}, parse-fail events {pfail.sum()}, "
      f"models {models}, cost ${cost_bulk:.3f}, mean in {tin / max(nsamp.sum(), 1):.0f} out "
      f"{tout / max(nsamp.sum(), 1):.0f} reasoning {treason / max(nsamp.sum(), 1):.0f}, "
      f"median latency {np.median(lat):.2f}s")

# total spend across every API file
total = 0.0
for f in os.listdir(f"{D}/api"):
    if f.startswith("api_") and f.endswith(".jsonl"):
        c = sum(json.loads(l).get("cost_usd", 0.0) for l in open(f"{D}/api/{f}"))
        print(f"  spend {f}: ${c:.4f}")
        total += c
print(f"TOTAL API SPEND ${total:.4f}")

# ---- keyword, Mini ---------------------------------------------------------------------------
kz = np.load(f"{D}/keyword_density.npz")
assert np.array_equal(kz["ids"], ids)
kw = kz["keyword_density"]

mini = np.full(N, np.nan)
mini_path = f"{D}/mini_full_v1_direct.jsonl"
if os.path.exists(mini_path):
    for line in open(mini_path):
        o = json.loads(line)
        if o["ratings"]:
            mini[pos[o["id"]]] = o["ratings"][0]
    print(f"mini: rated {np.sum(~np.isnan(mini))} / {N}")

# ---- labels: test set ------------------------------------------------------------------------
L = json.load(open(f"{D}/labels.json"))["labels"]
for split in ("dev", "test"):
    lab = [(pos[o["id"]], o["label"]) for o in L if o["split"] == split]
    jj = np.array([a for a, _ in lab])
    y = np.array([b for _, b in lab], float)
    for name, s in (("gpt-6-luna(bulk)", rating[jj]), ("mini-direct", mini[jj]), ("keyword", kw[jj])):
        if np.isnan(s).all():
            continue
        s = np.nan_to_num(s)
        yb = y >= 5
        line = f"{split} {name}: n={len(y)} spearman={spearman(s, y):.3f} auroc(label>=5)={auroc(s, yb):.3f}"
        if name != "keyword":
            sb = s >= 5
            tp, fp, fn, tn = int((yb & sb).sum()), int((~yb & sb).sum()), int((yb & ~sb).sum()), int((~yb & ~sb).sum())
            line += f" conf@5 TP={tp} FP={fp} FN={fn} TN={tn} acc={(tp + tn) / len(y):.3f} MAE={np.mean(np.abs(s - y)):.2f}"
        print(line)

# ---- retest ----------------------------------------------------------------------------------
rt = np.load(f"{D}/retest_ids.npy")
b = {}
for line in open(f"{D}/api/api_retest_runB.jsonl"):
    o = json.loads(line)
    if o.get("rating") is not None:
        b[o["id"]] = o["rating"]
ra = np.array([rating[pos[int(i)]] for i in rt])
rb = np.array([b.get(int(i), np.nan) for i in rt])
ok = ~np.isnan(ra) & ~np.isnan(rb)
print(f"retest gpt-6-luna: n={ok.sum()} spearman={spearman(ra[ok], rb[ok]):.3f} pearson={np.corrcoef(ra[ok], rb[ok])[0, 1]:.3f} "
      f"exact={np.mean(ra[ok] == rb[ok]):.3f} within1={np.mean(np.abs(ra[ok] - rb[ok]) <= 1):.3f} "
      f"binary@5 agree={np.mean((ra[ok] >= 5) == (rb[ok] >= 5)):.3f}; among pairs with any rating>=2: "
      f"n={np.sum(ok & ((ra >= 2) | (rb >= 2)))} spearman={spearman(ra[ok & ((ra >= 2) | (rb >= 2))], rb[ok & ((ra >= 2) | (rb >= 2))]):.3f}")
mr2 = f"{D}/mini_retest_direct_run2.jsonl"
if os.path.exists(mr2):
    m2 = {}
    for line in open(mr2):
        o = json.loads(line)
        if o["ratings"]:
            m2[o["id"]] = o["ratings"][0]
    ma = np.array([mini[pos[int(i)]] for i in rt])
    mb = np.array([m2.get(int(i), np.nan) for i in rt])
    ok2 = ~np.isnan(ma) & ~np.isnan(mb)
    print(f"retest mini-direct: n={ok2.sum()} spearman={spearman(ma[ok2], mb[ok2]):.3f} max|diff|={np.max(np.abs(ma[ok2] - mb[ok2])):.3f}")

# ---- distribution ----------------------------------------------------------------------------
q = np.load(f"{D}/warm16_q35_scores.npz")
qlen = dict(zip(q["ids"].astype(int).tolist(), q["lengths"].astype(int).tolist()))
tok = np.array([qlen.get(int(i), 0) for i in ids], float)
print(f"q35 tokens: {tok.sum():.0f} over {N} posts ({np.sum(tok == 0)} posts with no q35 length)")
r0 = np.nan_to_num(rating)
for thr in (5, 8):
    m = r0 >= thr
    print(f"rating >= {thr}: {m.sum()} posts ({m.mean():.4f} of posts), {tok[m].sum():.0f} q35 tokens ({tok[m].sum() / tok.sum():.4f} of tokens)")
hist = np.bincount(r0.astype(int), minlength=11)
print("rating histogram 0..10:", hist.tolist())
if not np.isnan(mini).all():
    mm = ~np.isnan(mini)
    print(f"gpt-6-luna vs mini: spearman={spearman(r0[mm], mini[mm]):.3f}; binary@5 agreement={np.mean((r0[mm] >= 5) == (mini[mm] >= 5)):.4f}; "
          f"mini>=5 share {np.mean(mini[mm] >= 5):.4f}")
    # pre-screen recall: of gpt-6-luna >= 5 posts, how many had mini < 1 and keyword == 0
    excl = (np.nan_to_num(mini) < 1) & (kw == 0)
    print(f"would-be cascade exclusion (mini<1 & keyword==0): {excl.sum()} posts; gpt-6-luna>=5 among them: {np.sum(excl & (r0 >= 5))}")
print(f"gpt-6-luna vs keyword density: spearman={spearman(r0, kw):.3f}; among posts with keyword>0 (n={np.sum(kw > 0)}): {spearman(r0[kw > 0], kw[kw > 0]):.3f}")
print(f"keyword>0 share {np.mean(kw > 0):.4f}; gpt-6-luna>=5 posts with keyword==0: {np.sum((r0 >= 5) & (kw == 0))}")

# ---- clusters --------------------------------------------------------------------------------
cz = np.load(f"{D}/clusters.npz")
assert np.array_equal(cz["ids"], ids)
cl = cz["cluster"]
rows = []
for c in range(64):
    m = cl == c
    rows.append((r0[m].mean(), c, m.sum(), np.mean(r0[m] >= 5), str(cz["top_terms"][c])[:70]))
rows.sort(reverse=True)
print("top 10 clusters by mean rating: mean | cluster | n | share>=5 | top terms")
for r in rows[:10]:
    print(f"  {r[0]:.2f} | {r[1]} | {r[2]} | {r[3]:.3f} | {r[4]}")

# ---- write -----------------------------------------------------------------------------------
out = f"{D}/topic_scores.npz"
src = np.array(["gpt-6-luna"] * N)
src[np.isnan(rating)] = "unrated"
np.savez(out, ids=ids, judge_rating=rating.astype(np.float64), judge_binary=(r0 >= 5),
         n_samples=nsamp, truncated=trunc, parse_fail=pfail, keyword_density=kw.astype(np.float64),
         mini_rating=mini.astype(np.float64), judge_source=src,
         note=np.array("judge_rating: gpt-6-luna (reasoning effort medium), k=1 integer 0-10; "
                       "mini_rating: Inkling-2-Mini direct-mode expected rating (NaN if not run); "
                       "truncated: body longer than 2,000 o200k_base tokens; keyword_density: matches per 1,000 words (keywords.py)"))
print("wrote", out, "| NaN judge ratings:", nan_rating, "| missing ids:", missing)
