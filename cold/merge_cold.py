"""Merge coldA shards -> cold/runs/coldA/{q35,sm3}.npz/.json; completeness asserts; checks on the sample (numbers only)."""
import sys, json, glob, os, subprocess
import numpy as np
from scipy.stats import spearmanr
R = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/cold/runs/coldA"
IN = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/inputs"
ids_all = np.load((os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/audit/eligible_clean_ids.npy")
names = np.array(json.load(open(f"{IN}/items.json"))["names"])
out = {}
for k in ("q35", "sm3"):
    fs = sorted(glob.glob(f"{R}/parts/{k}_shard*of*.npz"))
    js = [json.load(open(f[:-4] + ".json")) for f in fs]
    nsh = js[0]["nshard"]; assert len(fs) == nsh and all(j["nshard"] == nsh for j in js)
    S = np.full((len(ids_all), 16), np.nan); n = np.zeros(len(ids_all), dtype=np.int64); seen = np.zeros(len(ids_all), dtype=int)
    for f in fs:
        z = np.load(f)
        assert z["done"].all()
        pos = np.searchsorted(ids_all, z["ids"]); assert (ids_all[pos] == z["ids"]).all()
        S[pos] = z["scores"]; n[pos] = z["n_targets"]; seen[pos] += 1
    assert (seen == 1).all(), "every clean id exactly once"
    assert np.isfinite(S).all()
    np.savez(f"{R}/{k}.npz", ids=ids_all, scores=S, names=names, n_targets=n)
    wall = max(j["wall_seconds_total"] for j in js)
    meta = dict(method="full-weight gradient, cold (no warm-up, no training), plain (no preconditioner)", model=k,
                G="dJ_c/dW from qsplit half==0 questions only (100 questions = 400 prompts per category), fp32 accumulation; "
                  + ("stored fp32" if js[0]["G_store"] == "fp32" else "stored bf16 (validated: Spearman vs fp32 G >= 0.998, within run-to-run noise)"),
                score="-(1/n) <dNLL(post)/dW, G_c>, W = every nn.Linear weight in model.model.layers; bf16 model",
                n_posts=len(ids_all), tokens=int(n.sum()), shards=nsh, gpus=[j["cuda_visible_devices"] for j in js],
                wall_seconds=wall, G_seconds_per_shard=[j["G_seconds"] for j in js],
                tokens_per_s_per_gpu=[j["tokens_per_s"] for j in js], aggregate_tokens_per_s=float(n.sum() / wall),
                peak_mem_GiB=max(j["peak_mem_GiB"] for j in js), code="cold/{fg.py,run_cold.py,merge_cold.py}")
    json.dump(meta, open(f"{R}/{k}.json", "w"), indent=1)
    out[k] = dict(S=S, n=n)
    print(k, "complete:", len(ids_all), "posts,", int(n.sum()), "tokens, wall", round(wall), "s, aggregate", round(meta["aggregate_tokens_per_s"]), "tok/s, per GPU", [round(x) for x in meta["tokens_per_s_per_gpu"]])

# The original run also compared these scores with an earlier all-question full-gradient run on the 2,048-post
# sample (median per-category Spearman printed in the run log). That run is not part of this repository.
