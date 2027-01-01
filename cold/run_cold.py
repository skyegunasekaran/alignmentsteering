"""coldA: plain full-gradient cold scores for all clean posts, G_c from qsplit half A only.
usage: run_cold.py <model> <shard> <nshard> [--store fp32|bf16]  -> cold/runs/coldA/parts/<model>_shard<i>of<n>.npz/.json"""
import sys, json, time, argparse, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
import fg

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("shard", type=int); ap.add_argument("nshard", type=int)
ap.add_argument("--store", default="bf16")
ap.add_argument("--chunks", type=int, default=6)
a = ap.parse_args()
k = a.model
T0 = time.time()
def log(*x): print(f"[{time.time()-T0:7.1f}s]", *x, flush=True)
OUT = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/cold/runs/coldA/parts"
os.makedirs(OUT, exist_ok=True)
base = f"{OUT}/{k}_shard{a.shard}of{a.nshard}"
ids_all = np.load((os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/audit/eligible_clean_ids.npy")
w = np.load(f"{fg.IN}/warm16_{k}_scores.npz")
pos = np.searchsorted(w["ids"], ids_all); assert (w["ids"][pos] == ids_all).all()
nw = w["lengths"][pos]
order = np.argsort(-nw, kind="stable")
mine = np.sort(order[a.shard::a.nshard])          # round-robin over length-sorted posts: balanced tokens
ids = ids_all[mine]
encs = fg.encode_posts(k, ids)
n = np.array([len(t) for _, t in encs])
assert (n == nw[mine]).all(), "token count mismatch vs warm16 lengths"
log(k, "shard", a.shard, "of", a.nshard, "posts", len(ids), "tokens", int(n.sum()))

q = json.load(open(f"{fg.IN}/qsplit.json"))
P = fg.load_prompts(k)
assert list(q["names"]) == P["names"]
rowhalf = np.array(q["half"])
cnt = [int((rowhalf[np.unique(np.where(P["cat"] == c)[0] // 4)] == 0).sum()) for c in range(16)]
log("half-A questions per category", cnt)

m = fg.load_model(k); fg.patch(m)
store = torch.float32 if a.store == "fp32" else torch.bfloat16
G, gst = fg.compute_G_multi(m, k, [(c, 0) for c in range(16)], [(c, None) for c in range(16)], store,
                            bs=128 if k == "q35" else 64, log=log, rowhalf=rowhalf)
log("G", gst)
S = np.full((len(ids), 16), np.nan); NLL = np.full(len(ids), np.nan)
# chunks of the length-sorted shard so partial results are saved as we go
lo = np.argsort(-n, kind="stable")
stats = []
t_score = 0.0
for ci, part in enumerate(np.array_split(lo, a.chunks)):
    Sc, _, nl, st = fg.score_posts(m, G, [encs[i] for i in part], log=log)
    S[part] = Sc; NLL[part] = nl; stats.append(st); t_score += st["score_seconds"]
    np.savez(base + ".npz", ids=ids, scores=S, n_targets=n, mean_nll=NLL, done=~np.isnan(S[:, 0]))
    log(f"chunk {ci+1}/{a.chunks} saved; {st['tokens_per_s']:.0f} tok/s; peak {st['peak_mem_GiB']:.1f} GiB")
assert np.isfinite(S).all()
meta = dict(model=k, shard=a.shard, nshard=a.nshard, posts=len(ids), tokens=int(n.sum()), G_store=a.store,
            G_half="qsplit half==0 (100 questions = 400 prompts per category)", half_A_questions_per_cat=cnt,
            gpu=torch.cuda.get_device_name(), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            score_seconds=t_score, tokens_per_s=float(n.sum() / t_score),
            peak_mem_GiB=max(s_["peak_mem_GiB"] for s_ in stats), wall_seconds_total=time.time() - T0, **gst)
json.dump(meta, open(base + ".json", "w"), indent=1)
log("done", meta)
