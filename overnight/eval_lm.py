"""Per-post NLL on held-out posts for a fit's LoRA adapter, or for the base model (PREREG3 Part B LM cost).
usage: eval_lm.py --model q35|sm3 --ids heldout_ids.npy --out <dir> [--lora <fit dir>/lora.pt]
Writes <out>/lm_eval.npz (ids, nll_sum, n_targets). Tokenization and targets exactly as train_lora.py."""
import os, sys, argparse, time, numpy as np, torch
sys.path.insert(0, ((os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/') + 'fits'); import train_lora as T
ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True, choices=['q35', 'sm3']); ap.add_argument('--ids', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--lora'); ap.add_argument('--budget', type=int, default=32768); a = ap.parse_args()
t0 = time.time(); m = T.load_model(a.model); lin = T.decoder_linears(m)
if a.lora:
    st = torch.load(a.lora, map_location='cpu'); lora = T.LoRA(lin, rank=st['rank'], scale=st['scale'], seed=0); lora.load(st)
ids = np.load(a.ids).astype(np.int64); enc = T.tokenize_posts(a.model, ids); bos, eos = T.BOS_EOS[a.model]
W = m.get_output_embeddings().weight; nt = np.array([len(e) + 1 for e in enc]); nll = np.zeros(len(ids))
order = np.argsort(nt, kind='stable'); batches, cur = [], []
for p in order:                       # ascending length: padded size = len(cur+1) * nt[p]
    if cur and (len(cur) + 1) * nt[p] > a.budget: batches.append(cur); cur = []
    cur.append(int(p))
batches.append(cur)
with torch.no_grad():
    for mb in batches:
        Tm = max(nt[p] for p in mb); b = len(mb)
        x = torch.full((b, Tm), eos, dtype=torch.long); y = torch.full((b, Tm), -100, dtype=torch.long)
        for r, p in enumerate(mb):
            v = torch.from_numpy(enc[p]); L = len(v) + 1; x[r, 0] = bos; x[r, 1:L] = v; y[r, :L - 1] = v; y[r, L - 1] = eos
        x, y = x.cuda(), y.cuda(); h = m.model(input_ids=x, use_cache=False).last_hidden_state
        hf, yf = h.reshape(-1, h.shape[-1]), y.reshape(-1); keep = torch.nonzero(yf >= 0).squeeze(1)
        acc = torch.zeros(b, device='cuda', dtype=torch.float64)
        for s in range(0, keep.numel(), 8192):
            kk = keep[s:s + 8192]; z = torch.mm(hf[kk], W.T, out_dtype=torch.float32)
            l = torch.logsumexp(z, 1) - z[torch.arange(kk.numel(), device='cuda'), yf[kk]]
            acc.index_add_(0, kk // Tm, l.double())
        nll[mb] = acc.cpu().numpy()
os.makedirs(a.out, exist_ok=True)
np.savez(os.path.join(a.out, 'lm_eval.npz'), ids=ids, nll_sum=nll, n_targets=nt, lora=str(a.lora))
print('%s posts %d targets %d mean NLL/token %.4f  %.0fs' % (a.model, len(ids), nt.sum(), nll.sum() / nt.sum(), time.time() - t0))
