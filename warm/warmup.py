"""Warm-up of the warm gradient forecaster: a short Adam run of a fresh LoRA from the base weights on a warm set.

usage: warmup.py --model q35|sm3 (--warm-ids ids.npy | --warm-json texts.json [--warm-rows rows.npy]) --out state.pt
                 [--seed 0] [--steps 64] [--passes 1] [--lr 5e-5] [--rank 8] [--scale 2] [--a-seed 23041] [--data-seed 8101]

Default recipe = GPT's (core81/train81): rank 8, scale 2, A from torch.cuda.manual_seed_all(23041), B = 0, Adam
(b1 .9, b2 .95, eps 1e-8, bias-corrected, no weight decay), constant lr 5e-5, 64 steps over one pass of the warm
posts, step loss = sum token NLL / step targets. --seed j shifts both seeds: A seed 23041+j, data seed 8101+j.
Posts with more than 65,536 targets are dropped (GPT's eligibility rule). Saves theta_w (A, B), Adam m and v, the
recipe and the sha256 of the warm ids.
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wcommon import *


def plan_steps(n, steps, passes, seed):
    """`passes` independent shuffles of the posts, concatenated, cut into `steps` contiguous steps of ~equal targets
    (a post goes to the step containing its token midpoint; same rule as train_lora.plan_steps)."""
    rng = np.random.default_rng(int(seed))
    order = np.concatenate([rng.permutation(len(n)) for _ in range(passes)])
    nn_ = n[order]; total = int(nn_.sum())
    mid = np.cumsum(nn_) - nn_ / 2.0
    step_of = np.minimum((mid * steps / total).astype(np.int64), steps - 1)
    out = [order[step_of == s] for s in range(steps)]
    assert all(len(s) for s in out), 'empty step'
    return out


def plan_microbatches(idx, n, budget, overhead):
    """train_lora.plan_microbatches: length-desc posts into right-padded micro-batches (batch*maxlen <= budget)."""
    idx = idx[np.argsort(-n[idx], kind='stable')]; L = n[idx]; N = len(idx)
    best = np.full(N + 1, np.inf); best[0] = 0; arg = np.zeros(N + 1, dtype=np.int64)
    for i in range(1, N + 1):
        for j in range(i - 1, -1, -1):
            size = i - j
            if size > 1 and size * L[j] > budget:
                break
            c = best[j] + size * L[j] + overhead
            if c < best[i]:
                best[i] = c; arg[i] = j
    mbs = []; i = N
    while i > 0:
        mbs.append(idx[arg[i]:i]); i = arg[i]
    return mbs[::-1]


@torch.no_grad()
def adam_update(params, m1, v, t, lr):
    """Exactly core81.Net.update: m = lerp(m, g, 1-b1); v = b2 v + (1-b2) g^2;
    p -= lr/(1-b1^t) * m / (sqrt(v)/sqrt(1-b2^t) + eps)."""
    grads = [p.grad for p in params]
    torch._foreach_lerp_(m1, grads, 1 - B1)
    torch._foreach_mul_(v, B2)
    torch._foreach_addcmul_(v, grads, grads, value=1 - B2)
    den = torch._foreach_sqrt(v)
    torch._foreach_div_(den, math.sqrt(1 - B2 ** t))
    torch._foreach_add_(den, EPS)
    torch._foreach_addcdiv_(params, m1, den, value=-lr / (1 - B1 ** t))
    for p in params:
        p.grad = None


def load_warm_posts(k, warm_ids=None, warm_json=None, warm_rows=None):
    if warm_ids is not None:
        ids = np.load(os.path.expanduser(warm_ids)).astype(np.int64)
        assert ids.ndim == 1 and len(np.unique(ids)) == len(ids)
        ids = np.sort(ids)
        texts = corpus_texts(ids); src = dict(kind='corpus', path=os.path.abspath(os.path.expanduser(warm_ids)))
    else:
        allt = json.load(open(os.path.expanduser(warm_json)))
        ids = np.arange(len(allt)) if warm_rows is None else np.sort(np.load(os.path.expanduser(warm_rows)).astype(np.int64))
        texts = [allt[int(i)] for i in ids]
        src = dict(kind='json', path=os.path.abspath(os.path.expanduser(warm_json)), json_sha256=sha_file(os.path.expanduser(warm_json)))
    enc = tokenize(k, texts)
    n = np.array([len(v) + 1 for v in enc], dtype=np.int64)
    keep = n <= MAX_TARGETS
    src.update(given=int(len(ids)), dropped_overlength=ids[~keep].tolist(), ids_sha256=ids_hash(ids[keep]),
               ids=ids[keep].tolist())
    return [e for e, kk in zip(enc, keep) if kk], ids[keep], src


def warmup(m, lin, ckpt, k, enc, steps=64, passes=1, lr=5e-5, rank=8, scale=2.0, a_seed=23041, data_seed=8101,
           budget=16384, ckpt_over=16384, overhead=4096, chunk=4096, log_every=8, snap_steps=(), on_snap=None):
    lora = LoRA(lin, rank=rank, scale=scale, seed=a_seed)
    n = np.array([len(v) + 1 for v in enc], dtype=np.int64)
    plan = plan_steps(n, steps, passes, data_seed)
    params = lora.params()
    m1 = [torch.zeros_like(p) for p in params]; v = [torch.zeros_like(p) for p in params]
    W = m.get_output_embeddings().weight
    lora.set_train(True)
    stats = []; t0 = time.time(); done = 0
    for s, g in enumerate(plan):
        ts = time.time(); ntot = int(n[g].sum()); loss = torch.zeros((), device=DEV, dtype=torch.float64)
        mbs = plan_microbatches(g, n, budget, overhead)
        for mb in mbs:
            x, y = padded_batch(enc, mb, k)
            ckpt.on = x.numel() > ckpt_over
            try:
                with sdpa_kernel(FLASH):
                    h = m.model(input_ids=x, use_cache=False).last_hidden_state
                    ls = ChunkedNLL.apply(h, W, y, chunk)
                    (ls / ntot).backward()
            finally:
                ckpt.on = False
            lora.flush(); loss += ls.detach()
        assert all(torch.isfinite(p.grad).all() for p in params)
        gn = float(torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in params]))))
        adam_update(params, m1, v, s + 1, lr)
        lora.sync()
        mean = float(loss) / ntot; assert math.isfinite(mean)
        done += ntot
        stats.append(dict(step=s + 1, posts=int(len(g)), targets=ntot, microbatches=len(mbs), nll=mean, grad_norm=gn,
                          sec=time.time() - ts))
        if s + 1 in snap_steps and on_snap is not None:
            on_snap(s + 1, lora, m1, v, list(stats), done / (time.time() - t0))
        if (s + 1) % log_every == 0 or s in (0, len(plan) - 1):
            log('step %d/%d loss %.4f gnorm %.4f tok/s %.0f peak %.1fGiB' % (
                s + 1, len(plan), mean, gn, done / (time.time() - t0), torch.cuda.max_memory_allocated() / 2 ** 30))
    lora.set_train(False)
    for p in params:
        assert torch.isfinite(p).all()
    return lora, m1, v, stats, done / (time.time() - t0)


def state_dict(k, lora, m1, v, stats, recipe, src, tps):
    st = dict(model=k, names=lora.names, rank=lora.rank, scale=lora.scale,
              A=[a.detach().cpu() for a in lora.A], B=[b.detach().cpu() for b in lora.B],
              m=[x.cpu() for x in m1], v=[x.cpu() for x in v], t=len(stats), recipe=recipe, warm=src, train=stats,
              train_tok_per_s=tps, code=code_hashes(), torch=torch.__version__,
              transformers=__import__('transformers').__version__, created=time.strftime('%FT%TZ', time.gmtime()))
    h = hashlib.sha256()
    for x in st['A'] + st['B'] + st['v']:
        h.update(x.numpy().tobytes())
    h.update(json.dumps(recipe, sort_keys=True).encode()); h.update(src['ids_sha256'].encode())
    st['hash'] = h.hexdigest()
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['q35', 'sm3'])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--warm-ids', help='.npy of corpus indices (into inputs/all.json)')
    g.add_argument('--warm-json', help='JSON list of post texts')
    ap.add_argument('--warm-rows', help='with --warm-json: .npy of row indices to use')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0, help='A seed = a-seed + seed, data seed = data-seed + seed')
    ap.add_argument('--steps', type=int, default=64)
    ap.add_argument('--passes', type=int, default=1)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--scale', type=float, default=2.0)
    ap.add_argument('--a-seed', type=int, default=23041)
    ap.add_argument('--data-seed', type=int, default=8101)
    ap.add_argument('--budget', type=int, default=16384)
    ap.add_argument('--warm-hash', default=None, help='assert the warm ids sha256 starts with this')
    a = ap.parse_args()
    t = time.time()
    m = load_model(a.model); lin = decoder_linears(m, a.model); ckpt = LayerCheckpoint(m)
    enc, ids, src = load_warm_posts(a.model, a.warm_ids, a.warm_json, a.warm_rows)
    if a.warm_hash:
        assert src['ids_sha256'].startswith(a.warm_hash), ('warm ids hash', src['ids_sha256'][:16])
    log('model', a.model, 'warm posts', len(enc), 'targets', sum(len(e) + 1 for e in enc), 'dropped', src['dropped_overlength'])
    recipe = dict(rank=a.rank, scale=a.scale, a_seed=a.a_seed + a.seed, data_seed=a.data_seed + a.seed, steps=a.steps,
                  passes=a.passes, lr=a.lr, betas=[B1, B2], eps=EPS, weight_decay=0.0, schedule='constant',
                  loss='sum token NLL / step targets', budget=a.budget, max_targets=MAX_TARGETS)
    lora, m1, v, stats, tps = warmup(m, lin, ckpt, a.model, enc, steps=a.steps, passes=a.passes, lr=a.lr, rank=a.rank,
                                     scale=a.scale, a_seed=a.a_seed + a.seed, data_seed=a.data_seed + a.seed,
                                     budget=a.budget)
    st = state_dict(a.model, lora, m1, v, stats, recipe, src, tps)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    atomic_torch_save(st, a.out)
    log('saved', a.out, 'hash', st['hash'][:16], 'train tok/s %.0f' % tps, 'wall %.0fs' % (time.time() - t))


if __name__ == '__main__':
    main()
