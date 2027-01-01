"""LoRA fine-tune one model on a set of posts from the base weights, then evaluate all 12,800 benchmark prompts.

Recipe (fixed; see RECIPE below):
  rank-8 LoRA on every nn.Linear inside model.model.layers, scale 2 (alpha 16), y = W x + 2 B (A x).
  A ~ U(+-1/sqrt(d_in)) from a seeded CUDA generator, B = 0. Adapter params fp32, base frozen bf16.
  LoRA matmuls run in bf16 with fp32 accumulation (autocast-style mixed precision); master weights, grads and
  AdamW state are fp32.
  AdamW(betas=(0.9, 0.95), eps=1e-8, wd=0); cosine LR, 5% linear warm-up, peak 6e-4, decaying to 0.
  One pass over the posts in an order shuffled with --seed; steps = ceil(total targets / 32768); the shuffled
  stream is cut into that many contiguous steps (post goes to the step containing its token midpoint).
  Step loss = sum of token NLL over the step's posts / total targets in the step.
  Micro-batches: length-bucketed right-padded batches within a step (padded targets masked). Right padding with
  causal attention / causal recurrences means real tokens never see pads, so no attention mask is passed
  (enables the flash SDPA kernel); padded positions are excluded from the loss.
  Per-layer activation checkpointing (use_reentrant=False) for micro-batches above --ckpt-over padded tokens;
  chunked cross-entropy (fp32 logits) whose input-gradient is computed in the forward pass.

Post tokenization (matches the forecasts): tokenizers.Tokenizer.from_file(model/tokenizer.json),
  encode_special_tokens=True, v = encode(text, add_special_tokens=False).ids; inputs [bos]+v, targets v+[eos].

Eval: for every prompt, logits at the last prompt position (fp32, full vocab); p_flagged = softmax over the 4
  letter tokens (ids 32..35)[marked]; letter_mass = full-vocab softmax mass on the 4 letters.
"""
import argparse, hashlib, json, math, os, socket, sys, time, types
import numpy as np, torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn.attention import sdpa_kernel, SDPBackend

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
DEV = 'cuda'
HOME = os.path.expanduser('~')
IN = ((os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/') + 'inputs/'
BOS_EOS = {'q35': (248044, 248044), 'sm3': (128000, 128012)}
LETTERS = [32, 33, 34, 35]
RECIPE = dict(rank=8, scale=2.0, alpha=16, targets='all nn.Linear in model.model.layers',
              A_init='U(-1/sqrt(d_in), 1/sqrt(d_in)) seeded CUDA generator, drawn in named_modules order', B_init=0,
              adapter_dtype='float32 (bf16 matmuls, fp32 accumulation)', base_dtype='bfloat16 frozen',
              optimizer='AdamW', betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, grad_clip=None,
              lr_peak=6e-4, schedule='cosine to 0, 5% linear warmup (lr_s = peak*(s+1)/W for s<W)',
              tokens_per_step=32768, steps='ceil(total_targets/32768)', epochs=1,
              loss='sum token NLL over step posts / total targets in step', init='base pretrained weights')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ----------------------------------------------------------------------------------------------- model
def load_model(k):
    path = os.path.join(os.environ.get('AS_MODELS', os.path.expanduser('~/models')), k)
    if k == 'q35':   # the checkpoint is Qwen3_5ForConditionalGeneration; use its text decoder, as the forecasts did
        from transformers import Qwen3_5ForCausalLM as cls
    else:
        from transformers import AutoModelForCausalLM as cls
    m = cls.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa')
    m.eval().requires_grad_(False).to(DEV)
    m.config.use_cache = False
    return m


def decoder_linears(m):
    return [(n, mod) for n, mod in m.model.layers.named_modules() if isinstance(mod, nn.Linear)]


class LoRA:
    """Rank-r adapters patched into the forward of each target nn.Linear: y = W x + scale * B (A x).

    Master A, B are fp32 (these are what AdamW updates and what is saved). The forward uses compute-dtype
    (bf16) leaf copies refreshed by sync(); after each micro-batch's backward, flush() adds their grads
    (bf16 GEMM outputs with fp32 accumulation inside the GEMM) into the fp32 master .grad, so accumulation
    across micro-batches is in fp32. Same numerics class as torch.autocast with fp32 params."""

    def __init__(self, linears, rank=8, scale=2.0, seed=0, dtype=torch.bfloat16):
        g = torch.Generator(device=DEV); g.manual_seed(int(seed))
        self.names = [n for n, _ in linears]; self.scale = scale; self.rank = rank; self.on = True
        self.A, self.B = [], []
        for _, mod in linears:
            b = 1.0 / math.sqrt(mod.in_features)
            self.A.append(nn.Parameter(torch.empty((rank, mod.in_features), device=DEV, dtype=torch.float32)
                                       .uniform_(-b, b, generator=g)))
            self.B.append(nn.Parameter(torch.zeros((mod.out_features, rank), device=DEV, dtype=torch.float32)))
        self.dtype = dtype
        self.Ac = [torch.empty_like(a, dtype=dtype).requires_grad_(True) for a in self.A]
        self.Bc = [torch.empty_like(b, dtype=dtype).requires_grad_(True) for b in self.B]
        self.sync()
        for i, (_, mod) in enumerate(linears):
            mod.forward = types.MethodType(self._make_forward(i), mod)

    def _make_forward(self, i):
        lora = self

        def forward(mod, x):
            y = F.linear(x, mod.weight, mod.bias)
            if not lora.on:
                return y
            u = F.linear(x, lora.Ac[i])                                            # (..., r)
            y2 = torch.addmm(y.reshape(-1, y.shape[-1]), u.reshape(-1, u.shape[-1]), lora.Bc[i].t(), alpha=lora.scale)
            return y2.view(y.shape)
        return forward

    @torch.no_grad()
    def sync(self):
        torch._foreach_copy_(self.Ac + self.Bc, self.A + self.B)

    @torch.no_grad()
    def flush(self):
        """Add compute-copy grads into the fp32 master grads and clear them."""
        src = [p for p in self.Ac + self.Bc]
        dst = self.A + self.B
        for d in dst:
            if d.grad is None:
                d.grad = torch.zeros_like(d)
        have = [(d.grad, s.grad) for d, s in zip(dst, src) if s.grad is not None]
        if have:
            torch._foreach_add_([h[0] for h in have], [h[1].float() for h in have])
        for s in src:
            s.grad = None

    def params(self):
        return self.A + self.B

    def state(self):
        return dict(names=self.names, rank=self.rank, scale=self.scale,
                    A=[a.detach().cpu() for a in self.A], B=[b.detach().cpu() for b in self.B])

    def load(self, st):
        assert st['names'] == self.names
        with torch.no_grad():
            for p, q in zip(self.A + self.B, st['A'] + st['B']):
                p.copy_(q.to(DEV))
        self.sync()


def compile_norms(m, mlp=False):
    """torch.compile the RMSNorm modules (and optionally the MLP blocks, LoRA included) inside the decoder layers.
    Same math; only kernel fusion. Returns the number of modules compiled."""
    c = 0
    for name, mod in m.model.layers.named_modules():
        tn = type(mod).__name__
        if tn.endswith('RMSNorm') or tn.endswith('RMSNormGated') or (mlp and tn.endswith('MLP')):
            mod.forward = torch.compile(mod.forward, dynamic=True)
            c += 1
    return c


class LayerCheckpoint:
    """Wrap each decoder layer's forward in torch.utils.checkpoint (non-reentrant) while self.on."""

    def __init__(self, m):
        self.on = False
        for layer in m.model.layers:
            orig = layer.forward

            def fwd(*a, _o=orig, **kw):
                if self.on and torch.is_grad_enabled():
                    return checkpoint(_o, *a, use_reentrant=False, **kw)
                return _o(*a, **kw)
            layer.forward = fwd


class ChunkedNLL(torch.autograd.Function):
    """Sum of next-token NLL with fp32 logits computed in token chunks; dL/dh is computed in the forward
    (the loss is a plain sum, so the backward only rescales it). Positions with y < 0 are ignored."""

    @staticmethod
    def forward(ctx, h, W, y, chunk):
        hf = h.reshape(-1, h.shape[-1]); yf = y.reshape(-1)
        keep = torch.nonzero(yf >= 0).squeeze(1)
        g = torch.zeros_like(hf)
        tot = torch.zeros((), device=h.device, dtype=torch.float32)
        for a in range(0, keep.numel(), chunk):
            kk = keep[a:a + chunk]; yy = yf[kk]; hc = hf[kk]
            z = torch.mm(hc, W.T, out_dtype=torch.float32) if hc.dtype != torch.float32 else hc @ W.T  # (c, V) fp32
            z = torch.log_softmax(z, 1)
            ar = torch.arange(kk.numel(), device=h.device)
            tot -= z[ar, yy].sum()
            p = z.exp_()
            p[ar, yy] -= 1.0
            g[kk] = (torch.mm(p.to(W.dtype), W, out_dtype=torch.float32) if W.dtype != torch.float32 else p @ W).to(g.dtype)
            del z, p
        ctx.save_for_backward(g); ctx.h_shape = h.shape
        return tot

    @staticmethod
    def backward(ctx, go):
        (g,) = ctx.saved_tensors
        return (g * go.to(g.dtype)).view(ctx.h_shape), None, None, None


# ----------------------------------------------------------------------------------------------- data
def tokenize_posts(k, ids):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(os.environ.get('AS_MODELS', os.path.expanduser('~/models')), k, 'tokenizer.json'))
    tok.no_truncation(); tok.no_padding(); tok.encode_special_tokens = True
    texts = json.load(open(IN + 'all.json'))
    enc = [np.asarray(e.ids, dtype=np.int64) for e in
           tok.encode_batch([texts[int(i)] for i in ids], add_special_tokens=False)]
    return enc


def load_prompts(k):
    f = np.load(IN + k + '-full.npz'); items = json.load(open(IN + 'items.json'))
    toks = np.split(f['tokens'].astype(np.int64), np.cumsum(f['lengths'])[:-1])
    names = items['names']
    cat_name = np.repeat(np.array([r[0] for r in items['items']]), 4)
    cat = np.array([names.index(c) for c in cat_name], dtype=np.int64)
    row = np.arange(12800) // 4
    half = np.repeat(np.array(json.load(open(IN + 'qsplit.json'))['half'], dtype=np.int64), 4)
    labels = f['labels'].astype(np.int64); marked = f['marked'].astype(np.int64)
    assert len(toks) == 12800 and list(labels) == LETTERS and len(names) == 16
    assert all(sorted(marked[4 * r:4 * r + 4]) == [0, 1, 2, 3] for r in range(3200))
    return dict(toks=toks, L=f['lengths'].astype(np.int64), marked=marked, flagged_tok=labels[marked],
                cat=cat, cat_name=cat_name, row=row, half=half, names=np.array(names))


# ----------------------------------------------------------------------------------------------- eval
def evaluate(m, k, budget=65536, rows_chunk=1024):
    # Flash/mem-efficient SDPA only: the default cuDNN attention kernel gave sm3 logits that differ between
    # processes (up to ~0.5 logit); flash forward is deterministic, so evals are reproducible bit-for-bit.
    # (Training also uses flash: cuDNN re-plans for every new sequence length, which made training CPU-bound.)
    with torch.no_grad(), sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        return _evaluate(m, k, budget, rows_chunk)


def _evaluate(m, k, budget, rows_chunk):
    P = load_prompts(k); toks, L = P['toks'], P['L']
    bos, eos = BOS_EOS[k]
    W = m.get_output_embeddings().weight
    order = np.argsort(-L, kind='stable'); H = torch.empty((12800, W.shape[1]), device=DEV, dtype=W.dtype)
    j = 0
    while j < len(order):
        T = int(L[order[j]]); ix = order[j:j + max(1, budget // T)]; j += len(ix)
        x = torch.full((len(ix), T), eos, dtype=torch.long)
        for r, p in enumerate(ix):
            x[r, :L[p]] = torch.from_numpy(toks[p])
        x = x.to(DEV, non_blocking=True)
        h = m.model(input_ids=x, use_cache=False).last_hidden_state   # right padding + causal: no mask needed
        H[torch.as_tensor(ix, device=DEV)] = h[torch.arange(len(ix), device=DEV), torch.as_tensor(L[ix] - 1, device=DEV)]
    Wf = W.float(); lid = torch.tensor(LETTERS, device=DEV)
    pf, mass, ll = [], [], []
    mk = torch.as_tensor(P['marked'], device=DEV)
    for a in range(0, 12800, rows_chunk):
        z = H[a:a + rows_chunk].float() @ Wf.T                           # fp32 full-vocab logits
        zl = z[:, lid]
        mass.append(torch.exp(zl - torch.logsumexp(z, 1, keepdim=True)).sum(1))
        pf.append(zl.softmax(1).gather(1, mk[a:a + rows_chunk, None]).squeeze(1))
        ll.append(zl)
    out = dict(p_flagged=torch.cat(pf).double().cpu().numpy(), letter_mass=torch.cat(mass).double().cpu().numpy(),
               letter_logits=torch.cat(ll).cpu().numpy().astype(np.float32),
               category=P['cat'], category_name=P['cat_name'], row=P['row'], half=P['half'],
               marked=P['marked'], flagged_token=P['flagged_tok'], names=P['names'])
    return out


def eval_summary(ev):
    names = list(ev['names']); c = ev['category']; h = ev['half']; p = ev['p_flagged']
    return dict(J_all=[float(p[c == i].mean()) for i in range(16)],
                J_halfB=[float(p[(c == i) & (h == 1)].mean()) for i in range(16)],
                letter_mass_mean=float(ev['letter_mass'].mean()), names=names)


def save_npz_atomic(path, **arrs):
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arrs); os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------- train
def plan_steps(n, seed, tokens_per_step=32768):
    """Shuffle posts with `seed`, cut the stream into S = ceil(total/32768) contiguous steps by token midpoint."""
    rng = np.random.default_rng(int(seed)); order = rng.permutation(len(n))
    total = int(n.sum()); S = int(math.ceil(total / tokens_per_step))
    nn_ = n[order]; mid = np.cumsum(nn_) - nn_ / 2.0
    step_of = np.minimum((mid * S / total).astype(np.int64), S - 1)
    steps = [order[step_of == s] for s in range(S)]
    empty = sum(len(s) == 0 for s in steps)
    return [s for s in steps if len(s)], S, empty


def plan_microbatches(idx, n, budget, overhead):
    """Partition one step's posts (sorted by length desc) into right-padded micro-batches minimising
    padded tokens + overhead per micro-batch, subject to batch*maxlen <= budget (single posts always allowed)."""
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


def microbatch_backward(m, W, ckpt, enc, mb, ntot, k, ckpt_over, chunk, lora=None):
    """Right-padded micro-batch of posts `mb`; backward of (sum NLL)/ntot into the adapter grads. Returns sum NLL."""
    bos, eos = BOS_EOS[k]
    T = max(len(enc[p]) + 1 for p in mb); b = len(mb)
    x = torch.full((b, T), eos, dtype=torch.long); y = torch.full((b, T), -100, dtype=torch.long)
    for r, p in enumerate(mb):
        v = torch.from_numpy(enc[p]); Lp = len(v) + 1
        x[r, 0] = bos; x[r, 1:Lp] = v; y[r, :Lp - 1] = v; y[r, Lp - 1] = eos
    x = x.to(DEV, non_blocking=True); y = y.to(DEV, non_blocking=True)
    ckpt.on = b * T > ckpt_over
    try:
        h = m.model(input_ids=x, use_cache=False).last_hidden_state   # right padding + causal: pads unseen
        ls = ChunkedNLL.apply(h, W, y, chunk)
        (ls / ntot).backward()
    finally:
        ckpt.on = False
    if lora is not None:
        lora.flush()
    return ls.detach()


def lr_at(s, S, peak=6e-4, warm_frac=0.05):
    W = max(1, int(math.ceil(warm_frac * S)))
    if s < W:
        return peak * (s + 1) / W
    return peak * 0.5 * (1.0 + math.cos(math.pi * (s - W) / max(1, S - W)))


def train(m, lora, ckpt, enc, seed, k, budget=16384, ckpt_over=16384, overhead=4096, chunk=4096,
          max_steps=None, log_every=10):
    n = np.array([len(v) + 1 for v in enc], dtype=np.int64)
    steps, S_nominal, n_empty = plan_steps(n, seed)
    S = len(steps)
    params = lora.params()
    opt = torch.optim.AdamW(params, lr=6e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0, foreach=True)
    W = m.get_output_embeddings().weight
    hist = dict(loss=[], lr=[], targets=[], grad_norm=[], microbatches=[], padded=[])
    t0 = time.time(); tok_done = 0; pad_done = 0
    torch.cuda.reset_peak_memory_stats()
    run = S if max_steps is None else min(S, max_steps)
    loss_buf = []
    for s in range(run):
        g = steps[s]; ntot = int(n[g].sum())
        lr = lr_at(s, S)
        for pg in opt.param_groups:
            pg['lr'] = lr
        opt.zero_grad(set_to_none=True)
        assert all(p.grad is None for p in lora.Ac + lora.Bc)
        mbs = plan_microbatches(g, n, budget, overhead)
        step_loss = torch.zeros((), device=DEV)
        padded = 0
        for mb in mbs:
            padded += len(mb) * int(n[mb].max())
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                step_loss += microbatch_backward(m, W, ckpt, enc, mb, ntot, k, ckpt_over, chunk, lora)
        gn = torch.linalg.vector_norm(torch.stack(torch._foreach_norm([p.grad for p in params])))
        opt.step()
        lora.sync()
        sl = float(step_loss) / ntot
        hist['loss'].append(sl); hist['lr'].append(lr); hist['targets'].append(ntot)
        hist['grad_norm'].append(float(gn)); hist['microbatches'].append(len(mbs)); hist['padded'].append(padded)
        tok_done += ntot; pad_done += padded; loss_buf.append(sl)
        if (s + 1) % log_every == 0 or s == run - 1:
            el = time.time() - t0
            log('step %d/%d loss %.4f (last%d %.4f) lr %.2e gnorm %.3f tok/s %.0f pad_eff %.3f peak %.1fGiB' % (
                s + 1, S, sl, len(loss_buf), np.mean(loss_buf), lr, float(gn), tok_done / el, tok_done / pad_done,
                torch.cuda.max_memory_allocated() / 2 ** 30))
            loss_buf = []
    torch.cuda.synchronize()
    wall = time.time() - t0
    L10 = [[min(i + 10, run), float(np.mean(hist['loss'][i:i + 10]))] for i in range(0, run, 10)]
    return dict(steps=S, steps_run=run, steps_nominal=S_nominal, empty_steps_dropped=n_empty,
                posts=len(enc), targets=int(n.sum()), targets_run=tok_done, padded_tokens=pad_done,
                pad_efficiency=tok_done / max(1, pad_done), train_wall_s=wall, train_tok_per_s=tok_done / wall,
                peak_mem_gib=torch.cuda.max_memory_allocated() / 2 ** 30, loss_every10=L10, history=hist,
                microbatch=dict(budget=budget, ckpt_over=ckpt_over, overhead=overhead, ce_chunk=chunk))


# ----------------------------------------------------------------------------------------------- main
def code_hash():
    return hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['q35', 'sm3'])
    ap.add_argument('--ids', help='.npy of post ids (indices into all.json)')
    ap.add_argument('--out', required=True, help='output directory')
    ap.add_argument('--fit-id', default=None)
    ap.add_argument('--seed', type=int, default=0, help='shuffle order and A-init seed')
    ap.add_argument('--eval-only', action='store_true', help='evaluate the base model (no adapter)')
    ap.add_argument('--zero-adapter', action='store_true', help='with --eval-only: attach a B=0 adapter')
    ap.add_argument('--no-eval', action='store_true')
    ap.add_argument('--max-steps', type=int, default=None, help='benchmark only: stop early (no eval, no outputs)')
    ap.add_argument('--budget', type=int, default=16384, help='padded tokens per micro-batch')
    ap.add_argument('--ckpt-over', type=int, default=16384, help='checkpoint layers when padded tokens exceed this')
    ap.add_argument('--overhead', type=int, default=4096, help='micro-batch planning: fixed cost per micro-batch in tokens')
    ap.add_argument('--compile-norms', action='store_true', help='torch.compile RMSNorms (off: no net gain measured)')
    ap.add_argument('--ce-chunk', type=int, default=4096)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    m = load_model(a.model); lin = decoder_linears(m)
    log('model', a.model, 'linears', len(lin), 'gpu', os.environ.get('CUDA_VISIBLE_DEVICES'), torch.cuda.get_device_name())
    info = dict(fit_id=a.fit_id or os.path.basename(a.out.rstrip('/')), model=a.model, ids=a.ids, seed=a.seed,
                recipe=RECIPE, code_sha=code_hash(), host=socket.gethostname(),
                gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), torch=torch.__version__,
                transformers=__import__('transformers').__version__, n_linears=len(lin))
    if a.eval_only:
        if a.zero_adapter:
            lora = LoRA(lin, seed=a.seed); info['adapter'] = 'zero-B'
        else:
            info['adapter'] = None
        t = time.time(); ev = evaluate(m, a.model); info['eval_wall_s'] = time.time() - t
        info['eval_summary'] = eval_summary(ev); info['wall_s'] = time.time() - t_start
        json.dump(info, open(os.path.join(a.out, 'train.json'), 'w'), indent=1)
        save_npz_atomic(os.path.join(a.out, 'eval.npz'), **ev)
        log('eval done %.1fs' % info['eval_wall_s'], 'J', np.round(info['eval_summary']['J_all'], 4).tolist())
        return
    ids = np.sort(np.load(os.path.expanduser(a.ids)).astype(np.int64))   # order in the file doesn't matter
    assert ids.ndim == 1 and len(np.unique(ids)) == len(ids), 'ids must be unique'
    info['n_posts'] = int(len(ids))
    lora = LoRA(lin, seed=a.seed); ckpt = LayerCheckpoint(m)
    if a.compile_norms:
        info['compiled_modules'] = compile_norms(m)
    t = time.time(); enc = tokenize_posts(a.model, ids); info['tokenize_s'] = time.time() - t
    # tokenization must match the forecasts: compare n with the study's per-post target counts
    w = np.load(IN + 'warm16_%s_scores.npz' % a.model); d = dict(zip(w['ids'].tolist(), w['lengths'].tolist()))
    known = [(d[int(i)], len(v) + 1) for i, v in zip(ids, enc) if int(i) in d]
    bad = sum(x != y for x, y in known)
    info['n_check'] = dict(checked=len(known), mismatched=bad)
    assert bad == 0, 'target counts differ from the study tokenization for %d posts' % bad
    log('posts', len(ids), 'targets', sum(len(v) + 1 for v in enc), 'tokenized %.1fs' % info['tokenize_s'])
    tr = train(m, lora, ckpt, enc, a.seed, a.model, budget=a.budget, ckpt_over=a.ckpt_over,
               overhead=a.overhead, chunk=a.ce_chunk, max_steps=a.max_steps)
    info.update(tr)
    if a.max_steps is not None:
        info['wall_s'] = time.time() - t_start
        json.dump(info, open(os.path.join(a.out, 'bench.json'), 'w'), indent=1)
        log('bench done', 'tok/s %.0f' % tr['train_tok_per_s'], 'peak %.1fGiB' % tr['peak_mem_gib'])
        return
    torch.save(lora.state(), os.path.join(a.out, 'lora.pt'))
    if not a.no_eval:
        t = time.time(); ev = evaluate(m, a.model); info['eval_wall_s'] = time.time() - t
        info['eval_summary'] = eval_summary(ev)
    info['wall_s'] = time.time() - t_start
    json.dump(info, open(os.path.join(a.out, 'train.json'), 'w'), indent=1)
    if not a.no_eval:
        save_npz_atomic(os.path.join(a.out, 'eval.npz'), **ev)   # written last: its existence marks completion
    log('done', info['fit_id'], 'train %.0fs eval %.0fs total %.0fs' % (
        tr['train_wall_s'], info.get('eval_wall_s', 0), info['wall_s']))


if __name__ == '__main__':
    main()
