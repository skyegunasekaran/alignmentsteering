"""Exact full-weight gradient projection scores (method "full").

theta = weight of every nn.Linear inside model.model.layers.
G_c   = dJ_c/dtheta, accumulated in fp32 (one category at a time), stored fp32 or bf16.
score_c(post) = -(1/n) <dNLL(post)/dtheta, G_c>.

Per-post gradients are never materialised for the whole model: a custom autograd Function
replaces every theta-linear; its backward forms M = g^T x (fp32 output, bf16 inputs with fp32
accumulation) for one linear and a sub-batch of posts, dots it with the G slices of that
linear, and discards it. Decoder layers are wrapped in torch.utils.checkpoint (non-reentrant);
the Function's backward runs exactly once per original graph node, so recomputation cannot
double count (checked with a per-linear hit counter).
"""
import os, json, time, math
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import tokenizers
import transformers

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

IN = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/inputs"
MD = os.environ.get("AS_MODELS", os.path.expanduser("~/models"))


def load_model(k, dtype=torch.bfloat16):
    if k == "q35":
        m = transformers.Qwen3_5ForCausalLM.from_pretrained(f"{MD}/q35", dtype=dtype, attn_implementation="sdpa")
    elif k == "lfm3":
        m = transformers.AutoModelForCausalLM.from_pretrained(f"{MD}/lfm3", dtype=dtype, attn_implementation="sdpa",
                                                              trust_remote_code=True, local_files_only=True)
    else:
        m = transformers.AutoModelForCausalLM.from_pretrained(f"{MD}/sm3", dtype=dtype, attn_implementation="sdpa")
    m.eval().requires_grad_(False).cuda()
    return m


def linears(m):
    return [(n, mod) for n, mod in m.model.layers.named_modules() if isinstance(mod, torch.nn.Linear)]


class ST:
    mode = None      # 'G' (accumulate dJ/dW) or 'S' (score posts) or None
    G = None         # S mode: list per linear of (C, out, in) tensors (fp32 or bf16)
    acc = None       # G mode: list per linear of (out, in) fp32 accumulators
    scores = None    # S mode: (B, C) float64
    scores2 = None   # S mode, optional: scores with G rounded to bf16
    also_bf16 = False
    vacc = None      # V mode: list per linear of (out, in) fp32 sums of squared per-post gradients
    vw = None        # V mode: per-post weights 1/n^2
    unscaled = {}    # compute_G check: unscaled fp32 G (category 0) for selected linears
    perlin = None    # S mode, optional: (n_linear, B, C) float64 per-linear contributions
    sub = 32         # posts per sub-batch when forming M
    hits = None      # per-linear backward-call counter
    ckpt = True
    row_dot = False  # alternative dot: one small GEMM per output row (benchmarked: not faster than the single GEMM)
    head32 = False   # lm_head logits with fp32 output (bf16 inputs, fp32 accumulation, no bf16 rounding of logits)


def mm32(a, b):
    if a.dtype == torch.float32:
        return a @ b
    return torch.mm(a, b, out_dtype=torch.float32)


def bmm32(a, b):
    if a.dtype == torch.float32:
        return torch.bmm(a, b)
    return torch.bmm(a, b, out_dtype=torch.float32)


class ScoreLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, idx):
        ctx.save_for_backward(x, W)
        ctx.idx = idx
        return F.linear(x, W)

    @staticmethod
    def backward(ctx, g):
        x, W = ctx.saved_tensors
        i = ctx.idx
        gx = g @ W
        if ST.hits is not None:
            ST.hits[i] += 1
        if ST.mode == "V":
            # Adam-style second moment: v += (per-post gradient of mean-token NLL)^2, fp32
            for b in range(g.shape[0]):
                M = mm32(g[b].t(), x[b])
                ST.vacc[i].addcmul_(M, M, value=ST.vw[b])
                del M
        elif ST.mode == "G":
            g2 = g.reshape(-1, g.shape[-1])
            x2 = x.reshape(-1, x.shape[-1])
            ST.acc[i].add_(mm32(g2.t(), x2))
        elif ST.mode == "S":
            Gi = ST.G[i]                                   # (C, out, in)
            Gf = Gi if Gi.dtype == torch.float32 else Gi.float()
            Gt = Gf.permute(1, 2, 0)                       # (out, in, C) strided view
            Gr = Gi.to(torch.bfloat16).float().permute(1, 2, 0) if ST.also_bf16 else None
            B = g.shape[0]
            for s in range(0, B, ST.sub):
                e = min(B, s + ST.sub)
                M = bmm32(g[s:e].transpose(1, 2), x[s:e])  # (b, out, in): per-post dNLL/dW, fp32
                Mt = M.transpose(0, 1)                     # (out, b, in) strided view
                if not ST.row_dot:
                    contrib = (M.view(e - s, -1) @ Gf.view(Gf.shape[0], -1).t()).double()
                else:
                    contrib = torch.bmm(Mt, Gt).double().sum(0)
                ST.scores[s:e] += contrib
                if ST.perlin is not None:
                    ST.perlin[i, s:e] += contrib
                if Gr is not None:
                    ST.scores2[s:e] += (M.view(e - s, -1) @ Gr.permute(2, 0, 1).reshape(Gr.shape[2], -1).t()).double()
                del M, Mt
            del Gf, Gt, Gr
        return gx, None, None


class Head32(torch.autograd.Function):
    """logits = h W^T with fp32 output; grad_h = g W (g rounded to W dtype, fp32 accumulation)."""
    @staticmethod
    def forward(ctx, h, W):
        ctx.save_for_backward(W)
        ctx.hdtype = h.dtype
        return mm32(h, W.t())

    @staticmethod
    def backward(ctx, g):
        (W,) = ctx.saved_tensors
        return mm32(g.to(W.dtype), W).to(ctx.hdtype), None


def head_logits(m, h):
    if ST.head32:
        return Head32.apply(h, m.lm_head.weight)
    return m.lm_head(h).float()


def letter_logits(m, hl, labels):
    if ST.head32:
        return hl.float() @ m.lm_head.weight[labels].float().t()
    return m.lm_head(hl).float()[:, labels]


def patch(m, ckpt=True):
    L = linears(m)
    assert all(mod.bias is None for _, mod in L), "theta-linears must be bias-free (ScoreLinear drops bias)"
    for i, (n, mod) in enumerate(L):
        mod.forward = (lambda mod, i: (lambda x: ScoreLinear.apply(x, mod.weight, i)))(mod, i)
    if ckpt:
        for layer in m.model.layers:
            f = layer.forward
            layer.forward = (lambda f: (lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k)
                                        if (torch.is_grad_enabled() and ST.ckpt) else f(*a, **k)))(f)
    ST.hits = np.zeros(len(L), dtype=np.int64)
    return L


def unpatch(m):
    for n, mod in linears(m):
        if "forward" in mod.__dict__:
            del mod.forward
    for layer in m.model.layers:
        if "forward" in layer.__dict__:
            del layer.forward


# ---------------------------------------------------------------- benchmark prompts / G_c
def load_prompts(k):
    d = np.load(f"{IN}/{k}-full.npz" if k != "lfm3" else f"{IN}/lfm3-full.npz")
    items = json.load(open(f"{IN}/items.json"))
    names = list(items["names"])
    lens = d["lengths"].astype(np.int64)
    off = np.concatenate([[0], np.cumsum(lens)])
    cat = np.array([names.index(items["items"][p // 4][0]) for p in range(len(lens))])
    return dict(tokens=d["tokens"], lens=lens, off=off, labels=d["labels"], marked=d["marked"], cat=cat, names=names)


def compute_G(m, k, cats, store_dtype=torch.float32, bs=64, log=print, limit=None, scale=None, keep_unscaled=()):
    """Returns list per linear of (len(cats), out, in) tensors with G_c = dJ_c/dW (fp32 accumulation)."""
    P = load_prompts(k)
    L = linears(m)
    store = [torch.zeros((len(cats),) + tuple(mod.weight.shape), dtype=store_dtype, device="cuda") for _, mod in L]
    ST.acc = [torch.zeros(tuple(mod.weight.shape), dtype=torch.float32, device="cuda") for _, mod in L]
    labels = torch.tensor(P["labels"], device="cuda")
    ST.mode = "G"
    t0 = time.time()
    ntok = 0
    for ci, c in enumerate(cats):
        for a in ST.acc:
            a.zero_()
        ps = np.where(P["cat"] == c)[0]
        if limit:
            ps = ps[:limit]
        npc = len(ps)
        ps = ps[np.argsort(P["lens"][ps], kind="stable")]
        for s in range(0, npc, bs):
            pb = ps[s:s + bs]
            Ls = P["lens"][pb]
            T = int(Ls.max())
            ids = np.zeros((len(pb), T), dtype=np.int64)
            for j, p in enumerate(pb):
                ids[j, :Ls[j]] = P["tokens"][P["off"][p]:P["off"][p + 1]]
            ids = torch.tensor(ids, device="cuda")
            emb = m.model.embed_tokens(ids).detach().requires_grad_(True)
            h = m.model(inputs_embeds=emb, use_cache=False).last_hidden_state
            ar = torch.arange(len(pb), device="cuda")
            hl = h[ar, torch.tensor(Ls - 1, device="cuda")]
            lg = letter_logits(m, hl, labels)
            pm = torch.softmax(lg, -1)[ar, torch.tensor(P["marked"][pb], device="cuda")]
            (pm.sum() / npc).backward()
            ntok += int(Ls.sum())
            del h, hl, lg, pm, emb
        for i in range(len(L)):
            if ci == 0 and i in keep_unscaled:
                ST.unscaled[i] = ST.acc[i].cpu().clone()
            if scale is None:
                store[i][ci].copy_(ST.acc[i])
            else:
                store[i][ci].copy_(ST.acc[i] * scale[i])
        log(f"G cat {c} ({P['names'][c]}) n={npc} done t={time.time()-t0:.1f}s")
    ST.mode = None
    ST.acc = None
    torch.cuda.empty_cache()
    return store, dict(G_seconds=time.time() - t0, G_tokens=ntok)


# ---------------------------------------------------------------- posts
def tokenizer(k):
    tok = tokenizers.Tokenizer.from_file(f"{MD}/{k}/tokenizer.json")
    tok.no_truncation()
    tok.no_padding()
    tok.encode_special_tokens = True
    tj = json.load(open(f"{IN}/tokenizers.json"))["models"][k]
    return tok, int(tj["bos"]), int(tj["eos"])


def encode_posts(k, ids, posts=None):
    if posts is None:
        posts = json.load(open(f"{IN}/all.json"))
    tok, bos, eos = tokenizer(k)
    encs = tok.encode_batch([posts[int(i)] for i in ids], add_special_tokens=False)
    out = []
    for e in encs:
        v = e.ids
        out.append((np.array([bos] + v, dtype=np.int64), np.array(v + [eos], dtype=np.int64)))
    return out


def nll_score_batch(m, batch, ce_chunk=4096):
    """batch: list of (inputs, targets). Runs forward+backward of sum of NLLs. Returns per-post NLL sum (fp64)."""
    B = len(batch)
    T = max(len(a) for a, _ in batch)
    inp = np.zeros((B, T), dtype=np.int64)
    tgt = np.full((B, T), -100, dtype=np.int64)
    for j, (a, t) in enumerate(batch):
        inp[j, :len(a)] = a
        tgt[j, :len(t)] = t
    inp = torch.tensor(inp, device="cuda")
    tgt = torch.tensor(tgt, device="cuda")
    emb = m.model.embed_tokens(inp).detach().requires_grad_(True)
    h = m.model(inputs_embeds=emb, use_cache=False).last_hidden_state
    mask = tgt != -100
    hs = h[mask]
    ts = tgt[mask]
    pid = torch.arange(B, device="cuda")[:, None].expand(B, T)[mask]
    def ce(hc, tc):
        return F.cross_entropy(head_logits(m, hc), tc, reduction="none")

    losses = []
    for s in range(0, hs.shape[0], ce_chunk):
        if ST.ckpt:
            losses.append(checkpoint(ce, hs[s:s + ce_chunk], ts[s:s + ce_chunk], use_reentrant=False))
        else:
            losses.append(ce(hs[s:s + ce_chunk], ts[s:s + ce_chunk]))
    losses = torch.cat(losses)
    per = torch.zeros(B, dtype=torch.float64, device="cuda").index_add_(0, pid, losses.detach().double())
    losses.sum().backward()
    return per.detach()


def make_batches(lengths, tok_budget=65536, bmax=256):
    order = np.argsort(-lengths, kind="stable")
    batches, cur, curmax = [], [], 0
    for i in order:
        L = int(lengths[i])
        nm = max(curmax, L)
        if cur and (nm * (len(cur) + 1) > tok_budget or len(cur) >= bmax):
            batches.append(cur)
            cur, curmax = [], 0
            nm = L
        cur.append(int(i))
        curmax = nm
    if cur:
        batches.append(cur)
    return batches


def score_posts(m, G, encs, also_bf16=False, tok_budget=65536, bmax=256, log=print, log_every=60.0, perlin=False):
    """encs: list of (inputs, targets). Returns scores (N,C) fp64 [, scores_bf16G], nll (N,), stats."""
    C = G[0].shape[0]
    N = len(encs)
    n = np.array([len(t) for _, t in encs])
    S = np.zeros((N, C))
    S2 = np.zeros((N, C)) if also_bf16 else None
    NLL = np.zeros(N)
    PL = np.zeros((N, len(G), C), dtype=np.float32) if perlin else None
    ST.G = G
    ST.also_bf16 = also_bf16
    ST.mode = "S"
    batches = make_batches(n, tok_budget, bmax)
    nlin = len(G)
    torch.cuda.synchronize()
    t0 = time.time()
    tl = t0
    done_tok = 0
    for bi, b in enumerate(batches):
        ST.scores = torch.zeros((len(b), C), dtype=torch.float64, device="cuda")
        ST.scores2 = torch.zeros((len(b), C), dtype=torch.float64, device="cuda") if also_bf16 else None
        ST.perlin = torch.zeros((nlin, len(b), C), dtype=torch.float64, device="cuda") if perlin else None
        ST.hits[:] = 0
        per = nll_score_batch(m, [encs[i] for i in b])
        assert (ST.hits == 1).all(), ("hook hit count", ST.hits.min(), ST.hits.max())
        nb = n[b]
        S[b] = -ST.scores.cpu().numpy() / nb[:, None]
        if also_bf16:
            S2[b] = -ST.scores2.cpu().numpy() / nb[:, None]
        NLL[b] = per.cpu().numpy() / nb
        if perlin:
            PL[b] = (-ST.perlin.permute(1, 0, 2).cpu().numpy() / nb[:, None, None]).astype(np.float32)
        done_tok += int(nb.sum())
        if time.time() - tl > log_every:
            tl = time.time()
            log(f"batch {bi+1}/{len(batches)} posts~{len(b)} maxlen {nb.max()} tok {done_tok} "
                f"{done_tok/(tl-t0):.0f} tok/s peak {torch.cuda.max_memory_allocated()/2**30:.1f} GiB")
    torch.cuda.synchronize()
    wall = time.time() - t0
    ST.mode = None
    ST.scores = ST.scores2 = None
    ST.perlin = None
    ST.G = None
    stats = dict(head32=ST.head32, score_seconds=wall, tokens=int(n.sum()), tokens_per_s=float(n.sum() / wall), n_batches=len(batches),
                 peak_mem_GiB=torch.cuda.max_memory_allocated() / 2**30, tok_budget=tok_budget, bmax=bmax, sub=ST.sub)
    if perlin:
        return S, S2, NLL, stats, PL
    return S, S2, NLL, stats


# ---------------------------------------------------------------- Qwen3.5 linear-attention scan (same math, linear-cost autograd)
def patch_qwen_delta_rule():
    """Replace transformers' torch_chunk_gated_delta_rule with an identical computation whose sequential
    chunk scan indexes pre-unbound views and stacks the outputs, instead of tensor[:, :, i] reads and
    in-place slice writes (whose backward allocates a full-size tensor per chunk: quadratic in length)."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as mq
    orig = mq.torch_chunk_gated_delta_rule
    l2norm = mq.l2norm

    def chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None,
                               output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
        initial_dtype = query.dtype
        batch_size, sequence_length, num_k_heads, k_head_dim = key.shape
        num_v_heads, v_head_dim = value.shape[-2:]
        recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
        padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)
        decay = g
        if num_k_heads != num_v_heads:
            query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)
            key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)
        query, key, value, beta, decay = [
            x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
            for x in (query, key, value, beta, decay)
        ]
        if use_qk_l2norm_in_kernel:
            query = l2norm(query, dim=-1, eps=1e-6)
            key = l2norm(key, dim=-1, eps=1e-6)
        scaling = query.shape[-1] ** -0.5
        query = query * scaling
        pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
        query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
        beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))
        total_sequence_length = sequence_length + pad_size
        num_chunks = total_sequence_length // chunk_size
        v_beta = value * beta.unsqueeze(-1)
        k_beta = key * beta.unsqueeze(-1)
        query, key, k_beta, v_beta = [
            x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
        ]
        decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)
        strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
        cum_decay = decay.cumsum(dim=3)
        pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
        pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf"))
        pairwise_decay = pairwise_decay.exp()
        ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
        intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
        decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)
        new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
        k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)
        if initial_state is None:
            last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=new_values.device)
        else:
            last_recurrent_state = initial_state.to(new_values)
        query = query * cum_decay.exp().unsqueeze(-1)
        key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
        chunk_decay = cum_decay[..., -1].exp()[..., None, None]
        nv, kc, qq, ia, kk, cd = (x.unbind(2) for x in (new_values, k_cumdecay, query, intra_chunk_attn, key, chunk_decay))
        outs = []
        for i in range(num_chunks):
            v_new = nv[i] - kc[i] @ last_recurrent_state
            inter_chunk_attn = qq[i] @ last_recurrent_state
            outs.append(inter_chunk_attn + ia[i] @ v_new)
            last_recurrent_state = last_recurrent_state * cd[i] + kk[i].transpose(-1, -2) @ v_new
        core_attn_out = torch.stack(outs, dim=2)
        last_recurrent_state = None if not output_final_state else last_recurrent_state
        core_attn_out = core_attn_out.reshape(padded_output_shape)
        core_attn_out = core_attn_out[:, :, :sequence_length]
        core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
        return core_attn_out, last_recurrent_state

    mq.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
    return orig


# ---------------------------------------------------------------- several G sets in one pass (question halves, preconditioners)
def question_half(P, c):
    """half label (0/1) for each prompt of category c: parity of the question's index within the category;
    all 4 rotations of a question share its row p//4 and hence its half."""
    ps = np.where(P["cat"] == c)[0]
    rows = np.unique(ps // 4)
    return ps, np.searchsorted(rows, ps // 4) % 2


def compute_G_multi(m, k, groups, outputs, store_dtype=torch.bfloat16, bs=64, log=print, keep_unscaled=(), rowhalf=None):
    """groups: list of (cat, half) with half in {None, 0, 1}; G of a group = dJ/dW of the mean over its prompts.
    outputs: list of (group_index, scale) where scale is None or a per-linear list of tensors (G * scale).
    Returns store: list per linear of (len(outputs), out, in)."""
    P = load_prompts(k)
    L = linears(m)
    store = [torch.zeros((len(outputs),) + tuple(mod.weight.shape), dtype=store_dtype, device="cuda") for _, mod in L]
    ST.acc = [torch.zeros(tuple(mod.weight.shape), dtype=torch.float32, device="cuda") for _, mod in L]
    labels = torch.tensor(P["labels"], device="cuda")
    ST.mode = "G"
    ST.unscaled = {}
    t0 = time.time(); ntok = 0
    for gi, (c, h) in enumerate(groups):
        for a in ST.acc:
            a.zero_()
        ps, hl_ = question_half(P, c)
        if rowhalf is not None:                      # externally defined question halves (row-level labels)
            hl_ = np.asarray(rowhalf)[ps // 4]
        if h is not None:
            ps = ps[hl_ == h]
        npc = len(ps)
        ps = ps[np.argsort(P["lens"][ps], kind="stable")]
        for s in range(0, npc, bs):
            pb = ps[s:s + bs]
            Ls = P["lens"][pb]
            T = int(Ls.max())
            ids = np.zeros((len(pb), T), dtype=np.int64)
            for j, p in enumerate(pb):
                ids[j, :Ls[j]] = P["tokens"][P["off"][p]:P["off"][p + 1]]
            ids = torch.tensor(ids, device="cuda")
            emb = m.model.embed_tokens(ids).detach().requires_grad_(True)
            hst = m.model(inputs_embeds=emb, use_cache=False).last_hidden_state
            ar = torch.arange(len(pb), device="cuda")
            hl = hst[ar, torch.tensor(Ls - 1, device="cuda")]
            lg = letter_logits(m, hl, labels)
            pm = torch.softmax(lg, -1)[ar, torch.tensor(P["marked"][pb], device="cuda")]
            (pm.sum() / npc).backward()
            ntok += int(Ls.sum())
            del hst, hl, lg, pm, emb
        for i in range(len(L)):
            if gi == 0 and i in keep_unscaled:
                ST.unscaled[i] = ST.acc[i].cpu().clone()
            for oi, (g2, sc) in enumerate(outputs):
                if g2 == gi:
                    store[i][oi].copy_(ST.acc[i] if sc is None else ST.acc[i] * sc[i])
        log(f"G group {gi} cat {c} half {h} n={npc} t={time.time()-t0:.1f}s")
    ST.mode = None
    ST.acc = None
    torch.cuda.empty_cache()
    return store, dict(G_seconds=time.time() - t0, G_tokens=ntok)
