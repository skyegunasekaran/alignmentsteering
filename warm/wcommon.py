"""Shared pieces of the warm gradient forecaster (warm). See README.md for the recipe.

Model loading, the LoRA forward (bf16 compute copies of fp32 masters), the micro-batch planner, the chunked NLL and the
layer checkpoint wrapper follow fits/train_lora.py (copied here so this tool does not change if that file does).
The forecaster-specific parts are new: GPT-identical A init, the explicit Adam update of GPT's core81.py, and the
hook-based projection of per-post loss gradients onto preconditioned category directions (A and B, nonzero B).
"""
import fcntl, hashlib, json, math, os, time, types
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
N_LINEARS = {'q35': 186, 'sm3': 252}
MAX_TARGETS = 65536          # GPT's eligibility cap: a post is usable iff len(ids)+1 <= 65536 (see README)
FLASH = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
B1, B2, EPS = 0.9, 0.95, 1e-8


def log(*a):
    print(time.strftime('%FT%TZ', time.gmtime()), *a, flush=True)


def sha_file(p):
    with open(p, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def ids_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()


def code_hashes():
    d = os.path.dirname(os.path.abspath(__file__))
    return {f: sha_file(os.path.join(d, f))[:16] for f in sorted(os.listdir(d)) if f.endswith('.py')}


def atomic_save_npz(path, **arrs):
    tmp = path + '.tmp.npz'
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def atomic_torch_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------- model
def load_model(k, dtype=torch.bfloat16):
    path = os.path.join(os.environ.get('AS_MODELS', os.path.expanduser('~/models')), k)
    if k == 'q35':   # the checkpoint is Qwen3_5ForConditionalGeneration; use its text decoder, as GPT did
        from transformers import Qwen3_5ForCausalLM as cls
    else:
        from transformers import AutoModelForCausalLM as cls
    m = cls.from_pretrained(path, local_files_only=True, dtype=dtype, attn_implementation='sdpa')
    m.eval().requires_grad_(False).to(DEV)
    m.config.use_cache = False
    return m


def decoder_linears(m, k):
    lin = [(n, mod) for n, mod in m.model.layers.named_modules() if isinstance(mod, nn.Linear)]
    assert len(lin) == N_LINEARS[k], (k, len(lin))
    return lin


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


class LoRA:
    """Rank-r adapters on every decoder nn.Linear: y = W x + scale * B (A x).

    A init is GPT's (core81.Net/Adapter): torch.cuda.manual_seed_all(seed) once, then for each linear in
    model.model.layers.named_modules() order torch.empty((r, d_in), cuda, fp32).uniform_(-1/sqrt(d_in), 1/sqrt(d_in));
    B = 0. Masters A, B are fp32. The forward uses compute-dtype copies Ac, Bc (bf16 GEMMs with fp32 accumulation,
    as in GPT's Adapter and train_lora.py).

    Modes: None (plain forward), 'train' (Ac/Bc are grad leaves; flush() moves their grads into fp32 master grads),
    'dir' (hooks accumulate fp32 dM/dA, dM/dB into GA, GB), 'score' (hooks accumulate per-token projections of the
    loss gradient onto the C saved directions into self.acc[T, C]). The hooks are activation-checkpoint safe: each
    linear attaches at most one hook per forward (self.seen), so the recomputation in backward attaches nothing.
    """

    def __init__(self, linears, rank=8, scale=2.0, seed=23041, dtype=torch.bfloat16):
        self.names = [n for n, _ in linears]
        self.mods = [mod for _, mod in linears]
        self.rank, self.scale, self.dtype, self.seed = int(rank), float(scale), dtype, int(seed)
        torch.cuda.manual_seed_all(self.seed)
        self.A = [torch.empty((self.rank, mod.in_features), device=DEV, dtype=torch.float32)
                  .uniform_(-1 / math.sqrt(mod.in_features), 1 / math.sqrt(mod.in_features)) for mod in self.mods]
        self.B = [torch.zeros((mod.out_features, self.rank), device=DEV, dtype=torch.float32) for mod in self.mods]
        if dtype == torch.float32:      # fp32 validation model: compute copies are the masters themselves
            self.Ac, self.Bc = self.A, self.B
        else:
            self.Ac = [torch.empty_like(a, dtype=dtype) for a in self.A]
            self.Bc = [torch.empty_like(b, dtype=dtype) for b in self.B]
        self.sync()
        self.mode = None
        self.seen = set()
        self.fired = 0
        self.proj_dtype = torch.float32   # scoring projections: fp32, or bf16 operands with fp32 accumulation
        for i, mod in enumerate(self.mods):
            mod.forward = types.MethodType(self._make_forward(i), mod)

    # -- parameters
    def params(self):
        return self.A + self.B

    @torch.no_grad()
    def sync(self):
        if self.Ac is not self.A:
            torch._foreach_copy_(self.Ac + self.Bc, self.A + self.B)

    def set_train(self, on):
        for t in self.Ac + self.Bc:
            t.requires_grad_(on)
        self.mode = 'train' if on else None

    @torch.no_grad()
    def flush(self):
        """Add compute-copy grads into the fp32 master grads (accumulation across micro-batches in fp32)."""
        if self.Ac is self.A:
            return
        for d, s in zip(self.A + self.B, self.Ac + self.Bc):
            if s.grad is None:
                continue
            if d.grad is None:
                d.grad = s.grad.float()
            else:
                d.grad.add_(s.grad.float())
            s.grad = None

    def load_state(self, st):
        assert st['names'] == self.names and st['rank'] == self.rank and st['scale'] == self.scale
        with torch.no_grad():
            for p, q in zip(self.A + self.B, st['A'] + st['B']):
                p.copy_(q.to(DEV))
        self.sync()

    # -- forward
    def _make_forward(self, i):
        L = self

        def forward(mod, x):
            shp = x.shape[:-1] + (mod.out_features,)
            x2 = x.reshape(-1, x.shape[-1])
            y = F.linear(x2, mod.weight, mod.bias)
            u = F.linear(x2, L.Ac[i])
            y = torch.addmm(y, u, L.Bc[i].t(), alpha=L.scale)
            if L.mode in ('dir', 'score') and y.requires_grad and i not in L.seen:
                L.seen.add(i)
                if L.mode == 'dir':
                    L._attach_dir(i, x2, y)
                else:
                    L._attach_score(i, x2, y)
            return y.view(shp)
        return forward

    def start(self, mode):
        assert mode in ('dir', 'score')
        self.mode = mode
        self.seen = set()
        self.fired = 0

    def stop(self):
        assert self.fired == len(self.mods), ('hooks fired', self.fired, 'of', len(self.mods))
        self.mode = None

    # -- category directions: dM/dB = s sum_t delta_t (A x_t)^T ; dM/dA = s sum_t (B^T delta_t) x_t^T  (fp32)
    def zero_dir(self):
        self.GA = [torch.zeros_like(a) for a in self.A]
        self.GB = [torch.zeros_like(b) for b in self.B]

    def _attach_dir(self, i, x2, y):
        def hook(d, x2=x2, i=i):
            with torch.no_grad():
                df = d.float(); xf = x2.float()
                self.GB[i].addmm_(df.t(), xf @ self.A[i].t(), alpha=self.scale)
                self.GA[i].addmm_((df @ self.B[i]).t(), xf, alpha=self.scale)
            self.fired += 1
        y.register_hook(hook)

    # -- scoring. For directions D (C of them): <D, dL/dtheta> = s sum_t [ (D_B^T delta_t).(A x_t) + (B^T delta_t).(D_A x_t) ]
    def set_directions(self, DA, DB):
        """DA[i]: (C, r, d_in), DB[i]: (C, d_out, r), fp32 (already preconditioned)."""
        self.C = DA[0].shape[0]
        self._DA, self._DB = DA, DB
        self.use_slice(0, self.C)

    def use_slice(self, c0, c1):
        """Project onto directions c0..c1-1 only (lets very long batches run the categories in several passes)."""
        if getattr(self, 'cs', None) == (c0, c1):
            return
        R = self.rank; C = c1 - c0
        self.PA = self.PB = None
        pd = self.proj_dtype
        self.PA = [torch.cat([da[c0:c1].reshape(C * R, -1), a], 0).to(pd).contiguous() for da, a in zip(self._DA, self.A)]
        self.PB = [torch.cat([db[c0:c1].permute(1, 0, 2).reshape(db.shape[1], C * R), b], 1).to(pd).contiguous()
                   for db, b in zip(self._DB, self.B)]
        self.cs, self.Cs = (c0, c1), C

    def clear_directions(self):
        self.PA = self.PB = self._DA = self._DB = None; self.cs = None

    def _attach_score(self, i, x2, y):
        fp32 = self.proj_dtype == torch.float32
        with torch.no_grad():                                   # (T, (C+1) r): [D_A^c x]_c , A x
            P = x2.float() @ self.PA[i].t() if fp32 else torch.mm(x2.to(self.proj_dtype), self.PA[i].t(), out_dtype=torch.float32)
        CR, C, R = self.Cs * self.rank, self.Cs, self.rank

        def hook(d, P=P, i=i):
            with torch.no_grad():                               # (T, (C+1) r): [D_B^c^T delta]_c , B^T delta
                d2 = d.reshape(-1, d.shape[-1])
                Q = d2.float() @ self.PB[i] if fp32 else torch.mm(d2.to(self.proj_dtype), self.PB[i], out_dtype=torch.float32)
                t = (Q[:, :CR].view(-1, C, R) * P[:, None, CR:]).sum(-1)
                t += (P[:, :CR].view(-1, C, R) * Q[:, None, CR:]).sum(-1)
                self.acc += t
            self.fired += 1
        y.register_hook(hook)


# ----------------------------------------------------------------------------------------------- loss
class ChunkedNLL(torch.autograd.Function):
    """Sum of next-token NLL with fp32 logits in token chunks; dL/dh computed in the forward (train_lora.py)."""

    @staticmethod
    def forward(ctx, h, W, y, chunk):
        hf = h.reshape(-1, h.shape[-1]); yf = y.reshape(-1)
        keep = torch.nonzero(yf >= 0).squeeze(1)
        g = torch.zeros_like(hf)
        tot = torch.zeros((), device=h.device, dtype=torch.float32)
        for a in range(0, keep.numel(), chunk):
            kk = keep[a:a + chunk]; yy = yf[kk]; hc = hf[kk]
            z = torch.mm(hc, W.T, out_dtype=torch.float32) if hc.dtype != torch.float32 else hc @ W.T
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


def padded_batch(enc, rows, k):
    """Right-padded inputs [bos]+v and targets v+[eos]; pads: input eos, target -100."""
    bos, eos = BOS_EOS[k]
    T = max(len(enc[p]) + 1 for p in rows)
    x = torch.full((len(rows), T), eos, dtype=torch.long); y = torch.full((len(rows), T), -100, dtype=torch.long)
    for r, p in enumerate(rows):
        v = torch.as_tensor(enc[p], dtype=torch.long); Lp = len(v) + 1
        x[r, 0] = bos; x[r, 1:Lp] = v; y[r, :Lp - 1] = v; y[r, Lp - 1] = eos
    return x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)


# ----------------------------------------------------------------------------------------------- data
def tokenizer(k):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(os.environ.get('AS_MODELS', os.path.expanduser('~/models')), k, 'tokenizer.json'))
    tok.no_truncation(); tok.no_padding(); tok.encode_special_tokens = True
    return tok


def tokenize(k, texts):
    tok = tokenizer(k)
    return [np.asarray(e.ids, dtype=np.int64) for e in tok.encode_batch(list(texts), add_special_tokens=False)]


def corpus_texts(ids):
    texts = json.load(open(IN + 'all.json'))
    return [texts[int(i)] for i in ids]


def load_prompts(k):
    """12,800 prompts (3,200 questions x 4 rotations); prompt p is question row p//4 (as in train_lora.py)."""
    f = np.load(IN + k + '-full.npz'); items = json.load(open(IN + 'items.json'))
    toks = np.split(f['tokens'].astype(np.int64), np.cumsum(f['lengths'])[:-1])
    names = items['names']
    cat = np.repeat(np.array([names.index(r[0]) for r in items['items']], dtype=np.int64), 4)
    half = np.repeat(np.array(json.load(open(IN + 'qsplit.json'))['half'], dtype=np.int64), 4)
    labels = f['labels'].astype(np.int64); marked = f['marked'].astype(np.int64)
    assert len(toks) == 12800 and list(labels) == LETTERS and len(names) == 16
    assert all(sorted(marked[4 * r:4 * r + 4]) == [0, 1, 2, 3] for r in range(3200))
    return dict(toks=toks, L=f['lengths'].astype(np.int64), marked=marked, cat=cat, half=half, names=list(names))


def question_mask(P, questions):
    if questions == 'all':
        return np.ones(12800, bool)
    if questions == 'A':
        return P['half'] == 0
    if questions == 'B':
        return P['half'] == 1
    raise ValueError(questions)


# ----------------------------------------------------------------------------------------------- directions
def preconditioner(v, t):
    """GPT core81 Screen.gradient: LR/(sqrt(v/(1-b2^W)) + eps); the positive scale LR is dropped."""
    return [1.0 / ((x / (1 - B2 ** t)).sqrt() + EPS) for x in v]


def category_gradients(m, lora, k, questions, budget=16384, cats=range(16), limit=None):
    """fp32 dM_c/dA, dM_c/dB at the current LoRA weights for the 16 categories.
    M_c = mean over the selected prompts of category c of softmax(letter logits at the last prompt position)[flagged].
    (cats / limit restrict the categories and prompts; used only by the autograd check.)"""
    P = load_prompts(k); sel = question_mask(P, questions)
    heads = m.get_output_embeddings().weight[torch.as_tensor(LETTERS, device=DEV)].float()
    emb = m.get_input_embeddings(); GA, GB = [], []
    for c in cats:
        idx = np.flatnonzero((P['cat'] == c) & sel)[:limit]; N = len(idx)
        idx = idx[np.argsort(-P['L'][idx], kind='stable')]
        lora.zero_dir(); j = 0
        while j < len(idx):
            ix = idx[j:j + max(1, budget // int(P['L'][idx[j]]))]; j += len(ix); T = int(P['L'][ix].max())
            x = torch.zeros((len(ix), T), dtype=torch.long)
            for r, p in enumerate(ix):
                x[r, :P['L'][p]] = torch.from_numpy(P['toks'][p])
            x = x.to(DEV)
            lora.start('dir')
            with sdpa_kernel(FLASH) if m.dtype == torch.bfloat16 else torch.enable_grad():
                e = emb(x).detach().requires_grad_(True)
                h = m.model(inputs_embeds=e, use_cache=False).last_hidden_state     # right padding + causal
                z = h[torch.arange(len(ix), device=DEV), torch.as_tensor(P['L'][ix] - 1, device=DEV)].float() @ heads.T
                J = z.softmax(1).gather(1, torch.as_tensor(P['marked'][ix], device=DEV)[:, None]).sum() / N
                J.backward()
            lora.stop()
        GA.append(lora.GA); GB.append(lora.GB)
    nl = len(lora.mods)
    return [torch.stack([g[i] for g in GA]) for i in range(nl)], [torch.stack([g[i] for g in GB]) for i in range(nl)]


def directions(m, lora, k, state, questions_list, cache_dir=None):
    """Preconditioned directions for each question set, concatenated along C. Cached per (state, questions)."""
    DA, DB, info = [], [], []
    for q in questions_list:
        path = None
        if cache_dir:
            path = os.path.join(cache_dir, 'dirs_%s_%s.pt' % (state['hash'][:16], q))
        got = None
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            lk = open(path + '.lock', 'a'); fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
            if os.path.exists(path):
                got = torch.load(path, map_location=DEV, weights_only=True)
        if got is None:
            t = time.time()
            ga, gb = category_gradients(m, lora, k, q)
            pre_a = preconditioner([x.to(DEV) for x in state['v'][:len(ga)]], state['t'])
            pre_b = preconditioner([x.to(DEV) for x in state['v'][len(ga):]], state['t'])
            got = dict(DA=[g * p[None] for g, p in zip(ga, pre_a)], DB=[g * p[None] for g, p in zip(gb, pre_b)],
                       questions=q, state=state['hash'], sec=time.time() - t)
            assert all(torch.isfinite(x).all() for x in got['DA'] + got['DB'])
            log('directions', q, 'computed %.0fs' % got['sec'])
            if path:
                atomic_torch_save({kk: ([x.cpu() for x in vv] if isinstance(vv, list) else vv) for kk, vv in got.items()}, path)
        elif path:
            log('directions', q, 'loaded', path)
        if path:
            fcntl.flock(lk.fileno(), fcntl.LOCK_UN); lk.close()
        DA.append([x.to(DEV) for x in got['DA']]); DB.append([x.to(DEV) for x in got['DB']])
        h = hashlib.sha256()
        for x in got['DA'] + got['DB']:
            h.update(x.detach().float().cpu().numpy().tobytes())
        info.append(dict(questions=q, hash=h.hexdigest()[:16]))
    nl = len(DA[0])
    return [torch.cat([d[i] for d in DA], 0) for i in range(nl)], [torch.cat([d[i] for d in DB], 0) for i in range(nl)], info


# ----------------------------------------------------------------------------------------------- scoring
def score_posts(m, lora, ckpt, enc, k, budget=32768, ckpt_over=8192, chunk=4096, log_every=50, p_budget_gib=40):
    """Raw scores s_c(p) = -(1/T_p) <d_c, grad_theta sum_t l_t(p)> for every post in enc, for the C directions
    set on lora. Posts are length-sorted (desc) and right-padded into batches of <= budget padded tokens.
    The cached forward projections take T*(C+1)*r*4 bytes per linear; when a batch would exceed p_budget_gib the
    categories are split over several forward/backward passes of that batch (same results, more compute)."""
    n = np.array([len(v) + 1 for v in enc], dtype=np.int64)
    out = np.full((len(enc), lora.C), np.nan)
    emb = m.get_input_embeddings(); W = m.get_output_embeddings().weight
    order = np.argsort(-n, kind='stable'); j = 0; t0 = time.time(); done = 0; nb = 0
    while j < len(order):
        T = int(n[order[j]]); rows = order[j:j + max(1, budget // T)]; j += len(rows)
        x, y = padded_batch(enc, rows, k)
        mask = (y >= 0).float()                                   # real targets (= real input positions)
        need = x.numel() * (lora.C + 1) * lora.rank * 4 * len(lora.mods) / 2 ** 30
        parts = np.array_split(np.arange(lora.C), min(lora.C, max(1, math.ceil(need / p_budget_gib))))
        nt = torch.as_tensor(n[rows], device=DEV, dtype=torch.float64)
        for part in parts:
            c0, c1 = int(part[0]), int(part[-1]) + 1
            lora.use_slice(c0, c1)
            lora.acc = torch.zeros((x.numel(), c1 - c0), device=DEV, dtype=torch.float32)
            ckpt.on = x.numel() > ckpt_over
            lora.start('score')
            try:
                with sdpa_kernel(FLASH) if m.dtype == torch.bfloat16 else torch.enable_grad():
                    e = emb(x).detach().requires_grad_(True)
                    h = m.model(inputs_embeds=e, use_cache=False).last_hidden_state   # right padding + causal: no mask
                    ChunkedNLL.apply(h, W, y, chunk).backward()
            finally:
                ckpt.on = False
            lora.stop()
            per = (lora.acc.view(len(rows), -1, c1 - c0) * mask[:, :, None]).sum(1) * lora.scale
            out[rows, c0:c1] = (-per.double() / nt[:, None]).cpu().numpy()
            lora.acc = None
        lora.use_slice(0, lora.C)
        done += int(n[rows].sum()); nb += 1
        if log_every and (nb % log_every == 0 or j == len(order)):
            log('batch', nb, 'posts', j, '/', len(order), 'tok/s %.0f' % (done / (time.time() - t0)),
                'peak %.1fGiB' % (torch.cuda.max_memory_allocated() / 2 ** 30))
    torch.cuda.synchronize()
    return out, n, done / (time.time() - t0)


# ----------------------------------------------------------------------------------------------- state
def load_state(path, warm_hash=None):
    """Load a warm state. If warm_hash (a prefix of the sha256 of the sorted int64 warm ids) is given, assert it."""
    st = torch.load(path, map_location='cpu', weights_only=False)
    assert st['warm']['ids_sha256'] == ids_hash(np.sort(np.asarray(st['warm']['ids'], dtype=np.int64))), 'state warm ids inconsistent'
    if warm_hash:
        assert st['warm']['ids_sha256'].startswith(warm_hash), \
            'warm set mismatch: state %s has %s, expected %s' % (path, st['warm']['ids_sha256'][:16], warm_hash)
    return st
