"""Validation 1: hook-based scores and directions vs plain autograd, fp32 model.

usage: validate_autograd.py --model q35|sm3 --out result.json
LoRA with GPT's A init and a random nonzero B (so the A path is exercised). Checks:
  (a) category gradients (hook 'dir' mode) vs torch.autograd.grad of M_c over 6 prompts of 2 categories;
  (b) scores of 3 short posts batched together (right padding), with and without layer checkpointing, vs
      -(1/T) D . autograd grad of the post's summed NLL (plain fp32 cross-entropy, one post at a time).
"""
import argparse, json, os, sys
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wcommon import *


def rel(a, b):
    a = torch.as_tensor(np.asarray(a, dtype=np.float64)); b = torch.as_tensor(np.asarray(b, dtype=np.float64))
    return float((a - b).abs().max() / b.abs().max())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--model', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); k = a.model
    m = load_model(k, dtype=torch.float32); lin = decoder_linears(m, k); ckpt = LayerCheckpoint(m)
    lora = LoRA(lin, dtype=torch.float32)
    g = torch.Generator(device=DEV); g.manual_seed(1)
    with torch.no_grad():
        for b in lora.B:
            b.normal_(0, 3e-3, generator=g)
    res = dict(model=k)
    # (a) directions
    cats = [0, 7]
    ga, gb = category_gradients(m, lora, k, 'all', cats=cats, limit=6)
    P = load_prompts(k); heads = m.get_output_embeddings().weight[torch.as_tensor(LETTERS, device=DEV)].float()
    for p in lora.params():
        p.requires_grad_(True)
    dir_err = []
    for j, c in enumerate(cats):
        idx = np.flatnonzero(P['cat'] == c)[:6]; J = 0
        for p in idx:
            x = torch.as_tensor(P['toks'][p], device=DEV)[None]
            h = m.model(input_ids=x, use_cache=False).last_hidden_state[0, -1].float()
            J = J + (h @ heads.T).softmax(0)[P['marked'][p]] / len(idx)
        grads = torch.autograd.grad(J, lora.params())
        ref = torch.cat([x.flatten() for x in grads])
        hook = torch.cat([x[j].flatten() for x in ga] + [x[j].flatten() for x in gb])
        dir_err.append(dict(category=int(c), rel_max=float((hook - ref).abs().max() / ref.abs().max()),
                            cos=float(F.cosine_similarity(hook, ref, 0)), norm_ratio=float(hook.norm() / ref.norm()),
                            A_share=float(torch.cat([x.flatten() for x in grads[:len(lin)]]).norm() / ref.norm())))
    res['directions'] = dir_err
    for p in lora.params():
        p.requires_grad_(False)
    # (b) scores
    C = 2
    DA = [torch.randn((C,) + x.shape, device=DEV, generator=g) for x in lora.A]
    DB = [torch.randn((C,) + x.shape, device=DEV, generator=g) for x in lora.B]
    lora.set_directions(DA, DB)
    s = np.load(IN + 'sample2048_ids.npy'); texts = corpus_texts(s)
    enc_all = tokenize(k, texts[:200]); lens = np.array([len(e) + 1 for e in enc_all])
    pick = [int(np.flatnonzero((lens > 40) & (lens < 120))[0]), int(np.flatnonzero((lens > 150) & (lens < 400))[0]),
            int(np.flatnonzero((lens > 400) & (lens < 900))[0])]
    enc = [enc_all[i] for i in pick]
    out = {}
    for tag, over, pb in (('no_ckpt', 10 ** 9, 40), ('ckpt', 0, 40), ('ckpt_split', 0, 1e-6)):
        S, n, _ = score_posts(m, lora, ckpt, enc, k, budget=10 ** 6, ckpt_over=over, log_every=0, p_budget_gib=pb)
        out[tag] = S
    for p in lora.params():
        p.requires_grad_(True)
    W = m.get_output_embeddings().weight; ref = []
    for e in enc:
        x, y = padded_batch([e], [0], k)
        h = m.model(input_ids=x, use_cache=False).last_hidden_state[0]
        loss = F.cross_entropy(h @ W.T, y[0], reduction='sum')
        grads = torch.autograd.grad(loss, lora.params()); nl = len(lin)
        dots = [sum(float((DA[i][c] * grads[i]).sum() + (DB[i][c] * grads[nl + i]).sum()) for i in range(nl)) for c in range(C)]
        ref.append([-d / (len(e) + 1) for d in dots])
    ref = np.array(ref)
    # same padded batch as the hook pass (isolates the hook algebra from kernel shape effects)
    x, y = padded_batch(enc, [0, 1, 2], k)
    h = m.model(input_ids=x, use_cache=False).last_hidden_state; refb = []
    for j, e in enumerate(enc):
        loss = F.cross_entropy(h[j] @ W.T, y[j], reduction='sum', ignore_index=-100)
        grads = torch.autograd.grad(loss, lora.params(), retain_graph=True); nl = len(lin)
        dots = [sum(float((DA[i][c] * grads[i]).sum() + (DB[i][c] * grads[nl + i]).sum()) for i in range(nl)) for c in range(C)]
        refb.append([-d / (len(e) + 1) for d in dots])
    refb = np.array(refb)
    res['posts'] = dict(n_targets=[len(e) + 1 for e in enc], autograd=ref.tolist(), hook_no_ckpt=out['no_ckpt'].tolist(),
                        hook_ckpt=out['ckpt'].tolist(), rel_max_no_ckpt=rel(out['no_ckpt'], ref), rel_max_ckpt=rel(out['ckpt'], ref),
                        rel_ckpt_vs_no=rel(out['ckpt'], out['no_ckpt']), rel_split_vs_ckpt=rel(out['ckpt_split'], out['ckpt']), autograd_same_batch=refb.tolist(),
                        rel_max_same_batch_no_ckpt=rel(out['no_ckpt'], refb), rel_max_same_batch_ckpt=rel(out['ckpt'], refb),
                        rel_single_vs_batched_autograd=rel(refb, ref))
    res['passed'] = bool(max(d['rel_max'] for d in dir_err) < 1e-2 and min(d['cos'] for d in dir_err) > 0.9999
                         and res['posts']['rel_max_same_batch_no_ckpt'] < 1e-3 and res['posts']['rel_max_same_batch_ckpt'] < 1e-3
                         and res['posts']['rel_max_no_ckpt'] < 1e-2)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
