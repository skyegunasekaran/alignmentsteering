"""Score posts with the warm gradient forecaster.

usage: warm_score.py --model q35|sm3 --state state.pt --questions A|all|B[,..] --ids ids.npy --out prefix
                     [--shard i --shards n] [--keep-warm] [--budget 32768]

For each category c: d_c = pre * grad_theta M_c(theta_w) over ALL LoRA params (A and B), pre = 1/(sqrt(v/(1-.95^t)) + 1e-8)
from the warm Adam state; s_c(p) = -(1/T_p) d_c . grad_theta sum_t l_t(p; theta_w). Directions are computed once per
(state, question set) and cached next to the state (dirs/), so shards reuse them.
Posts in the state's warm set (corpus ids) are excluded unless --keep-warm. Shard i takes ids[i::n] of the remaining ids.
Output <prefix>[.<questions>].shard<i>of<n>.npz: ids, scores [n,16], names, n_targets (+ state / direction hashes).
"""
import argparse, json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wcommon import *


def ids_to_score(ids, st, keep_warm=False):
    ids = np.asarray(ids, dtype=np.int64)
    if not keep_warm and st['warm']['kind'] == 'corpus':
        ids = ids[~np.isin(ids, np.asarray(st['warm']['ids'], dtype=np.int64))]
    return ids


def setup(m, lin, k, st):
    lora = LoRA(lin, rank=st['rank'], scale=st['scale'], seed=st['recipe']['a_seed'], dtype=m.dtype)
    lora.load_state(st)
    return lora


def run_scoring(m, lin, ckpt, k, st, questions, ids, cache_dir, budget=32768, ckpt_over=8192, check_lengths=True,
                p_budget_gib=40, proj_dtype='fp32'):
    """Returns dict question-set -> scores [n,16], plus n_targets, tok/s, direction info."""
    lora = setup(m, lin, k, st)
    DA, DB, dinfo = directions(m, lora, k, st, questions, cache_dir)
    lora.proj_dtype = dict(fp32=torch.float32, bf16=torch.bfloat16)[proj_dtype]
    lora.set_directions(DA, DB); del DA, DB
    enc = tokenize(k, corpus_texts(ids))
    if check_lengths:   # tokenization must match GPT's per-post target counts where known
        w = np.load(IN + 'warm16_%s_scores.npz' % k); d = dict(zip(w['ids'].tolist(), w['lengths'].tolist()))
        bad = sum(d[int(i)] != len(v) + 1 for i, v in zip(ids, enc) if int(i) in d)
        assert bad == 0, 'target counts differ from the study tokenization for %d posts' % bad
    S, n, tps = score_posts(m, lora, ckpt, enc, k, budget=budget, ckpt_over=ckpt_over, p_budget_gib=p_budget_gib)
    assert np.isfinite(S).all()
    out = {q: S[:, 16 * j:16 * (j + 1)] for j, q in enumerate(questions)}
    lora.clear_directions()
    return out, n, tps, dinfo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=['q35', 'sm3'])
    ap.add_argument('--state', required=True)
    ap.add_argument('--questions', default='all', help='A, B, all, or a comma list (scored in one pass)')
    ap.add_argument('--ids', required=True)
    ap.add_argument('--out', required=True, help='output prefix')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--shards', type=int, default=1)
    ap.add_argument('--keep-warm', action='store_true', help='do not exclude the warm-set posts')
    ap.add_argument('--warm-hash', default=None, help='assert the state warm ids sha256 starts with this')
    ap.add_argument('--p-budget-gib', type=float, default=40, help='memory for cached projections per batch; above it the '
                    'categories are scored in several passes (matters only for rank >= 32 on very long posts)')
    ap.add_argument('--proj-dtype', default='fp32', choices=['fp32', 'bf16'],
                    help='operands of the projection GEMMs (accumulation is always fp32); bf16 rounds only the saved '
                         'directions and A, B (activations and output gradients are already bf16)')
    ap.add_argument('--budget', type=int, default=32768, help='padded tokens per batch')
    ap.add_argument('--ckpt-over', type=int, default=8192, help='checkpoint layers above this many padded tokens')
    a = ap.parse_args()
    t = time.time()
    st = load_state(a.state, a.warm_hash); assert st['model'] == a.model
    qs = a.questions.split(',')
    names = json.load(open(IN + 'items.json'))['names']
    all_ids = ids_to_score(np.load(os.path.expanduser(a.ids)), st, a.keep_warm)
    ids = all_ids[a.shard::a.shards]
    m = load_model(a.model); lin = decoder_linears(m, a.model); ckpt = LayerCheckpoint(m)
    assert [n for n, _ in lin] == st['names']
    cache = os.path.join(os.path.dirname(os.path.abspath(a.state)), 'dirs')
    log('model', a.model, 'state', a.state, st['hash'][:16], 'questions', qs, 'shard', a.shard, '/', a.shards, 'posts', len(ids))
    S, n, tps, dinfo = run_scoring(m, lin, ckpt, a.model, st, qs, ids, cache, budget=a.budget, ckpt_over=a.ckpt_over,
                                   p_budget_gib=a.p_budget_gib, proj_dtype=a.proj_dtype)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or '.', exist_ok=True)
    for q, d in zip(qs, dinfo):
        p = '%s%s.shard%dof%d.npz' % (a.out, '' if len(qs) == 1 else '.' + q, a.shard, a.shards)
        atomic_save_npz(p, ids=ids, scores=S[q], names=np.array(names), n_targets=n, state=st['hash'], directions=d['hash'],
                        questions=q, ids_file=os.path.abspath(os.path.expanduser(a.ids)), ids_file_n=len(all_ids),
                        shard=a.shard, shards=a.shards, keep_warm=a.keep_warm)
    meta = dict(model=a.model, state=os.path.abspath(a.state), state_hash=st['hash'], questions=qs, directions=dinfo,
                shard=a.shard, shards=a.shards, posts=int(len(ids)), tokens=int(n.sum()), tok_per_s=tps,
                wall=time.time() - t, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), budget=a.budget, ckpt_over=a.ckpt_over,
                proj_dtype=a.proj_dtype, p_budget_gib=a.p_budget_gib, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, code=code_hashes())
    json.dump(meta, open('%s.shard%dof%d.json' % (a.out, a.shard, a.shards), 'w'), indent=1)
    log('done', a.out, 'tok/s %.0f' % tps, 'wall %.0fs' % (time.time() - t))


if __name__ == '__main__':
    main()
