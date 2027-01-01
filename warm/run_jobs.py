"""Run several warm-up + scoring jobs for one model in one process (loads the model once). Used for the validation
and recipe-comparison runs; the production path is warmup.py + warm_score.py + merge_warm.py.

usage: run_jobs.py jobs.json            jobs.json: {"model": "q35", "jobs": [ {...}, ... ]}
job keys: name, out_dir, warm_json | warm_ids, [warm_rows], steps, passes, lr, rank, scale, a_seed, data_seed,
          questions (list), ids (npy of corpus ids to score), [budget], [snapshots {step: name}], [separate (bool)],
          [warm_hash: required prefix of the warm ids sha256, asserted after loading the posts and before scoring]
Writes <out_dir>/<name>.state.pt (+ one state per snapshot, an intermediate step of the same warm-up) and
<out_dir>/<name>.<questions>.npz for each state and question set. Skips finished parts.
"""
import json, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wcommon import *
from warmup import load_warm_posts, warmup, state_dict
from warm_score import run_scoring, ids_to_score


def main():
    spec = json.load(open(sys.argv[1])); k = spec['model']
    m = load_model(k); lin = decoder_linears(m, k); ckpt = LayerCheckpoint(m)
    names = json.load(open(IN + 'items.json'))['names']
    for job in spec['jobs']:
        od = os.path.expanduser(job['out_dir']); os.makedirs(od, exist_ok=True)
        sp = os.path.join(od, job['name'] + '.state.pt')
        snaps = {int(s): nm for s, nm in job.get('snapshots', {}).items()}
        if not os.path.exists(sp):
            t = time.time()
            enc, wids, src = load_warm_posts(k, job.get('warm_ids'), job.get('warm_json'), job.get('warm_rows'))
            if job.get('warm_hash'):
                assert src['ids_sha256'].startswith(job['warm_hash']), ('warm ids file changed', src['ids_sha256'][:16])
            log(job['name'], 'warm posts', len(enc), 'targets', sum(len(e) + 1 for e in enc), 'dropped', src['dropped_overlength'])
            recipe = dict(rank=job['rank'], scale=job['scale'], a_seed=job['a_seed'], data_seed=job['data_seed'],
                          steps=job['steps'], passes=job['passes'], lr=job['lr'], betas=[B1, B2], eps=EPS, weight_decay=0.0,
                          schedule='constant', loss='sum token NLL / step targets', budget=16384, max_targets=MAX_TARGETS)
            def on_snap(step, lora, m1, v, stats, tps):
                st = state_dict(k, lora, m1, v, stats, dict(recipe, stopped_at=step), src, tps)
                atomic_torch_save(st, os.path.join(od, snaps[step] + '.state.pt'))
                log(job['name'], 'snapshot', step, '->', snaps[step])
            lora, m1, v, stats, tps = warmup(m, lin, ckpt, k, enc, steps=job['steps'], passes=job['passes'], lr=job['lr'],
                                             rank=job['rank'], scale=job['scale'], a_seed=job['a_seed'],
                                             data_seed=job['data_seed'], snap_steps=set(snaps), on_snap=on_snap)
            st = state_dict(k, lora, m1, v, stats, recipe, src, tps)
            atomic_torch_save(st, sp)
            log(job['name'], 'warm-up done %.0fs' % (time.time() - t), 'tok/s %.0f' % tps)
            del lora, m1, v
        for name in [snaps[s] for s in sorted(snaps)] + [job['name']]:
            st = load_state(os.path.join(od, name + '.state.pt'), job.get('warm_hash'))
            groups = [[q] for q in job['questions']] if job.get('separate') else [job['questions']]
            for qs in groups:
                outs = {q: os.path.join(od, '%s.%s.npz' % (name, q)) for q in qs}
                if all(os.path.exists(p) for p in outs.values()):
                    continue
                ids = ids_to_score(np.load(os.path.join(H, os.path.expanduser(job['ids']))), st)
                t = time.time(); torch.cuda.reset_peak_memory_stats()
                S, n, tps, dinfo = run_scoring(m, lin, ckpt, k, st, qs, ids, os.path.join(od, 'dirs'),
                                               budget=job.get('budget', 32768))
                for q, d in zip(qs, dinfo):
                    atomic_save_npz(outs[q], ids=ids, scores=S[q], names=np.array(names), n_targets=n, state=st['hash'],
                                    directions=d['hash'], questions=q)
                json.dump(dict(job=job, state=name, questions=qs, tok_per_s=tps, score_wall=time.time() - t, posts=len(ids),
                               tokens=int(n.sum()), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30, directions=dinfo,
                               warm_tok_per_s=st['train_tok_per_s'], warm_train=st['train'], recipe=st['recipe']),
                          open(os.path.join(od, '%s.%s.json' % (name, '+'.join(qs))), 'w'), indent=1)
                log(name, qs, 'scored', len(ids), 'posts tok/s %.0f wall %.0fs' % (tps, time.time() - t))
                torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
